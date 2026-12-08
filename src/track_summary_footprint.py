# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import os
import sys
import time
from os import path as osp

import motmetrics as mm
import numpy as np
import sacred
import torch
import tqdm
import yaml
from torch.utils.data import DataLoader

from trackformer.datasets.tracking import TrackDatasetFactory
from trackformer.models import build_model
from trackformer.models.tracker import Tracker
from trackformer.util.misc import nested_dict_to_namespace
from trackformer.util.track_utils import (evaluate_mot_accums, get_mot_accum,
                                          interpolate_tracks, plot_sequence)

mm.lap.default_solver = 'lap'

ex = sacred.Experiment('track')
ex.add_config('cfgs/track.yaml')
ex.add_named_config('reid', 'cfgs/track_reid.yaml')
#ex.add_named_config('egotracks_prototype', 'cfgs/track.yaml') 

class Tee:
    """Helper class to duplicate stdout to both terminal and a log file."""
    def __init__(self, *files):
        self.files = files

    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()

@ex.automain
def main(seed, dataset_name, obj_detect_checkpoint_file, tracker_cfg,
         write_images, output_dir, interpolate, verbose, load_results_dir,
         data_root_dir, generate_attention_maps, frame_range,
         _config, _log, _run, obj_detector_model=None):
    if write_images:
        assert output_dir is not None

    # obj_detector_model is only provided when run as evaluation during
    # training. in that case we omit verbose outputs.
    if obj_detector_model is None:
        sacred.commands.print_config(_run)

    # set all seeds
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        np.random.seed(seed)
        torch.backends.cudnn.deterministic = True

    if output_dir is not None:
        if not osp.exists(output_dir):
            os.makedirs(output_dir)

        yaml.dump(
            _config,
            open(osp.join(output_dir, 'track.yaml'), 'w'),
            default_flow_style=False)

        # Automatically tee screen logs to output_dir
        log_file_path = osp.join(output_dir, 'screen_logs.txt')
        log_file = open(log_file_path, 'w')
        sys.stdout = Tee(sys.stdout, log_file)

    ##########################
    # Initialize the modules #
    ##########################

    # object detection
    if obj_detector_model is None:
        obj_detect_config_path = os.path.join(
            os.path.dirname(obj_detect_checkpoint_file),
            'config.yaml')
        obj_detect_args = nested_dict_to_namespace(yaml.unsafe_load(open(obj_detect_config_path)))
        img_transform = obj_detect_args.img_transform
        obj_detector, _, obj_detector_post = build_model(obj_detect_args)

        obj_detect_checkpoint = torch.load(
            obj_detect_checkpoint_file, map_location=lambda storage, loc: storage)

        obj_detect_state_dict = obj_detect_checkpoint['model']

        obj_detect_state_dict = {
            k.replace('detr.', ''): v
            for k, v in obj_detect_state_dict.items()
            if 'track_encoding' not in k}

        obj_detector.load_state_dict(obj_detect_state_dict)
        if 'epoch' in obj_detect_checkpoint:
            _log.info(f"INIT object detector [EPOCH: {obj_detect_checkpoint['epoch']}]")

        obj_detector.cuda()
    else:
        obj_detector = obj_detector_model['model']
        obj_detector_post = obj_detector_model['post']
        img_transform = obj_detector_model['img_transform']

    if hasattr(obj_detector, 'tracking'):
        obj_detector.tracking()

    track_logger = None
    if verbose:
        track_logger = _log.info
    tracker = Tracker(
        obj_detector, obj_detector_post, tracker_cfg,
        generate_attention_maps, track_logger, verbose)

    time_total = 0
    num_frames = 0
    mot_accums = []
    
    # Store per-sequence profiling metrics
    hardware_profiles = []

    dataset = TrackDatasetFactory(
        dataset_name, root_dir=data_root_dir, img_transform=img_transform)

    for seq in dataset:
        tracker.reset()

        _log.info(f"------------------")
        _log.info(f"TRACK SEQ: {seq}")

        start_frame = int(frame_range['start'] * len(seq))
        end_frame = int(frame_range['end'] * len(seq))

        seq_loader = DataLoader(
            torch.utils.data.Subset(seq, range(start_frame, end_frame)))

        seq_len_frames = len(seq_loader)
        num_frames += seq_len_frames

        results = seq.load_results(load_results_dir)

        # ********************************************
        # Computational cost & Memory footprint profiling
        # ********************************************
        if not results:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            
            start = time.perf_counter()
            
            for frame_id, frame_data in enumerate(tqdm.tqdm(seq_loader, file=sys.stdout)):
                with torch.no_grad():
                    tracker.step(frame_data)
                    
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            seq_time = time.perf_counter() - start
            time_total += seq_time
            
            fps = seq_len_frames / seq_time if seq_time > 0 else 0
            latency_ms = (seq_time / seq_len_frames) * 1000 if seq_len_frames > 0 else 0
            
            peak_vram_mb = 0.0
            if torch.cuda.is_available():
                peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            
            # Store metrics for aggregation and reporting
            hardware_profiles.append({
                'seq': str(seq),
                'frames': seq_len_frames,
                'time': seq_time,
                'fps': fps,
                'latency': latency_ms,
                'vram': peak_vram_mb
            })
            
            results = tracker.get_results()
            
            _log.info(f"NUM TRACKS: {len(results)} ReIDs: {tracker.num_reids}")
            _log.info(f"SEQ RUNTIME: {seq_time:.2f} s for {seq_len_frames} frames")
            _log.info(f"HARDWARE METRICS [Seq: {seq}] -> Throughput: {fps:.2f} FPS | Latency: {latency_ms:.2f} ms/frame | Peak VRAM: {peak_vram_mb:.2f} MB")

            if interpolate:
                results = interpolate_tracks(results)

            if output_dir is not None:
                _log.info(f"WRITE RESULTS")
                seq.write_results(results, output_dir)
        else:
            _log.info("LOAD RESULTS")

        if seq.no_gt:
            _log.info("NO GT AVAILBLE")
        else:
            mot_accum = get_mot_accum(results, seq_loader)
            mot_accums.append(mot_accum)

            if verbose:
                mot_events = mot_accum.mot_events
                reid_events = mot_events[mot_events['Type'] == 'SWITCH']
                match_events = mot_events[mot_events['Type'] == 'MATCH']

                switch_gaps = []
                for index, event in reid_events.iterrows():
                    frame_id, _ = index
                    match_events_oid = match_events[match_events['OId'] == event['OId']]
                    match_events_oid_earlier = match_events_oid[
                        match_events_oid.index.get_level_values('FrameId') < frame_id]

                    if not match_events_oid_earlier.empty:
                        match_events_oid_earlier_frame_ids = \
                            match_events_oid_earlier.index.get_level_values('FrameId')
                        last_occurrence = match_events_oid_earlier_frame_ids.max()
                        switch_gap = frame_id - last_occurrence
                        switch_gaps.append(switch_gap)

                switch_gaps_hist = None
                if switch_gaps:
                    switch_gaps_hist, _ = np.histogram(
                        switch_gaps, bins=list(range(0, max(switch_gaps) + 10, 10)))
                    switch_gaps_hist = switch_gaps_hist.tolist()

                _log.info(f'SWITCH_GAPS_HIST (bin_width=10): {switch_gaps_hist}')

        if output_dir is not None and write_images:
            _log.info("PLOT SEQ")
            plot_sequence(
                results, seq_loader, osp.join(output_dir, dataset_name, str(seq)),
                write_images, generate_attention_maps)

    # Build Hardware Performance Report String (Per-Sequence + Aggregate)
    hardware_report_str = ""
    if hardware_profiles:
        total_profiled_time = sum([p['time'] for p in hardware_profiles])
        total_profiled_frames = sum([p['frames'] for p in hardware_profiles])
        
        global_fps = total_profiled_frames / total_profiled_time if total_profiled_time > 0 else 0
        global_latency_ms = (total_profiled_time / total_profiled_frames) * 1000 if total_profiled_frames > 0 else 0
        max_peak_vram = max([p['vram'] for p in hardware_profiles])
        avg_peak_vram = sum([p['vram'] for p in hardware_profiles]) / len(hardware_profiles)

        hardware_report_str += "\n" + "="*80 + "\n"
        hardware_report_str += " COMPUTATIONAL PERFORMANCE & HARDWARE PROFILING (RTX 3090)\n"
        hardware_report_str += "="*80 + "\n"
        hardware_report_str += f"{'Sequence Name':<50} | {'Frames':<7} | {'FPS':<8} | {'Latency (ms)':<14} | {'Peak VRAM (MB)':<14}\n"
        hardware_report_str += "-"*105 + "\n"
        
        for p in hardware_profiles:
            hardware_report_str += f"{p['seq']:<50} | {p['frames']:<7} | {p['fps']:<8.2f} | {p['latency']:<14.2f} | {p['vram']:<14.2f}\n"
            
        hardware_report_str += "-"*105 + "\n"
        hardware_report_str += f"AGGREGATE / GLOBAL SUMMARY:\n"
        hardware_report_str += f" Total Processed Frames : {total_profiled_frames}\n"
        hardware_report_str += f" Total Profiling Time   : {total_profiled_time:.2f} s\n"
        hardware_report_str += f" Global Throughput      : {global_fps:.2f} FPS\n"
        hardware_report_str += f" Average Frame Latency  : {global_latency_ms:.2f} ms/frame\n"
        hardware_report_str += f" Maximum Peak VRAM      : {max_peak_vram:.2f} MB ({max_peak_vram/1024:.2f} GB)\n"
        hardware_report_str += f" Average Peak VRAM      : {avg_peak_vram:.2f} MB ({avg_peak_vram/1024:.2f} GB)\n"
        hardware_report_str += "="*80 + "\n"

        _log.info(hardware_report_str)

    if time_total:
        _log.info(f"RUNTIME ALL SEQS (w/o EVAL or IMG WRITE): "
                  f"{time_total:.2f} s for {num_frames} frames "
                  f"({num_frames / time_total:.2f} Hz)")

    if obj_detector_model is None:
        _log.info(f"EVAL:")

        summary, str_summary = evaluate_mot_accums(
            mot_accums,
            [str(s) for s in dataset if not s.no_gt])

        _log.info(f'\n{str_summary}')

        if output_dir is not None:
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
            summary_path = osp.join(
                output_dir, f"mot_results_{dataset_name}_{timestamp}.txt"
            )
            os.makedirs(output_dir, exist_ok=True)

            with open(summary_path, "w") as f:
                f.write(f"Dataset  : {dataset_name}\n")
                f.write(f"Timestamp: {timestamp}\n")
                f.write(f"Checkpoint: {obj_detect_checkpoint_file}\n")
                f.write("\n")
                f.write("--- MULTI-OBJECT TRACKING (MOT) METRICS ---\n")
                f.write(str_summary)
                f.write("\n")
                
                # Include both per-video and aggregate hardware data in the text file report
                if hardware_report_str:
                    f.write(hardware_report_str)
                    
            _log.info(f"MOT results and hardware performance report saved to: {summary_path}")

        return summary
        
    return mot_accums
