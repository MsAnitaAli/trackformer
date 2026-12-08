# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
Factory of tracking datasets.
"""
from typing import Union

from torch.utils.data import ConcatDataset

from .demo_sequence import DemoSequence
from .mot_wrapper import MOT17Wrapper, MOT20Wrapper, MOTS20Wrapper
from .egohumans_wrapper import EgohumansWrapper
from .egohumans_full_wrapper import EgohumansFullWrapper # added  to handle Egohumans_full dataset
from .jrdb_subset_wrapper import JRDBSubsetWrapper # added  to handle JRDB Subset daataset
from .jrdb_wrapper import JRDBWrapper # added to handle JRDB dataset

DATASETS = {}

# ── MOT17 ─────────────────────────────────────────────────────────────────────
for split in ['TRAIN', 'TEST', 'ALL', '01', '02', '03', '04', '05',
              '06', '07', '08', '09', '10', '11', '12', '13', '14']:
    for dets in ['DPM', 'FRCNN', 'SDP', 'ALL']:
        name = f'MOT17-{split}'
        if dets:
            name = f"{name}-{dets}"
        DATASETS[name] = (
            lambda kwargs, split=split, dets=dets: MOT17Wrapper(split, dets, **kwargs))

# ── MOT20 ─────────────────────────────────────────────────────────────────────
for split in ['TRAIN', 'TEST', 'ALL', '01', '02', '03', '04', '05', '06', '07', '08']:
    name = f'MOT20-{split}'
    DATASETS[name] = (
        lambda kwargs, split=split: MOT20Wrapper(split, **kwargs))

# ── MOTS20 ────────────────────────────────────────────────────────────────────
for split in ['TRAIN', 'TEST', 'ALL', '01', '02', '05', '06', '07', '09', '11', '12']:
    name = f'MOTS20-{split}'
    DATASETS[name] = (
        lambda kwargs, split=split: MOTS20Wrapper(split, **kwargs))

# ── EgoHumans (subset) ────────────────────────────────────────────────────────
for split in ['TRAIN', 'VAL', 'TEST', 'ALL']:
    name = f'Egohumans-{split}'
    DATASETS[name] = (
        lambda kwargs, split=split: EgohumansWrapper(split, **kwargs))

# Individual sequences for subset
egohuman_seqs = [
    'fencing_004_fencing_aria01_rgb', 'fencing_004_fencing_aria02_rgb',
    'fencing_004_fencing_aria03_rgb', 'legoassemble_002_legoassemble_aria01_rgb',
    'legoassemble_002_legoassemble_aria02_rgb', 'legoassemble_002_legoassemble_aria03_rgb',
    'tagging_004_tagging_aria01_rgb', 'tagging_004_tagging_aria02_rgb',
    'tagging_004_tagging_aria03_rgb', 'tagging_004_tagging_aria04_rgb',
    'fencing_013_fencing_aria01_rgb', 'fencing_013_fencing_aria03_rgb',
    'legoassemble_005_legoassemble_aria01_rgb',
    'legoassemble_005_legoassemble_aria03_rgb', 'tagging_008_tagging_aria01_rgb',
    'tagging_008_tagging_aria03_rgb', 'tagging_008_tagging_aria04_rgb',
    'fencing_014_fencing_aria03_rgb',
    'legoassemble_006_legoassemble_aria01_rgb', 'legoassemble_006_legoassemble_aria02_rgb',
    'legoassemble_006_legoassemble_aria03_rgb', 'tagging_013_tagging_aria01_rgb',
    'tagging_013_tagging_aria02_rgb', 'tagging_013_tagging_aria03_rgb',
    'tagging_013_tagging_aria04_rgb',
]
for seq in egohuman_seqs:
    DATASETS[seq] = (
        lambda kwargs, seq=seq: EgohumansWrapper(seq, **kwargs))

# ── EgoHumans Full ────────────────────────────────────────────────────────────
for split in ['TRAIN', 'VAL', 'TEST', 'ALL']:
    name = f'Egohumans_full-{split}' ## Modified for egohumans_full
    DATASETS[name] = (
        lambda kwargs, split=split: EgohumansFullWrapper(split, **kwargs)) # Modified for egohumans_full


# Individual sequences for full dataset
egohuman_full_seqs = [
	    'tagging_001_tagging_aria01_rgb', 'tagging_001_tagging_aria02_rgb',
            'tagging_001_tagging_aria03_rgb', 'tagging_001_tagging_aria04_rgb',
            'tagging_002_tagging_aria01_rgb', 'tagging_002_tagging_aria02_rgb',
            'tagging_002_tagging_aria03_rgb', 'tagging_002_tagging_aria04_rgb',
            'tagging_003_tagging_aria01_rgb', 'tagging_003_tagging_aria02_rgb',
            'tagging_003_tagging_aria03_rgb', 'tagging_003_tagging_aria04_rgb',
            'tagging_004_tagging_aria01_rgb', 'tagging_004_tagging_aria02_rgb',
            'tagging_004_tagging_aria03_rgb', 'tagging_004_tagging_aria04_rgb',
            'tagging_005_tagging_aria01_rgb', 'tagging_005_tagging_aria02_rgb',
            'tagging_005_tagging_aria03_rgb', 'tagging_005_tagging_aria04_rgb',
            'tagging_006_tagging_aria01_rgb', 'tagging_006_tagging_aria02_rgb',
            'tagging_006_tagging_aria03_rgb', 'tagging_006_tagging_aria04_rgb',
            'tagging_007_tagging_aria01_rgb', 'tagging_007_tagging_aria02_rgb',
            'tagging_007_tagging_aria03_rgb', 'tagging_007_tagging_aria04_rgb',
            'tagging_008_tagging_aria01_rgb', 
            'tagging_008_tagging_aria03_rgb', 'tagging_008_tagging_aria04_rgb',
            'tagging_009_tagging_aria01_rgb', 
            'tagging_009_tagging_aria03_rgb', 'tagging_009_tagging_aria04_rgb',
            'tagging_010_tagging_aria01_rgb', 
            'tagging_010_tagging_aria03_rgb', 'tagging_010_tagging_aria04_rgb',
            'legoassemble_001_legoassemble_aria02_rgb',
            'legoassemble_003_legoassemble_aria01_rgb', 'legoassemble_003_legoassemble_aria02_rgb',
            'legoassemble_003_legoassemble_aria03_rgb',
            'legoassemble_004_legoassemble_aria01_rgb', 'legoassemble_004_legoassemble_aria02_rgb',
            'legoassemble_005_legoassemble_aria01_rgb', 
            'legoassemble_005_legoassemble_aria03_rgb',
            'fencing_001_fencing_aria01_rgb', 'fencing_001_fencing_aria02_rgb',
            'fencing_001_fencing_aria03_rgb',
            'fencing_002_fencing_aria01_rgb', 'fencing_002_fencing_aria02_rgb',
            'fencing_002_fencing_aria03_rgb',
            'fencing_003_fencing_aria01_rgb', 'fencing_003_fencing_aria02_rgb',
            'fencing_003_fencing_aria03_rgb',
            'fencing_004_fencing_aria01_rgb', 'fencing_004_fencing_aria02_rgb',
            'fencing_004_fencing_aria03_rgb',
            'fencing_005_fencing_aria01_rgb', 'fencing_005_fencing_aria02_rgb',
            'fencing_005_fencing_aria03_rgb',
            'fencing_006_fencing_aria01_rgb', 'fencing_006_fencing_aria02_rgb',
            'fencing_006_fencing_aria03_rgb',
            'fencing_008_fencing_aria01_rgb', 'fencing_008_fencing_aria02_rgb',
            'fencing_008_fencing_aria03_rgb',
            'fencing_009_fencing_aria01_rgb', 'fencing_009_fencing_aria02_rgb',
            'fencing_009_fencing_aria03_rgb',
            'fencing_011_fencing_aria03_rgb',
            'fencing_014_fencing_aria03_rgb',
            'tagging_011_tagging_aria01_rgb', 
            'tagging_011_tagging_aria03_rgb', 'tagging_011_tagging_aria04_rgb',
            'tagging_012_tagging_aria01_rgb', 'tagging_012_tagging_aria02_rgb',
            'tagging_012_tagging_aria03_rgb', 'tagging_012_tagging_aria04_rgb',
            'legoassemble_002_legoassemble_aria01_rgb', 'legoassemble_002_legoassemble_aria02_rgb',
            'legoassemble_002_legoassemble_aria03_rgb',
            'fencing_012_fencing_aria01_rgb',
            'fencing_012_fencing_aria03_rgb',            
            'fencing_013_fencing_aria01_rgb',
            'fencing_013_fencing_aria03_rgb' ,
            'tagging_013_tagging_aria01_rgb', 'tagging_013_tagging_aria02_rgb',
            'tagging_013_tagging_aria03_rgb', 'tagging_013_tagging_aria04_rgb',
            'tagging_014_tagging_aria01_rgb', 'tagging_014_tagging_aria02_rgb',
            'tagging_014_tagging_aria03_rgb', 'tagging_014_tagging_aria04_rgb', 
            'legoassemble_006_legoassemble_aria01_rgb',   'legoassemble_006_legoassemble_aria02_rgb',
            'legoassemble_006_legoassemble_aria03_rgb',
            'fencing_010_fencing_aria01_rgb', 'fencing_010_fencing_aria02_rgb',
            'fencing_010_fencing_aria03_rgb'
            ]

for seq in egohuman_full_seqs:
    DATASETS[seq] = (
        lambda kwargs, seq=seq: EgohumansFullWrapper(seq, **kwargs))

# ── JRDB (subset) ────────────────────────────────────────────────────────
for split in ['TRAIN', 'VAL', 'TEST', 'ALL']:
    name = f'JRDB_Subset-{split}'  # Updated with the underscore  # previously we used this  name = f'JRDBSubset-{split}'
    DATASETS[name] = (
        lambda kwargs, split=split: JRDBSubsetWrapper(split, **kwargs))

# Individual sequences for subset
jrdb_subset_seqs = [
    'cubberly-auditorium-2019-04-22_1_image0', 'jordan-hall-2019-04-22_0_image0',
    'cubberly-auditorium-2019-04-22_1_image2' , 'jordan-hall-2019-04-22_0_image2',
    'cubberly-auditorium-2019-04-22_1_image4', 'jordan-hall-2019-04-22_0_image4',
    ]
for seq in jrdb_subset_seqs:
    DATASETS[seq] = (
        lambda kwargs, seq=seq: JRDBSubsetWrapper(seq, **kwargs))

# ── JRDB (full) ────────────────────────────────────────────────────────
for split in ['TRAIN', 'VAL', 'TEST', 'ALL']:
    name = f'JRDB-{split}'  
    DATASETS[name] = (
        lambda kwargs, split=split: JRDBWrapper(split, **kwargs))

# Individual sequences for JRDB 
# this part is optional, we can use it to debug using individual file names
# if we add few file names, then we can debug using those names only
jrdb_seqs = [
    # Train (105 streams)
    'bytes-cafe-2019-02-07_0_image0',
    'bytes-cafe-2019-02-07_0_image2',
    'bytes-cafe-2019-02-07_0_image4',
    'bytes-cafe-2019-02-07_0_image6',
    'bytes-cafe-2019-02-07_0_image8',
    'clark-center-2019-02-28_0_image0',
    'clark-center-2019-02-28_0_image2',
    'clark-center-2019-02-28_0_image4',
    'clark-center-2019-02-28_0_image6',
    'clark-center-2019-02-28_0_image8',
    'clark-center-intersection-2019-02-28_0_image0',
    'clark-center-intersection-2019-02-28_0_image2',
    'clark-center-intersection-2019-02-28_0_image4',
    'clark-center-intersection-2019-02-28_0_image6',
    'clark-center-intersection-2019-02-28_0_image8',
    'gates-159-group-meeting-2019-04-03_0_image0',
    'gates-159-group-meeting-2019-04-03_0_image2',
    'gates-159-group-meeting-2019-04-03_0_image4',
    'gates-159-group-meeting-2019-04-03_0_image6',
    'gates-159-group-meeting-2019-04-03_0_image8',
    'gates-ai-lab-2019-02-08_0_image0',
    'gates-ai-lab-2019-02-08_0_image2',
    'gates-ai-lab-2019-02-08_0_image4',
    'gates-ai-lab-2019-02-08_0_image6',
    'gates-ai-lab-2019-02-08_0_image8',
    'gates-basement-elevators-2019-01-17_1_image0',
    'gates-basement-elevators-2019-01-17_1_image2',
    'gates-basement-elevators-2019-01-17_1_image4',
    'gates-basement-elevators-2019-01-17_1_image6',
    'gates-basement-elevators-2019-01-17_1_image8',
    'hewlett-packard-intersection-2019-01-24_0_image0',
    'hewlett-packard-intersection-2019-01-24_0_image2',
    'hewlett-packard-intersection-2019-01-24_0_image4',
    'hewlett-packard-intersection-2019-01-24_0_image6',
    'hewlett-packard-intersection-2019-01-24_0_image8',
    'huang-2-2019-01-25_0_image0',
    'huang-2-2019-01-25_0_image2',
    'huang-2-2019-01-25_0_image4',
    'huang-2-2019-01-25_0_image6',
    'huang-2-2019-01-25_0_image8',
    'huang-basement-2019-01-25_0_image0',
    'huang-basement-2019-01-25_0_image2',
    'huang-basement-2019-01-25_0_image4',
    'huang-basement-2019-01-25_0_image6',
    'huang-basement-2019-01-25_0_image8',
    'huang-lane-2019-02-12_0_image0',
    'huang-lane-2019-02-12_0_image2',
    'huang-lane-2019-02-12_0_image4',
    'huang-lane-2019-02-12_0_image6',
    'huang-lane-2019-02-12_0_image8',
    'jordan-hall-2019-04-22_0_image0',
    'jordan-hall-2019-04-22_0_image2',
    'jordan-hall-2019-04-22_0_image4',
    'jordan-hall-2019-04-22_0_image6',
    'jordan-hall-2019-04-22_0_image8',
    'memorial-court-2019-03-16_0_image0',
    'memorial-court-2019-03-16_0_image2',
    'memorial-court-2019-03-16_0_image4',
    'memorial-court-2019-03-16_0_image6',
    'memorial-court-2019-03-16_0_image8',
    'packard-poster-session-2019-03-20_0_image0',
    'packard-poster-session-2019-03-20_0_image2',
    'packard-poster-session-2019-03-20_0_image4',
    'packard-poster-session-2019-03-20_0_image6',
    'packard-poster-session-2019-03-20_0_image8',
    'packard-poster-session-2019-03-20_1_image0',
    'packard-poster-session-2019-03-20_1_image2',
    'packard-poster-session-2019-03-20_1_image4',
    'packard-poster-session-2019-03-20_1_image6',
    'packard-poster-session-2019-03-20_1_image8',
    'packard-poster-session-2019-03-20_2_image0',
    'packard-poster-session-2019-03-20_2_image2',
    'packard-poster-session-2019-03-20_2_image4',
    'packard-poster-session-2019-03-20_2_image6',
    'packard-poster-session-2019-03-20_2_image8',
    'stlc-111-2019-04-19_0_image0',
    'stlc-111-2019-04-19_0_image2',
    'stlc-111-2019-04-19_0_image4',
    'stlc-111-2019-04-19_0_image6',
    'stlc-111-2019-04-19_0_image8',
    'svl-meeting-gates-2-2019-04-08_0_image0',
    'svl-meeting-gates-2-2019-04-08_0_image2',
    'svl-meeting-gates-2-2019-04-08_0_image4',
    'svl-meeting-gates-2-2019-04-08_0_image6',
    'svl-meeting-gates-2-2019-04-08_0_image8',
    'svl-meeting-gates-2-2019-04-08_1_image0',
    'svl-meeting-gates-2-2019-04-08_1_image2',
    'svl-meeting-gates-2-2019-04-08_1_image4',
    'svl-meeting-gates-2-2019-04-08_1_image6',
    'svl-meeting-gates-2-2019-04-08_1_image8',
    'tressider-2019-03-16_0_image0',
    'tressider-2019-03-16_0_image2',
    'tressider-2019-03-16_0_image4',
    'tressider-2019-03-16_0_image6',
    'tressider-2019-03-16_0_image8',
    'tressider-2019-03-16_1_image0',
    'tressider-2019-03-16_1_image2',
    'tressider-2019-03-16_1_image4',
    'tressider-2019-03-16_1_image6',
    'tressider-2019-03-16_1_image8',
    'tressider-2019-04-26_2_image0',
    'tressider-2019-04-26_2_image2',
    'tressider-2019-04-26_2_image4',
    'tressider-2019-04-26_2_image6',
    'tressider-2019-04-26_2_image8',

    # Val (30 streams)
    'clark-center-2019-02-28_1_image0',
    'clark-center-2019-02-28_1_image2',
    'clark-center-2019-02-28_1_image4',
    'clark-center-2019-02-28_1_image6',
    'clark-center-2019-02-28_1_image8',
    'cubberly-auditorium-2019-04-22_0_image0',
    'cubberly-auditorium-2019-04-22_0_image2',
    'cubberly-auditorium-2019-04-22_0_image4',
    'cubberly-auditorium-2019-04-22_0_image6',
    'cubberly-auditorium-2019-04-22_0_image8',
    'forbes-cafe-2019-01-22_0_image0',
    'forbes-cafe-2019-01-22_0_image2',
    'forbes-cafe-2019-01-22_0_image4',
    'forbes-cafe-2019-01-22_0_image6',
    'forbes-cafe-2019-01-22_0_image8',
    'gates-to-clark-2019-02-28_1_image0',
    'gates-to-clark-2019-02-28_1_image2',
    'gates-to-clark-2019-02-28_1_image4',
    'gates-to-clark-2019-02-28_1_image6',
    'gates-to-clark-2019-02-28_1_image8',
    'meyer-green-2019-03-16_0_image0',
    'meyer-green-2019-03-16_0_image2',
    'meyer-green-2019-03-16_0_image4',
    'meyer-green-2019-03-16_0_image6',
    'meyer-green-2019-03-16_0_image8',
    'nvidia-aud-2019-04-18_0_image0',
    'nvidia-aud-2019-04-18_0_image2',
    'nvidia-aud-2019-04-18_0_image4',
    'nvidia-aud-2019-04-18_0_image6',
    'nvidia-aud-2019-04-18_0_image8',

    # Test (135 streams)
    'cubberly-auditorium-2019-04-22_1_image0',
    'cubberly-auditorium-2019-04-22_1_image2',
    'cubberly-auditorium-2019-04-22_1_image4',
    'cubberly-auditorium-2019-04-22_1_image6',
    'cubberly-auditorium-2019-04-22_1_image8',
    'discovery-walk-2019-02-28_0_image0',
    'discovery-walk-2019-02-28_0_image2',
    'discovery-walk-2019-02-28_0_image4',
    'discovery-walk-2019-02-28_0_image6',
    'discovery-walk-2019-02-28_0_image8',
    'discovery-walk-2019-02-28_1_image0',
    'discovery-walk-2019-02-28_1_image2',
    'discovery-walk-2019-02-28_1_image4',
    'discovery-walk-2019-02-28_1_image6',
    'discovery-walk-2019-02-28_1_image8',
    'food-trucks-2019-02-12_0_image0',
    'food-trucks-2019-02-12_0_image2',
    'food-trucks-2019-02-12_0_image4',
    'food-trucks-2019-02-12_0_image6',
    'food-trucks-2019-02-12_0_image8',
    'gates-ai-lab-2019-04-17_0_image0',
    'gates-ai-lab-2019-04-17_0_image2',
    'gates-ai-lab-2019-04-17_0_image4',
    'gates-ai-lab-2019-04-17_0_image6',
    'gates-ai-lab-2019-04-17_0_image8',
    'gates-basement-elevators-2019-01-17_0_image0',
    'gates-basement-elevators-2019-01-17_0_image2',
    'gates-basement-elevators-2019-01-17_0_image4',
    'gates-basement-elevators-2019-01-17_0_image6',
    'gates-basement-elevators-2019-01-17_0_image8',
    'gates-foyer-2019-01-17_0_image0',
    'gates-foyer-2019-01-17_0_image2',
    'gates-foyer-2019-01-17_0_image4',
    'gates-foyer-2019-01-17_0_image6',
    'gates-foyer-2019-01-17_0_image8',
    'gates-to-clark-2019-02-28_0_image0',
    'gates-to-clark-2019-02-28_0_image2',
    'gates-to-clark-2019-02-28_0_image4',
    'gates-to-clark-2019-02-28_0_image6',
    'gates-to-clark-2019-02-28_0_image8',
    'hewlett-class-2019-01-23_0_image0',
    'hewlett-class-2019-01-23_0_image2',
    'hewlett-class-2019-01-23_0_image4',
    'hewlett-class-2019-01-23_0_image6',
    'hewlett-class-2019-01-23_0_image8',
    'hewlett-class-2019-01-23_1_image0',
    'hewlett-class-2019-01-23_1_image2',
    'hewlett-class-2019-01-23_1_image4',
    'hewlett-class-2019-01-23_1_image6',
    'hewlett-class-2019-01-23_1_image8',
    'huang-2-2019-01-25_1_image0',
    'huang-2-2019-01-25_1_image2',
    'huang-2-2019-01-25_1_image4',
    'huang-2-2019-01-25_1_image6',
    'huang-2-2019-01-25_1_image8',
    'huang-intersection-2019-01-22_0_image0',
    'huang-intersection-2019-01-22_0_image2',
    'huang-intersection-2019-01-22_0_image4',
    'huang-intersection-2019-01-22_0_image6',
    'huang-intersection-2019-01-22_0_image8',
    'indoor-coupa-cafe-2019-02-06_0_image0',
    'indoor-coupa-cafe-2019-02-06_0_image2',
    'indoor-coupa-cafe-2019-02-06_0_image4',
    'indoor-coupa-cafe-2019-02-06_0_image6',
    'indoor-coupa-cafe-2019-02-06_0_image8',
    'lomita-serra-intersection-2019-01-30_0_image0',
    'lomita-serra-intersection-2019-01-30_0_image2',
    'lomita-serra-intersection-2019-01-30_0_image4',
    'lomita-serra-intersection-2019-01-30_0_image6',
    'lomita-serra-intersection-2019-01-30_0_image8',
    'meyer-green-2019-03-16_1_image0',
    'meyer-green-2019-03-16_1_image2',
    'meyer-green-2019-03-16_1_image4',
    'meyer-green-2019-03-16_1_image6',
    'meyer-green-2019-03-16_1_image8',
    'nvidia-aud-2019-01-25_0_image0',
    'nvidia-aud-2019-01-25_0_image2',
    'nvidia-aud-2019-01-25_0_image4',
    'nvidia-aud-2019-01-25_0_image6',
    'nvidia-aud-2019-01-25_0_image8',
    'nvidia-aud-2019-04-18_1_image0',
    'nvidia-aud-2019-04-18_1_image2',
    'nvidia-aud-2019-04-18_1_image4',
    'nvidia-aud-2019-04-18_1_image6',
    'nvidia-aud-2019-04-18_1_image8',
    'nvidia-aud-2019-04-18_2_image0',
    'nvidia-aud-2019-04-18_2_image2',
    'nvidia-aud-2019-04-18_2_image4',
    'nvidia-aud-2019-04-18_2_image6',
    'nvidia-aud-2019-04-18_2_image8',
    'outdoor-coupa-cafe-2019-02-06_0_image0',
    'outdoor-coupa-cafe-2019-02-06_0_image2',
    'outdoor-coupa-cafe-2019-02-06_0_image4',
    'outdoor-coupa-cafe-2019-02-06_0_image6',
    'outdoor-coupa-cafe-2019-02-06_0_image8',
    'quarry-road-2019-02-28_0_image0',
    'quarry-road-2019-02-28_0_image2',
    'quarry-road-2019-02-28_0_image4',
    'quarry-road-2019-02-28_0_image6',
    'quarry-road-2019-02-28_0_image8',
    'serra-street-2019-01-30_0_image0',
    'serra-street-2019-01-30_0_image2',
    'serra-street-2019-01-30_0_image4',
    'serra-street-2019-01-30_0_image6',
    'serra-street-2019-01-30_0_image8',
    'stlc-111-2019-04-19_1_image0',
    'stlc-111-2019-04-19_1_image2',
    'stlc-111-2019-04-19_1_image4',
    'stlc-111-2019-04-19_1_image6',
    'stlc-111-2019-04-19_1_image8',
    'stlc-111-2019-04-19_2_image0',
    'stlc-111-2019-04-19_2_image2',
    'stlc-111-2019-04-19_2_image4',
    'stlc-111-2019-04-19_2_image6',
    'stlc-111-2019-04-19_2_image8',
    'tressider-2019-03-16_2_image0',
    'tressider-2019-03-16_2_image2',
    'tressider-2019-03-16_2_image4',
    'tressider-2019-03-16_2_image6',
    'tressider-2019-03-16_2_image8',
    'tressider-2019-04-26_0_image0',
    'tressider-2019-04-26_0_image2',
    'tressider-2019-04-26_0_image4',
    'tressider-2019-04-26_0_image6',
    'tressider-2019-04-26_0_image8',
    'tressider-2019-04-26_1_image0',
    'tressider-2019-04-26_1_image2',
    'tressider-2019-04-26_1_image4',
    'tressider-2019-04-26_1_image6',
    'tressider-2019-04-26_1_image8',
    'tressider-2019-04-26_3_image0',
    'tressider-2019-04-26_3_image2',
    'tressider-2019-04-26_3_image4',
    'tressider-2019-04-26_3_image6',
    'tressider-2019-04-26_3_image8',
]
   
for seq in jrdb_seqs:
    DATASETS[seq] = (
        lambda kwargs, seq=seq: JRDBWrapper(seq, **kwargs))

# ── Demo ──────────────────────────────────────────────────────────────────────
DATASETS['DEMO'] = (lambda kwargs: [DemoSequence(**kwargs), ])


class TrackDatasetFactory:
    """A central class to manage the individual dataset loaders."""

    def __init__(self, datasets: Union[str, list], **kwargs) -> None:
        if isinstance(datasets, str):
            datasets = [datasets]

        self._data = None
        for dataset in datasets:
            assert dataset in DATASETS, f"[!] Dataset not found: {dataset}"

            if self._data is None:
                self._data = DATASETS[dataset](kwargs)
            else:
                self._data = ConcatDataset(
                    [self._data, DATASETS[dataset](kwargs)]
                )

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int):
        return self._data[idx]
