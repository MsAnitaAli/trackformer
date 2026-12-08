!/bin/bash
# ver1. seed1=42 — with reid
python src/track_summary_footprint.py with \
    reid \
    seed=42
    dataset_name=Egohumans_full-TEST \
    obj_detect_checkpoint_file=models/egohumans_appearance2/checkpoint_epoch_15.pth \
    output_dir=results/appearance2_seed1_eval_reid_TEST_footprint \
    write_images=False
