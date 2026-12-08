# ver 1:
# 1. create symlink first then 2. track 
# code is working  correctly. but i have to work on a part
import os
import subprocess

videos = [
    "gates-159-group-meeting-2019-04-03_0_image0",
    "gates-ai-lab-2019-02-08_0_image0",
    "jordan-hall-2019-04-22_0_image0",
    "nvidia-aud-2019-04-18_0_image0",
    "tressider-2019-03-16_1_image0",
    "bytes-cafe-2019-02-07_0_image2",
    "gates-basement-elevators-2019-01-17_1_image2",
    "huang-lane-2019-02-12_0_image2",
    "packard-poster-session-2019-03-20_2_image2",
    "cubberly-auditorium-2019-04-22_0_image4",
    "gates-ai-lab-2019-02-08_0_image4",
    "gates-basement-elevators-2019-01-17_1_image4",
    "gates-to-clark-2019-02-28_1_image4",
    "jordan-hall-2019-04-22_0_image4",
    "memorial-court-2019-03-16_0_image4",
    "packard-poster-session-2019-03-20_1_image4",
    "gates-basement-elevators-2019-01-17_1_image6",
    "jordan-hall-2019-04-22_0_image6",
    "memorial-court-2019-03-16_0_image6",
    "meyer-green-2019-03-16_0_image6",
    "packard-poster-session-2019-03-20_2_image6",
    "stlc-111-2019-04-19_0_image6",
    "svl-meeting-gates-2-2019-04-08_1_image6",
    "bytes-cafe-2019-02-07_0_image8",
    "clark-center-intersection-2019-02-28_0_image8",
    "jordan-hall-2019-04-22_0_image8",
    "packard-poster-session-2019-03-20_2_image8",
    "svl-meeting-gates-2-2019-04-08_0_image8",
]

# Configuration paths
SRC_PATH = "/home/nccs/Datasets/JRDB/train_dataset_with_activity/images"
DEST_PATH = "/home/nccs/GithubClones/Trackformer_forked/trackformer/data/JRDB_Demo"
CHECKPOINT = "models/egohumans_appearance2/checkpoint_epoch_15.pth"

os.makedirs(DEST_PATH, exist_ok=True)

print("==========================================")
print("PHASE 1: Creating Symlinks in JRDB_Demo")
print("==========================================")

successful_count = 0
failed_count = 0

for entry in videos:
    if "_image" not in entry:
        print(f"Skipping invalid format entry: {entry}")
        failed_count += 1
        continue
        
    parts = entry.split("_image")
    video_name = parts[0]
    camera_id = parts[1]
    folder_name = f"image_{camera_id}"
    
    source_video_dir = os.path.join(SRC_PATH, folder_name, video_name)
    dest_video_dir = os.path.join(DEST_PATH, entry)
    
    if os.path.isdir(source_video_dir):
        if not os.path.exists(dest_video_dir):
            abs_source_path = os.path.abspath(source_video_dir)
            os.symlink(abs_source_path, dest_video_dir)
            print(f"Created symlink: {entry} -> {abs_source_path}")
        else:
            print(f"Symlink already exists: {entry}")
        successful_count += 1
    else:
        print(f"Warning: Source directory not found -> {source_video_dir}")
        failed_count += 1

print("\n------------------------------------------")
print(f"Phase 1 Summary:")
print(f" - Successfully mapped / created symlinks : {successful_count}")
print(f" - Failed / skipped entries               : {failed_count}")
print(f" - Total entries in list                  : {len(videos)}")
print("------------------------------------------\n")

print("==========================================")
print("PHASE 2: Discovering Folders & Running Tracking Pipeline")
print("==========================================")

# Automatically fetch all directories present inside JRDB_Demo
resolved_videos = sorted([
    d for d in os.listdir(DEST_PATH)
    if os.path.isdir(os.path.join(DEST_PATH, d))
])

print(f"Found {len(resolved_videos)} directories in {DEST_PATH} to process.")

for resolved_name in resolved_videos:
    print(f"\nProcessing video stream: {resolved_name}")
    
    cmd = [
        "python", "src/track_summary.py", "with", "reid",
        "dataset_name=DEMO",
        f"obj_detect_checkpoint_file={CHECKPOINT}",
        f"data_root_dir=data/JRDB_Demo/{resolved_name}",
        f"output_dir=results/{resolved_name}_appearance",
        "write_images=debug"
    ]
    
    subprocess.run(cmd, check=True)

print("\nAll video streams processed successfully!")

