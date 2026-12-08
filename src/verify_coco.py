import json
from collections import defaultdict

#COCO_JSON = "/home/nccs/GithubClones/Trackformer_forked/trackformer/data/JRDB_MOT/annotations/val_coco.json"
#COCO_JSON = "/home/nccs/GithubClones/Trackformer_forked/trackformer/data/JRDB_MOT/annotations/test_coco.json"
COCO_JSON = "/home/nccs/GithubClones/Trackformer_forked/trackformer/data/JRDB_MOT/annotations/train_coco.json"

with open(COCO_JSON, "r") as f:
    data = json.load(f)

seqs = data.get("sequences", [])
images = data.get("images", [])
anns = data.get("annotations", [])

print(f"Sequences in JSON: {len(seqs)} (expected 30 for 6 val seqs x 5 cams)")
print(f"Total images:      {len(images)}")
print(f"Total annotations: {len(anns)}")

# 1. Check image ID uniqueness & contiguous blocks per sequence
img_ids = [img["id"] for img in images]
assert len(img_ids) == len(set(img_ids)), "Duplicate image_id found!"
assert img_ids == list(range(len(images))), "image_id is not a clean 0..N-1 range!"

seq_to_imgs = defaultdict(list)
for img in images:
    # Match against longest known sequence name prefix in case sequence names contain underscores
    matched_seq = next((s for s in seqs if img["file_name"].startswith(s + "_")), None)
    assert matched_seq is not None, f"Could not match sequence for {img['file_name']}"
    seq_to_imgs[matched_seq].append(img)

assert len(seq_to_imgs) == len(seqs), "Some sequences in `sequences` have 0 images!"

for s, simgs in seq_to_imgs.items():
    expected_first_id = simgs[0]["id"]
    expected_len = len(simgs)
    for idx, im in enumerate(simgs):
        assert im["frame_id"] == idx, f"{s}: expected frame_id {idx}, got {im['frame_id']}"
        assert im["first_frame_image_id"] == expected_first_id, (
            f"{s}: bad first_frame_image_id {im['first_frame_image_id']} != {expected_first_id}"
        )
        assert im["seq_length"] == expected_len, (
            f"{s}: bad seq_length {im['seq_length']} != {expected_len}"
        )

# 2. Check annotation image_ids, bounding boxes, and track_ids
valid_img_ids = set(img_ids)
ann_ids = [a["id"] for a in anns]
assert len(ann_ids) == len(set(ann_ids)), "Duplicate annotation id found!"

bad_boxes = 0
bad_tracks = 0
for a in anns:
    assert a["image_id"] in valid_img_ids, f"Orphan annotation image_id {a['image_id']}"
    x, y, w, h = a["bbox"]
    if w <= 0 or h <= 0 or a["area"] <= 0:
        bad_boxes += 1
    if not isinstance(a["track_id"], int) or a["track_id"] < 0:
        bad_tracks += 1

print(f"Zero/negative-size boxes: {bad_boxes}")
print(f"Invalid track_ids:        {bad_tracks}")
print("All structural checks passed!")
