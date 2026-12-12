"""Step 1 - Detect and track people with YOLOv8-pose + ByteTrack.

Outputs one row per (frame, person) with the bounding box and the 17 COCO
keypoints (x, y, confidence). Everything downstream (physics, gait metrics)
works from this CSV, so tracking only has to run once.

Usage:
    python track.py --video data/vtest.avi --out outputs/tracks.csv
"""
import argparse
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

KPTS = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder",
        "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
        "l_knee", "r_knee", "l_ankle", "r_ankle"]


def run(video, out, model="yolov8s-pose.pt", imgsz=1280, conf=0.4, fps=7.0):
    # PETS 2009 S2L1 was captured at ~7 fps; the AVI header says 10, which is wrong.
    yolo = YOLO(model)
    rows = []
    # persist=True keeps ByteTrack state between frames -> stable IDs
    for i, r in enumerate(yolo.track(video, imgsz=imgsz, conf=conf, classes=[0],
                                     tracker="bytetrack.yaml", persist=True,
                                     stream=True, verbose=False)):
        if r.boxes.id is None:
            continue
        ids = r.boxes.id.int().tolist()
        boxes = r.boxes.xyxy.tolist()
        kp = r.keypoints.data.tolist()  # (n, 17, 3)
        for tid, b, k in zip(ids, boxes, kp):
            row = {"frame": i, "t": i / fps, "id": tid,
                   "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]}
            for name, (x, y, c) in zip(KPTS, k):
                row[f"{name}_x"], row[f"{name}_y"], row[f"{name}_c"] = x, y, c
            rows.append(row)
        if i % 100 == 0:
            print(f"frame {i}: {len(ids)} people")
    df = pd.DataFrame(rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"saved {len(df)} detections, {df['id'].nunique()} track IDs, fps={fps}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="data/vtest.avi")
    ap.add_argument("--out", default="outputs/tracks.csv")
    ap.add_argument("--model", default="yolov8s-pose.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--fps", type=float, default=7.0)
    run(**vars(ap.parse_args()))
