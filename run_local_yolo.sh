#!/usr/bin/env bash
# run_local_yolo.sh - runs ultralytics predict but forces Python to load your local ultralytics_local first
# Usage: ./run_local_yolo.sh detect predict model="runs/detect/train/weights/best1.pt" source="/path/to/video.mp4"
export PYTHONPATH="$(pwd)/ultralytics_local:${PYTHONPATH}"
python3 -m ultralytics.yolo.v8.detect.predict "$@"
