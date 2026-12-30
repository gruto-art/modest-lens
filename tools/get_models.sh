#!/bin/bash
# Downloads the models (about 200 MB of traffic, 90 MB kept). Each has its own licence, see README.
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p models; PY="${PYTHON:-python3}"; G=https://storage.googleapis.com/mediapipe-models
get() { [ -s "models/$1" ] || { echo "$1"; curl -fsSL -o "models/$1.part" "$2" && mv "models/$1.part" "models/$1"; }; }
get selfie_multiclass.tflite $G/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite
get pose_lite.task           $G/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
get face_landmarker.task     $G/face_landmarker/face_landmarker/float16/1/face_landmarker.task
get yunet.onnx               https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
get migan.onnx               https://huggingface.co/andraniksargsyan/migan/resolve/main/migan_pipeline_v2.onnx
get yolo11n_seg.onnx         https://huggingface.co/mobilint/YOLO11n-seg/resolve/main/yolo11n-seg.onnx
if [ ! -s models/genderage.onnx ]; then
  get buffalo_s.zip          https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip
  unzip -joq models/buffalo_s.zip '*genderage.onnx' -d models; chmod 644 models/genderage.onnx; rm models/buffalo_s.zip
fi
$PY tools/fix_batch.py models/yolo11n_seg.onnx models/yolo11n_seg_b1.onnx
$PY tools/cut_migan.py
echo done
