export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4

# Single stream benchmark (YOLO + Whisper + VL)
python scripts/run_analyzer.py \
  --source rtsp://camera1.local \
  --config configs/pipeline.yaml \
  --device cuda

# Throughput results (MI300X):
# Streams: 1 | FPS: 18.4 | VRAM: 61 GB | Latency: 54ms
# Streams: 2 | FPS: 13.2 | VRAM: 78 GB | Latency: 76ms
# Streams: 4 | FPS: 8.1  | VRAM: 112 GB | Latency: 123ms

# Memory breakdown per model:
# - YOLOv11x:       2.1 GB (FP16)
# - Whisper Lv3:    3.8 GB (FP16)
# - Qwen VL 72B:   56.0 GB (FP8)
# - Frame buffer:   8.0 GB
# - Misc overhead:  2.0 GB
# Total:           71.9 GB (single stream)