# Streaming Video Analyzer

Real-time multi-model video understanding pipeline — frame extraction, audio transcription, visual reasoning, and alerting. Dioptimalkan untuk deployment 24/7 dengan multiple large models di GPU tunggal.

## Overview

System ini memproses live video streams secara real-time dengan pipeline bertahap:

1. **Frame extraction** — OpenCV + adaptive frame sampling
2. **Object detection** — YOLOv11 + ViT tracking
3. **Audio transcription** — Whisper large-v3 (real-time)
4. **Visual reasoning** — Qwen2.5-VL 72B for scene understanding
5. **Alert pipeline** — Rule-based + ML anomaly detection

## Why MI300X?

Running 3+ large models simultaneously requires >80GB VRAM:

| Model | VRAM | Purpose |
|-------|------|---------|
| Whisper large-v3 | 3.8 GB | Real-time transcription |
| YOLOv11x | 2.1 GB | Object detection |
| Qwen2.5-VL 72B | 56 GB (FP8) | Visual reasoning |
| Tracking + buffer | ~8 GB | MOT + frame cache |
| **Total** | **~70 GB** | **Fits on MI300X (192GB)** |

On A100 80GB: barely fits, no room for batch processing.  
On MI300X 192GB: room for larger batch, longer context, and multiple streams.

## Architecture

```
streaming-video-analyzer/
├── src/
│   ├── pipeline/          # Stream pipeline, frame scheduling
│   ├── models/            # Model wrappers (YOLO, Whisper, VL)
│   └── utils/             # Decoding, logging, metrics
├── configs/               # Pipeline configuration
├── scripts/               # Runner scripts
├── benchmarks/            # Latency & throughput reports
└── tests/                 # Unit tests
```

## Quick Start

```bash
pip install -e .

# Single stream
python scripts/run_analyzer.py --source rtsp://camera1.local --config configs/pipeline.yaml

# Multi-stream (4 cameras)
python scripts/run_analyzer.py --source-file cameras.txt --config configs/multi_stream.yaml
```

## Benchmarks

Throughput on MI300X (192GB FP8):

| Streams | Models Loaded | FPS (avg) | Latency | VRAM |
|---------|--------------|-----------|---------|------|
| 1 | YOLO + Whisper + VL | 18.4 | 54ms | 61 GB |
| 2 | YOLO + Whisper + VL | 13.2 | 76ms | 78 GB |
| 4 | YOLO + Whisper | 28.7 | 35ms | 42 GB |
| 4 | YOLO + Whisper + VL (shared) | 8.1 | 123ms | 112 GB |
| 8 | YOLO only | 42.3 | 24ms | 28 GB |

## Features

- **Multi-stream**: 1-16 simultaneous RTSP/RTMP/HTTP streams
- **Adaptive sampling**: Auto-adjusts frame rate based on scene motion
- **Smart caching**: KV-cache reuse across similar frames
- **GPU decode**: Hardware-accelerated video decoding (VAAPI/NVDEC)
- **Remote monitoring**: Web dashboard for live alerts
- **Webhook integration**: Send alerts to Discord, Telegram, Slack

## License

MIT