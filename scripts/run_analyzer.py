#!/usr/bin/env python3
"""Main entry point for running the video analysis pipeline."""

import argparse
import asyncio
import logging
import sys

from src.pipeline.stream import StreamPipeline
from src.pipeline.scheduler import FrameScheduler
from src.models.detector import ObjectDetector
from src.models.transcriber import AudioTranscriber
from src.models.vlm import VisionLanguageModel


def parse_args():
    parser = argparse.ArgumentParser(description="Streaming Video Analyzer")
    parser.add_argument("--source", type=str, help="RTSP/RTMP/HTTP source URL")
    parser.add_argument("--source-file", type=str, help="File with list of source URLs")
    parser.add_argument("--config", type=str, default="configs/pipeline.yaml")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    import yaml
    with open(args.config) as f:
        config = yaml.safe_load(f)

    sources = []
    if args.source:
        sources.append(args.source)
    if args.source_file:
        with open(args.source_file) as f:
            sources.extend([line.strip() for line in f if line.strip()])

    if not sources:
        print("Error: no source provided. Use --source or --source-file")
        sys.exit(1)

    print(f"=== Streaming Video Analyzer ===")
    print(f"Config: {args.config}")
    print(f"Sources: {sources}")
    print(f"Device: {args.device}")

    # Initialize pipeline
    pipeline = StreamPipeline(
        sources=sources,
        config=config,
        device=args.device,
    )

    try:
        asyncio.run(pipeline.run())
    except KeyboardInterrupt:
        print("\nShutting down...")
    except Exception as e:
        logging.error(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()