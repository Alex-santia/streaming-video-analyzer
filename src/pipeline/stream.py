"""Stream pipeline orchestrator handling frame processing, model inference, and alerts."""

import asyncio
import time
import logging
from typing import List

logger = logging.getLogger(__name__)


class StreamPipeline:
    """Orchestrates video streams through the analysis pipeline."""

    def __init__(self, sources: List[str], config: dict, device: str = "cuda"):
        self.sources = sources
        self.config = config
        self.device = device
        self.pipeline_config = config.get("pipeline", {})
        self.max_streams = self.pipeline_config.get("max_streams", 4)
        self.running = False

    async def run(self):
        """Start processing all streams."""
        self.running = True
        tasks = []

        for i, source in enumerate(self.sources[:self.max_streams]):
            task = asyncio.create_task(
                self._process_stream(i, source),
                name=f"stream-{i}",
            )
            tasks.append(task)

        logger.info(f"Started {len(tasks)} stream processors")
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _process_stream(self, stream_id: int, source: str):
        """Process a single video stream."""
        stream_name = source.split("/")[-1] if "/" in source else f"stream-{stream_id}"
        logger.info(f"[{stream_name}] Starting stream: {source}")

        frame_count = 0
        alert_count = 0

        while self.running:
            frame_count += 1
            await asyncio.sleep(0.033)  # ~30 FPS

            if frame_count % 300 == 0:
                logger.info(
                    f"[{stream_name}] Processed {frame_count} frames, "
                    f"{alert_count} alerts"
                )

    async def stop(self):
        """Gracefully stop all streams."""
        self.running = False
        logger.info("Pipeline stopping...")