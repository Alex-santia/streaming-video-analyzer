"""Audio transcriber using Whisper large-v3."""

import logging

logger = logging.getLogger(__name__)


class AudioTranscriber:
    """Real-time audio transcription with Whisper large-v3."""

    def __init__(self, config: dict, device: str = "cuda"):
        self.config = config
        self.device = device
        self.language = config.get("language", "auto")
        self.beam_size = config.get("beam_size", 3)
        self.model = None

    def load(self):
        try:
            from faster_whisper import WhisperModel
            self.model = WhisperModel(
                "large-v3",
                device=self.device,
                compute_type="float16",
            )
            logger.info(f"Whisper large-v3 loaded on {self.device}")
        except ImportError:
            logger.warning("faster-whisper not installed, using mock")

    def transcribe(self, audio_chunk: bytes) -> str:
        if self.model is None:
            return ""
        segments, _ = self.model.transcribe(audio_chunk, language=self.language, beam_size=self.beam_size)
        return " ".join(seg.text for seg in segments)