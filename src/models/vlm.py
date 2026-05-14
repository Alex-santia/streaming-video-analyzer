"""Vision-Language model for scene understanding using Qwen2.5-VL."""

import logging

logger = logging.getLogger(__name__)


class VisionLanguageModel:
    """Wrapper for Qwen2.5-VL visual reasoning model."""

    def __init__(self, config: dict, device: str = "cuda"):
        self.config = config
        self.device = device
        self.model_name = config.get("name", "Qwen2.5-VL-72B")
        self.dtype = config.get("dtype", "fp8")
        self.max_tokens = config.get("max_tokens", 256)
        self.temperature = config.get("temperature", 0.1)
        self.model = None
        self.processor = None

    def load(self):
        """Load VLM model. Requires ROCm 6.2+ for FP8 support."""
        try:
            from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
            import torch

            dtype_map = {
                "fp8": torch.float8_e4m3fn,
                "fp16": torch.float16,
                "bf16": torch.bfloat16,
                "int8": torch.int8,
            }

            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=dtype_map.get(self.dtype, torch.float16),
                device_map="auto",
                trust_remote_code=True,
            )
            self.processor = AutoProcessor.from_pretrained(self.model_name)
            logger.info(f"VLM {self.model_name} loaded on {self.device} ({self.dtype})")
        except ImportError:
            logger.warning("transformers not installed, using mock")

    def analyze(self, image, prompt: str = "Describe this scene") -> str:
        """Analyze a video frame with the given prompt."""
        if self.model is None or self.processor is None:
            return "[mock] Person walking near entrance"
        inputs = self.processor(prompt, image, return_tensors="pt").to(self.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return self.processor.decode(outputs[0], skip_special_tokens=True)