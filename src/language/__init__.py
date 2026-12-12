"""Open-weights LoRA Language & Hybrid Brain (`Qwen/Qwen2.5-0.5B-Instruct`) behind CROP's verifier firewall."""

from src.language.dataset import CROP_SYSTEM_PROMPT, build_lora_sft_dataset
from src.language.engine import LocalLanguageBrain
from src.language.train_lora import DEFAULT_BASE_MODEL, train_lora_language_brain

__all__ = [
    "CROP_SYSTEM_PROMPT",
    "DEFAULT_BASE_MODEL",
    "LocalLanguageBrain",
    "build_lora_sft_dataset",
    "train_lora_language_brain",
]
