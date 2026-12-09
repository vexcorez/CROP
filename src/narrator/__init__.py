"""Narrator Brain (English <-> DSL middleman) for the CROP Mathematical Discovery Engine."""

from src.narrator.model import NarratorConfig, NarratorTransformer
from src.narrator.translator import NarratorBrain, deterministic_english_to_spec
from src.narrator.vocab import NarratorTokenizer

__all__ = [
    "NarratorBrain",
    "NarratorConfig",
    "NarratorTokenizer",
    "NarratorTransformer",
    "deterministic_english_to_spec",
]
