"""20M-parameter Multi-Task CROP Transformer package."""

from src.model.transformer import (
    CROPModelConfig,
    CROPOutput,
    CROPTransformer,
    compute_multitask_loss,
)

__all__ = [
    "CROPModelConfig",
    "CROPOutput",
    "CROPTransformer",
    "compute_multitask_loss",
]
