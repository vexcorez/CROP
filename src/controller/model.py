"""Custom PyTorch Controller Transformer (`ControllerNet`) for intent & domain routing."""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

ROUTE_LABELS: tuple[str, ...] = (
    "CHAT",
    "CONCEPT",
    "GRAPH_MATH",
    "GENERAL_MATH",
    "HYBRID",
)

_CTRL_WORDS: tuple[str, ...] = (
    "<PAD>", "<CLS>", "<UNK>",
    "hi", "hello", "hey", "crop", "thanks", "thank", "help", "who", "are", "you",
    "what", "can", "do", "explain", "define", "meaning", "intuition", "theorem",
    "prove", "disprove", "refute", "solve", "factor", "expand", "simplify",
    "derivative", "differentiate", "integral", "integrate", "limit", "series",
    "taylor", "eigenvalue", "eigenvalues", "determinant", "rank", "inverse", "matrix",
    "prime", "factorize", "totient", "gcd", "lcm", "mod", "for", "all", "any",
    "every", "connected", "tree", "bipartite", "triangle-free", "cubic", "planar",
    "graph", "graphs", "real", "integers", "positive", "spectral", "radius",
    "average", "maximum", "minimum", "degree", "energy", "wiener", "randic",
    "harmonic", "zagreb", "zero", "forcing", "chromatic", "independence", "clique",
    "matching", "domination", "diameter", "vertices", "edges", "laplacian",
    "at", "most", "least", "less", "greater", "equal", "equals", "simply", "simple",
    "studying", "exam", "homework", "please", "tell", "me", "if", "is", "it", "true",
    "<=", ">=", "<", ">", "=", "+", "-", "*", "/", "^", "(", ")", "[", "]", "?", ",",
)

_CTRL_TOKEN_RE = re.compile(r"<=|>=|[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


class ControllerTokenizer:
    """Deterministic tokenizer mapping user prompts to compact sequence IDs."""

    def __init__(self) -> None:
        vocab: list[str] = list(_CTRL_WORDS)
        seen = set(vocab)
        for code in range(33, 127):
            ch = chr(code)
            if ch not in seen:
                vocab.append(ch)
                seen.add(ch)
        self.id_to_token = vocab
        self.token_to_id = {tok: i for i, tok in enumerate(vocab)}
        self.pad_id = self.token_to_id["<PAD>"]
        self.cls_id = self.token_to_id["<CLS>"]
        self.unk_id = self.token_to_id["<UNK>"]

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def encode(self, text: str, max_len: int = 96) -> list[int]:
        ids = [self.cls_id]
        for raw in _CTRL_TOKEN_RE.findall(text):
            low = raw.lower()
            if low in self.token_to_id:
                ids.append(self.token_to_id[low])
            else:
                for ch in low:
                    ids.append(self.token_to_id.get(ch, self.unk_id))
            if len(ids) >= max_len:
                break
        return ids[:max_len]


@dataclass
class ControllerConfig:
    """Configuration for ControllerNet (~1.1M parameters)."""

    vocab_size: int
    num_routes: int = len(ROUTE_LABELS)
    d_model: int = 192
    n_heads: int = 4
    n_layers: int = 3
    d_ff: int = 512
    dropout: float = 0.05
    max_seq_len: int = 96
    pad_id: int = 0


class ControllerNet(nn.Module):
    """Custom Transformer Encoder classifier routing prompts across CROP's specialist brains."""

    def __init__(self, config: ControllerConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_id)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_ff,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=config.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.num_routes)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        if seq_len > self.config.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len={self.config.max_seq_len}")
        pos = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0)
        pad_mask = input_ids.eq(self.config.pad_id)
        x = self.drop(self.tok_emb(input_ids) + self.pos_emb(pos))
        h = self.norm(self.encoder(x, src_key_padding_mask=pad_mask))
        # Masked mean pooling over non-padding tokens
        keep = (~pad_mask).unsqueeze(-1).to(h.dtype)
        pooled = (h * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)

    def compute_loss(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits = self.forward(input_ids).float()
        return F.cross_entropy(logits, labels)

    @torch.no_grad()
    def predict(self, text: str, tokenizer: ControllerTokenizer | None = None) -> tuple[str, float]:
        was_training = self.training
        self.eval()
        try:
            tok = tokenizer or ControllerTokenizer()
            device = self.tok_emb.weight.device
            ids = torch.tensor([tok.encode(text, max_len=self.config.max_seq_len)], dtype=torch.long, device=device)
            probs = F.softmax(self.forward(ids).float(), dim=-1)[0]
            idx = int(torch.argmax(probs).item())
            return ROUTE_LABELS[idx], float(probs[idx].item())
        finally:
            if was_training:
                self.train()
