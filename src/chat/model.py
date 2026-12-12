"""Custom PyTorch Chat/Tutor Brain (`ChatBrainTransformer`) with zero-hallucination receipt firewall."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from src.chat.identity import match_identity_or_guard
from src.chat.knowledge import MATH_CONCEPTS, ConceptEntry, lookup_concept

_CHAT_SPECIAL: tuple[str, ...] = (
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<UNK>",
    "<TASK_CHAT>",
    "<TASK_CONCEPT>",
    "<TASK_WRAP>",
)

_CHAT_WORDS: tuple[str, ...] = (
    "a", "an", "and", "are", "as", "at", "be", "bounded", "by", "can", "check",
    "claims", "cleanly", "compare", "compute", "concept", "connected", "counterexample",
    "crop", "custom", "decimal", "defined", "degree", "derivative", "deterministically",
    "disproved", "do", "edges", "engine", "english", "equation", "equals", "every",
    "exact", "explain", "false", "finite", "for", "formal", "formula", "from", "graph",
    "graphs", "greater", "hallucination", "have", "hello", "help", "hey", "hi", "holds",
    "how", "i", "in", "inequality", "integral", "intuition", "invent", "is", "it",
    "kernel", "latex", "less", "limit", "math", "mathematics", "matrix", "meaning",
    "more", "most", "neural", "new", "no", "number", "numbers", "of", "on", "or",
    "overview", "plain", "please", "precision", "proof", "prove", "question", "receipt",
    "refute", "relation", "result", "simple", "simply", "size", "solve", "step",
    "steps", "summary", "symbolic", "tell", "thank", "thanks", "that", "the", "theorem",
    "this", "to", "true", "understand", "unbroken", "verified", "verify", "vertices",
    "what", "who", "why", "with", "work", "you", "your", "zero",
    "hello!", "i'm", "im", "studying", "exam", "homework", "high", "school", "college",
    "phd", "algebra", "calculus", "linear", "theory", "spectral", "radius",
)

_CHAT_TOKEN_RE = re.compile(r"[A-Za-z0-9_']+|[^\sA-Za-z0-9_']")


class ChatTokenizer:
    """Compact deterministic word/character tokenizer for the custom ChatBrain."""

    def __init__(self) -> None:
        vocab: list[str] = list(_CHAT_SPECIAL)
        seen = set(vocab)
        for word in _CHAT_WORDS:
            w = word.lower()
            if w not in seen:
                vocab.append(w)
                seen.add(w)
        for entry in MATH_CONCEPTS:
            for tok in _CHAT_TOKEN_RE.findall(f"{entry.title} {entry.summary} {entry.intuition}"):
                tl = tok.lower()
                if tl not in seen:
                    vocab.append(tl)
                    seen.add(tl)
        for code in range(33, 127):
            ch = chr(code)
            if ch not in seen:
                vocab.append(ch)
                seen.add(ch)

        self.id_to_token = vocab
        self.token_to_id = {tok: i for i, tok in enumerate(vocab)}
        self.pad_id = self.token_to_id["<PAD>"]
        self.bos_id = self.token_to_id["<BOS>"]
        self.eos_id = self.token_to_id["<EOS>"]
        self.unk_id = self.token_to_id["<UNK>"]

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def encode(self, text: str, task_token: str | None = "<TASK_CHAT>", max_len: int = 128) -> list[int]:
        ids = [self.bos_id]
        if task_token and task_token in self.token_to_id:
            ids.append(self.token_to_id[task_token])
        for raw in _CHAT_TOKEN_RE.findall(text):
            low = raw.lower()
            if low in self.token_to_id:
                ids.append(self.token_to_id[low])
            else:
                for ch in low:
                    ids.append(self.token_to_id.get(ch, self.unk_id))
            if len(ids) >= max_len - 1:
                break
        ids = ids[: max_len - 1]
        ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        stop_ids = {self.pad_id, self.bos_id, self.eos_id}
        out: list[str] = []
        for idx in ids:
            if idx == self.eos_id:
                break
            if idx in stop_ids or idx >= len(self.id_to_token):
                continue
            tok = self.id_to_token[idx]
            if tok.startswith("<TASK_"):
                continue
            out.append(tok)
        text = " ".join(out)
        text = re.sub(r"\s+([,.!?;:)])", r"\1", text)
        text = re.sub(r"([(])\s+", r"\1", text)
        return text.strip()


@dataclass
class ChatConfig:
    """Configuration for ChatBrainTransformer (~4-5M parameters)."""

    vocab_size: int
    d_model: int = 256
    n_heads: int = 4
    n_enc_layers: int = 4
    n_dec_layers: int = 4
    d_ff: int = 1024
    dropout: float = 0.05
    max_seq_len: int = 128
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2


class ChatBrainTransformer(nn.Module):
    """Custom PyTorch Seq2Seq model dedicated strictly to friendly chat & explanation phrasing."""

    def __init__(self, config: ChatConfig) -> None:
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
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=config.n_enc_layers, enable_nested_tensor=False)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_ff,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=config.n_dec_layers)
        self.final_norm = nn.LayerNorm(config.d_model)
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

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        seq_len = ids.shape[1]
        if seq_len > self.config.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len={self.config.max_seq_len}")
        pos = torch.arange(seq_len, device=ids.device, dtype=torch.long).unsqueeze(0)
        return self.drop(self.tok_emb(ids) + self.pos_emb(pos))

    def forward(self, src_ids: torch.Tensor, tgt_ids: torch.Tensor) -> torch.Tensor:
        src_pad = src_ids.eq(self.config.pad_id)
        tgt_pad = tgt_ids.eq(self.config.pad_id)
        t_tgt = tgt_ids.shape[1]
        causal = torch.triu(torch.ones((t_tgt, t_tgt), device=tgt_ids.device, dtype=torch.bool), diagonal=1)
        memory = self.encoder(self._embed(src_ids), src_key_padding_mask=src_pad)
        dec = self.decoder(
            self._embed(tgt_ids),
            memory,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_pad,
            memory_key_padding_mask=src_pad,
        )
        return F.linear(self.final_norm(dec), self.tok_emb.weight)

    def compute_loss(self, src_ids: torch.Tensor, tgt_ids: torch.Tensor) -> torch.Tensor:
        logits = self.forward(src_ids, tgt_ids[:, :-1]).float()
        targets = tgt_ids[:, 1:].reshape(-1)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets, ignore_index=self.config.pad_id)

    @torch.no_grad()
    def generate(self, src_ids: torch.Tensor, max_new_tokens: int = 48) -> list[int]:
        was_training = self.training
        self.eval()
        try:
            device = self.tok_emb.weight.device
            src_pad = src_ids.eq(self.config.pad_id)
            memory = self.encoder(self._embed(src_ids.to(device)), src_key_padding_mask=src_pad)
            seq = torch.tensor([[self.config.bos_id]], dtype=torch.long, device=device)
            limit = min(self.config.max_seq_len - 1, max_new_tokens)
            for _ in range(limit):
                causal = torch.triu(
                    torch.ones((seq.shape[1], seq.shape[1]), device=device, dtype=torch.bool), diagonal=1
                )
                dec = self.decoder(self._embed(seq), memory, tgt_mask=causal, memory_key_padding_mask=src_pad)
                logits = F.linear(self.final_norm(dec)[:, -1, :], self.tok_emb.weight)
                next_id = int(torch.argmax(logits, dim=-1).item())
                seq = torch.cat([seq, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)
                if next_id == self.config.eos_id:
                    break
            return [int(x) for x in seq[0].tolist()]
        finally:
            if was_training:
                self.train()


def build_chat_training_pairs(seed: int = 42, repeats: int = 12) -> list[dict[str, Any]]:
    """Build deterministic training pairs for greetings, capabilities, concepts, and receipt intros."""
    rng = random.Random(seed)
    tok = ChatTokenizer()
    pairs: list[tuple[str, str, str]] = []

    greetings = [
        ("hello", "Hello! I am CROP AI. Ask me to prove, disprove, solve, or explain mathematics."),
        ("hi", "Hi! Ask any graph theory, algebra, calculus, or number theory question."),
        ("hey crop", "Hey! Ready to verify math step by step with zero hallucinations."),
        ("help", "Try asking a theorem, a calculus derivative or integral, a matrix problem, or /conjecture."),
        ("what can you do", "I solve, prove, and disprove graph theory and college math using deterministic kernels."),
        ("thanks", "You're welcome! Ask another theorem or run /conjecture anytime."),
    ]
    for _ in range(repeats * 4):
        q, a = rng.choice(greetings)
        pairs.append(("<TASK_CHAT>", q, a))

    for entry in MATH_CONCEPTS:
        for _ in range(max(2, repeats // 2)):
            alias = rng.choice(entry.aliases)
            q = rng.choice([f"what is {alias}", f"explain {alias}", f"define {alias}"])
            pairs.append(("<TASK_CONCEPT>", q, f"{entry.title}: {entry.summary}"))

    wrap_samples = [
        ("proved", "Verified true by exact symbolic deduction."),
        ("disproved", "Refuted by an exact verified counterexample."),
        ("solved", "Computed and checked deterministically."),
        ("unbroken", "Tested thoroughly with no counterexample found."),
    ]
    for _ in range(repeats * 3):
        st, ans = rng.choice(wrap_samples)
        pairs.append(("<TASK_WRAP>", f"status {st} explain simply", ans))

    rng.shuffle(pairs)
    dataset: list[dict[str, Any]] = []
    for task_tok, src_txt, tgt_txt in pairs:
        dataset.append(
            {
                "src_ids": tok.encode(src_txt, task_token=task_tok, max_len=96),
                "tgt_ids": tok.encode(tgt_txt, task_token=None, max_len=96),
            }
        )
    return dataset


class ChatBrain:
    """Grounded conversational & concept wrapper obeying the Immutable Math Receipt firewall."""

    def __init__(
        self,
        model: ChatBrainTransformer | None = None,
        tokenizer: ChatTokenizer | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer or ChatTokenizer()
        self.device = torch.device(device)

    def _neural_phrase(self, text: str, task_token: str) -> str | None:
        if self.model is None:
            return None
        ids = torch.tensor([self.tokenizer.encode(text, task_token=task_token, max_len=96)], dtype=torch.long)
        out_ids = self.model.generate(ids.to(self.device), max_new_tokens=40)
        decoded = self.tokenizer.decode(out_ids)
        return decoded if len(decoded) >= 8 else None

    def respond_chat(self, query: str, history: list[dict[str, str]] | None = None) -> dict[str, Any]:
        """Handle greetings, small talk, and CROP identity rules without fabricating math."""
        guarded = match_identity_or_guard(query)
        if guarded is not None:
            return {
                "status": "chat",
                "domain": "conversation",
                "translator_source": "identity_guard",
                "latex": "",
                "spec_summary": "CROP Identity & Policy",
                "explanation": guarded["reply"],
                "thought_steps": [
                    "Matched CROP identity and confidentiality policy",
                    "Returned verified response directly",
                ],
            }

        low = query.lower().strip()
        mode = "neural_chat" if self.model is not None else "grounded_chat"
        neural_draft = self._neural_phrase(low, "<TASK_CHAT>")

        if any(w in low for w in ("how are you", "how r u", "hows it going", "how's it going", "how are u")):
            msg = (
                "Doing great, thanks for asking! How's your math or research going today? "
                "Drop an equation, function to plot, or graph-theory statement anytime."
            )
        elif any(w in low for w in ("what's up", "whats up", "sup")):
            msg = "All good here! Got a function to plot, an integral to solve, or a conjecture to test?"
        elif any(w in low for w in ("bye", "goodbye", "see ya", "goodnight")):
            msg = "See you later! Reach back out anytime you want to explore or test math."
        elif any(w in low for w in ("thank", "thx", "awesome", "cool", "nice")):
            msg = (
                "Glad to help! Feel free to test another theorem, plot a curve, or click `/conjecture` to explore new bounds."
            )
        elif any(w in low for w in ("help", "what can you do", "commands", "how to use", "examples")):
            msg = (
                "I'm CROP — a friendly math and reasoning research model. Here are a few things you can try:\n\n"
                "• Plot any function interactively (e.g. `plot sin(x) * exp(-x/5) from 0 to 12`)\n"
                "• Solve equations, derivatives, integrals, limits, and matrices (e.g. `integral of sin(x) from 0 to pi`)\n"
                "• Prove or disprove graph-theory statements with 50-digit precision\n"
                "• Prove or disprove real inequalities (e.g. `For all real x > 0, is x + 1/x >= 2?`)\n"
                "• Explain mathematical theorems (`What is Mantel's theorem?`)"
            )
        else:
            greet = (
                neural_draft
                if (neural_draft and "crop" in neural_draft.lower() and not history)
                else "Hey there! I'm CROP — ask me any math question, plot a function, or test a theorem."
            )
            msg = (
                f"{greet}\n\n"
                "Try asking:\n"
                "• `plot sin(x), cos(x) from -pi to pi`\n"
                "• `integral of sin(x) from 0 to pi`\n"
                "• `Is the spectral radius at most the square root of the number of edges?`"
            )

        return {
            "status": "chat",
            "domain": "conversation",
            "translator_source": mode,
            "latex": "",
            "spec_summary": "Conversation",
            "explanation": msg,
            "thought_steps": [
                "Identified conversational message",
                "Answered directly without fabricating math results",
            ],
        }

    def explain_concept(self, query: str, entry: ConceptEntry | None = None) -> dict[str, Any]:
        """Return a grounded explanation of a mathematical concept from the verified encyclopedia."""
        resolved = entry or lookup_concept(query)
        mode = "neural_concept" if self.model is not None else "grounded_concept"
        if resolved is None:
            return {
                "status": "out_of_scope",
                "domain": "knowledge",
                "translator_source": mode,
                "latex": "",
                "spec_summary": "Topic not covered yet",
                "explanation": (
                    "I don't have a verified explanation for that exact topic yet, and I never make up definitions. "
                    "Try asking about spectral radius, Mantel's theorem, graph energy, derivatives, integrals, eigenvalues, Cauchy-Schwarz, or AM-GM."
                ),
                "thought_steps": [
                    "Searched concept encyclopedia",
                    "No verified match found",
                ],
            }

        lead = self._neural_phrase(f"explain {resolved.title}", "<TASK_CONCEPT>")
        body = (
            f"**{resolved.title}** ({resolved.level})\n\n"
            f"{resolved.summary}\n\n"
            f"Intuition: {resolved.intuition}\n\n"
            f"Try verifying it live: `{resolved.try_prompt}`"
        )
        if lead and resolved.key in lead.lower():
            body = f"{lead}\n\n{body}"

        return {
            "status": "concept",
            "domain": resolved.level,
            "translator_source": mode,
            "latex": resolved.latex,
            "spec_summary": f"{resolved.title} ({resolved.level})",
            "try_prompt": resolved.try_prompt,
            "explanation": body,
            "thought_steps": [
                "Controller classified intent as concept explanation",
                f"Retrieved verified definition for '{resolved.title}' ({resolved.level})",
                "Attached clickable live verification prompt",
            ],
        }

    def wrap_verified_receipt(self, receipt: dict[str, Any], tone_hint: str = "default") -> dict[str, Any]:
        """Add friendly conversational framing around an Immutable Kernel Receipt without altering math."""
        wrapped = dict(receipt)
        st = wrapped.get("status", "result")

        if tone_hint == "simple":
            intro = {
                "proved": "Yes — this statement is **100% true**, verified step by step.",
                "disproved": "No — this claim is **false**. Here is an exact verified counterexample:",
                "solved": "Here is the step-by-step verified solution:",
                "unbroken": "Tested across graphs and bounds with no counterexample found.",
            }.get(st, "Here is the verified result:")
        else:
            intro = {
                "proved": "Verified **true** step by step.",
                "disproved": "Verified **false** with an exact checked counterexample.",
                "solved": "Here is the exact verified solution:",
                "unbroken": "Tested thoroughly with no counterexample found.",
            }.get(st, "Here is the verified result:")

        orig_expl = str(wrapped.get("explanation", "")).strip()
        wrapped["explanation"] = f"{intro}\n\n{orig_expl}" if orig_expl else intro
        steps = list(wrapped.get("thought_steps", []))
        steps.append(f"ChatBrain wrapped immutable verified receipt (tone={tone_hint})")
        wrapped["thought_steps"] = steps
        return wrapped
