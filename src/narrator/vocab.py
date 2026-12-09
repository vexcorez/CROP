"""Self-contained bilingual tokenizer (Mathematical English + CROP DSL tokens)."""

from __future__ import annotations

import re
from collections.abc import Sequence

from src.dsl.tokenizer import load_vocab

_SPECIAL_TOKENS: tuple[str, ...] = (
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<UNK>",
    "<TASK_EN2DSL>",
    "<TASK_DSL2EN>",
)

_ENGLISH_WORDS: tuple[str, ...] = (
    # Pronouns, connectives, question words
    "a", "an", "all", "always", "and", "any", "are", "as", "at", "be", "between",
    "bound", "bounded", "above", "below", "by", "can", "check", "class", "compare",
    "conjecture", "connected", "consider", "could", "disprove", "does", "each",
    "either", "equal", "equals", "every", "explain", "false", "find", "for", "from",
    "graph", "graphs", "greater", "has", "have", "holds", "hold", "hypothesis", "if",
    "in", "inequality", "is", "it", "least", "less", "let", "maximum", "minimum",
    "more", "most", "must", "never", "no", "not", "number", "of", "on", "or",
    "over", "please", "prove", "question", "refute", "relation", "show", "simple",
    "size", "solve", "statement", "strictly", "such", "than", "that", "the", "their",
    "theorem", "there", "these", "this", "to", "true", "verify", "what", "when",
    "where", "whether", "which", "with", "within", "without",
    # Graph classes
    "tree", "trees", "bipartite", "regular", "cubic", "3-regular", "triangle",
    "triangle-free", "claw", "claw-free", "planar", "undirected", "finite",
    # Invariants & math phrases
    "order", "vertices", "vertex", "edges", "edge", "degree", "degrees", "average",
    "mean", "eigenvalue", "eigenvalues", "adjacency", "spectral", "radius", "second",
    "largest", "smallest", "laplacian", "algebraic", "connectivity", "energy", "gap",
    "diameter", "eccentricity", "wiener", "index", "randic", "harmonic", "zagreb",
    "first", "matching", "cardinality", "triangles", "independence", "independent",
    "set", "clique", "chromatic", "domination", "dominating", "zero", "forcing",
    # Arithmetic & constants
    "plus", "added", "sum", "minus", "subtract", "difference", "times", "multiplied",
    "product", "divided", "over", "ratio", "quotient", "square", "squared", "root",
    "sqrt", "log", "logarithm", "ln", "abs", "absolute", "value", "neg", "negative",
    "min", "max", "half", "one", "third", "quarter", "two", "thirds", "three",
    "halves", "four", "five", "six",
    # Numbers & operators / punctuation
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "<=", ">=", "<", ">", "=", "+", "-", "*", "/", "^", "(", ")", "[", "]",
    ",", ".", "?", ":", ";", "|", "_",
)

_TOKEN_RE = re.compile(r"<=|>=|\*\*|[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


class NarratorTokenizer:
    """Deterministic vocabulary bridging natural mathematical English and CROP DSL tokens."""

    def __init__(self) -> None:
        vocab_list: list[str] = list(_SPECIAL_TOKENS)
        seen = set(vocab_list)

        dsl_data = load_vocab()
        self.dsl_tokens: tuple[str, ...] = tuple(dsl_data["tokens"].keys())
        for tok in self.dsl_tokens:
            if tok not in seen:
                vocab_list.append(tok)
                seen.add(tok)

        for word in _ENGLISH_WORDS:
            if word not in seen:
                vocab_list.append(word)
                seen.add(word)

        # Add printable ASCII characters as fallback atoms
        for code in range(33, 127):
            ch = chr(code)
            if ch not in seen:
                vocab_list.append(ch)
                seen.add(ch)

        self.id_to_token: list[str] = vocab_list
        self.token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(vocab_list)}
        self.pad_id = self.token_to_id["<PAD>"]
        self.bos_id = self.token_to_id["<BOS>"]
        self.eos_id = self.token_to_id["<EOS>"]
        self.unk_id = self.token_to_id["<UNK>"]
        self.task_en2dsl_id = self.token_to_id["<TASK_EN2DSL>"]
        self.task_dsl2en_id = self.token_to_id["<TASK_DSL2EN>"]
        self.dsl_token_set = set(self.dsl_tokens)

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def encode_english(
        self,
        text: str,
        task_token: str | None = "<TASK_EN2DSL>",
        max_len: int = 128,
    ) -> list[int]:
        """Encode English text into token IDs bounded by max_len."""
        ids = [self.bos_id]
        if task_token is not None and task_token in self.token_to_id:
            ids.append(self.token_to_id[task_token])

        for raw in _TOKEN_RE.findall(text):
            if raw in self.token_to_id:
                ids.append(self.token_to_id[raw])
            elif raw.lower() in self.token_to_id:
                ids.append(self.token_to_id[raw.lower()])
            else:
                for ch in raw.lower():
                    ids.append(self.token_to_id.get(ch, self.unk_id))
            if len(ids) >= max_len - 1:
                break

        ids = ids[: max_len - 1]
        ids.append(self.eos_id)
        return ids

    def encode_dsl_tokens(
        self,
        dsl_tokens: Sequence[str],
        task_token: str | None = None,
        max_len: int = 128,
    ) -> list[int]:
        """Encode a sequence of CROP DSL token names into Narrator token IDs."""
        ids = [self.bos_id]
        if task_token is not None and task_token in self.token_to_id:
            ids.append(self.token_to_id[task_token])
        for tok in dsl_tokens:
            ids.append(self.token_to_id.get(tok, self.unk_id))
            if len(ids) >= max_len - 1:
                break
        ids = ids[: max_len - 1]
        ids.append(self.eos_id)
        return ids

    def decode_text(self, ids: Sequence[int]) -> str:
        """Decode Narrator token IDs back into readable text."""
        parts: list[str] = []
        skip = {self.pad_id, self.bos_id, self.task_en2dsl_id, self.task_dsl2en_id}
        for tid in ids:
            if tid == self.eos_id:
                break
            if tid in skip or tid < 0 or tid >= len(self.id_to_token):
                continue
            parts.append(self.id_to_token[tid])
        text = " ".join(parts)
        for punct in (",", ".", "?", ":", ";", ")"):
            text = text.replace(f" {punct}", punct)
        text = text.replace("( ", "(")
        return text

    def decode_dsl_tokens(self, ids: Sequence[int]) -> list[str]:
        """Extract CROP DSL token names from generated Narrator token IDs."""
        out: list[str] = []
        for tid in ids:
            if tid == self.eos_id:
                break
            if tid in {self.pad_id, self.bos_id, self.task_en2dsl_id, self.task_dsl2en_id}:
                continue
            if 0 <= tid < len(self.id_to_token):
                tok = self.id_to_token[tid]
                if tok in self.dsl_token_set:
                    out.append(tok)
        return out
