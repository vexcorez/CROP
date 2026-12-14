"""Inference wrapper for CROP's local open-weights LoRA Language Brain with zero-hallucination guard."""

from __future__ import annotations

import json
import threading
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from src.chat.identity import (
    build_conversational_system_prompt,
    match_identity_or_guard,
    sanitize_chat_output,
)
from src.chat.knowledge import ConceptEntry, lookup_concept
from src.chat.model import ChatBrain, ChatBrainTransformer, ChatTokenizer
from src.language.dataset import CROP_SYSTEM_PROMPT
from src.language.train_lora import DEFAULT_BASE_MODEL


def check_narration_consistent(narration: str, receipt: dict[str, Any]) -> bool:
    """Reject LLM narrations that contradict the deterministic kernel status or fabricate opposite claims."""
    low = narration.lower()
    st = str(receipt.get("status", ""))
    if st == "proved":
        if any(bad in low for bad in ("disproved", "counterexample found", "is false", "proven false")):
            return False
    elif st == "disproved":
        if any(bad in low for bad in ("proved true", "always holds", "is always true", "qed")):
            return False
    elif st == "unbroken" and any(bad in low for bad in ("proved true", "qed", "disproved")):
        return False
    return len(narration.strip()) >= 12


class LocalLanguageBrain(ChatBrain):
    """Fluent open-weights LoRA language brain strictly firewall-locked behind deterministic kernels."""

    def __init__(
        self,
        adapter_dir: str | Path | None = None,
        base_model: str = DEFAULT_BASE_MODEL,
        chat_model: ChatBrainTransformer | None = None,
        tokenizer: ChatTokenizer | None = None,
        device: str | torch.device = "cpu",
        max_new_tokens: int = 160,
    ) -> None:
        super().__init__(model=chat_model, tokenizer=tokenizer, device=device)
        self.adapter_dir = Path(adapter_dir) if adapter_dir else None
        self.base_model = base_model
        self.max_new_tokens = max_new_tokens
        self._load_lock = threading.Lock()
        self._hf_model: Any | None = None
        self._hf_tokenizer: Any | None = None
        self._load_failed = False

    @property
    def is_adapter_present(self) -> bool:
        return bool(self.adapter_dir and (self.adapter_dir / "adapter_config.json").is_file())

    @property
    def is_loaded(self) -> bool:
        return self._hf_model is not None and self._hf_tokenizer is not None

    def load(self) -> bool:
        """Load base open-weights model + PEFT LoRA adapter on demand."""
        if self.is_loaded:
            return True
        if self._load_failed or not self.is_adapter_present:
            return False

        with self._load_lock:
            if self.is_loaded:
                return True
            try:
                from peft import PeftModel
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError:
                self._load_failed = True
                return False

            manifest_path = self.adapter_dir / "lora_manifest.json" if self.adapter_dir else None
            resolved_base = self.base_model
            if manifest_path and manifest_path.is_file():
                try:
                    resolved_base = str(json.loads(manifest_path.read_text(encoding="utf-8")).get("base_model", resolved_base))
                except (json.JSONDecodeError, OSError):
                    pass

            try:
                use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
                dtype = torch.bfloat16 if use_bf16 else torch.float32
                tok = AutoTokenizer.from_pretrained(str(self.adapter_dir), trust_remote_code=False)
                base = AutoModelForCausalLM.from_pretrained(resolved_base, torch_dtype=dtype, trust_remote_code=False)
                peft_model = PeftModel.from_pretrained(base, str(self.adapter_dir)).to(self.device)
                peft_model.eval()
                self._hf_tokenizer = tok
                self._hf_model = peft_model
                return True
            except (OSError, ValueError, RuntimeError):
                self._load_failed = True
                return False

    @torch.no_grad()
    def _generate_hf(
        self,
        user_prompt: str,
        max_tokens: int | None = None,
        *,
        history: list[dict[str, str]] | None = None,
        use_adapter: bool = True,
        conversational: bool = False,
    ) -> str | None:
        if not self.load():
            return None
        tok = self._hf_tokenizer
        mdl = self._hf_model
        assert tok is not None and mdl is not None
        sys_prompt = build_conversational_system_prompt() if conversational else CROP_SYSTEM_PROMPT
        msgs: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        if history:
            for turn in history[-6:]:
                if not isinstance(turn, dict):
                    continue
                role = "assistant" if str(turn.get("role", "")).lower() == "assistant" else "user"
                content = str(turn.get("content", "")).strip()[:400]
                if content:
                    msgs.append({"role": role, "content": content})
        msgs.append({"role": "user", "content": user_prompt})
        prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt_text, return_tensors="pt").to(self.device)
        ctx = mdl.disable_adapter() if (not use_adapter and hasattr(mdl, "disable_adapter")) else nullcontext()
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens or (110 if conversational else self.max_new_tokens),
            "pad_token_id": tok.eos_token_id,
        }
        if conversational:
            gen_kwargs.update({"do_sample": True, "temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.12})
        else:
            gen_kwargs["do_sample"] = False
        with ctx:
            out_ids = mdl.generate(**inputs, **gen_kwargs)
        gen = out_ids[0, inputs["input_ids"].shape[1] :]
        text = tok.decode(gen, skip_special_tokens=True).strip()
        return text or None

    @torch.no_grad()
    def normalize_math_question(self, messy_query: str) -> str | None:
        """Rewrite casual/messy English math phrasing into canonical English without loading uninitialized weights."""
        if not self.is_loaded:
            return None
        tok = self._hf_tokenizer
        mdl = self._hf_model
        assert tok is not None and mdl is not None
        sys_msg = (
            "Rewrite the user's casual math question into a single clear canonical English math statement "
            "or command (such as 'For any connected graph, is ... at most ...?', 'plot ...', or 'integral of ...'). "
            "Preserve EVERY number, multiplier, inequality direction, and graph class (connected, tree, bipartite, "
            "cubic, planar, triangle-free) exactly. Output ONLY the rewritten line with no extra commentary."
        )
        msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": messy_query.strip()},
        ]
        prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt_text, return_tensors="pt").to(self.device)
        ctx = mdl.disable_adapter() if hasattr(mdl, "disable_adapter") else nullcontext()
        with ctx:
            out_ids = mdl.generate(
                **inputs,
                max_new_tokens=72,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        gen = out_ids[0, inputs["input_ids"].shape[1] :]
        rewritten = tok.decode(gen, skip_special_tokens=True).strip().splitlines()[0].strip(" \"'`")
        return rewritten or None

    def respond_chat(self, query: str, history: list[dict[str, str]] | None = None) -> dict[str, Any]:
        """Use CROP identity guard first, then Qwen2.5-0.5B sanitized chat, then ChatBrain fallback."""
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

        reply = self._generate_hf(
            query,
            max_tokens=110,
            history=history,
            use_adapter=False,
            conversational=True,
        )
        safe_reply = sanitize_chat_output(reply) if reply else None
        if safe_reply:
            return {
                "status": "chat",
                "domain": "conversation",
                "translator_source": "lora_language",
                "latex": "",
                "spec_summary": "Conversational Assistant",
                "explanation": safe_reply,
                "thought_steps": [
                    "Identified conversational message",
                    "Verified reply against CROP identity & confidentiality policy",
                ],
            }
        return super().respond_chat(query, history=history)

    def explain_concept(self, query: str, entry: ConceptEntry | None = None) -> dict[str, Any]:
        """Use LoRA Language Brain grounded in verified encyclopedia facts while keeping LaTeX immutable."""
        resolved = entry or lookup_concept(query)
        base_res = super().explain_concept(query, entry=resolved)
        if resolved is None:
            return base_res

        prompt = (
            f"Explain the verified math concept clearly to a student.\n"
            f"Title: {resolved.title} ({resolved.level})\n"
            f"Verified Summary: {resolved.summary}\n"
            f"Intuition: {resolved.intuition}\n"
            f"Student question: {query}"
        )
        reply = self._generate_hf(prompt)
        if reply:
            res = dict(base_res)
            res["translator_source"] = "lora_language"
            res["explanation"] = f"{reply}\n\nTry verifying it live: `{resolved.try_prompt}`"
            res["thought_steps"] = [
                "Controller classified intent as concept explanation",
                f"Retrieved verified definition for '{resolved.title}'",
                "Rendered fluent tutoring explanation via LoRA Language Brain",
            ]
            return res
        return base_res

    def wrap_verified_receipt(self, receipt: dict[str, Any], tone_hint: str = "default") -> dict[str, Any]:
        """Narrate an immutable verified kernel receipt via LoRA while enforcing Contradiction Guard."""
        compact_receipt = {
            k: receipt[k]
            for k in ("status", "domain", "latex", "graph6", "margin_50dp", "witness", "spec_summary")
            if k in receipt
        }
        prompt = f"[VERIFIED_RECEIPT] {json.dumps(compact_receipt)} (tone={tone_hint})"
        narration = self._generate_hf(prompt, max_tokens=128)
        if narration and check_narration_consistent(narration, receipt):
            wrapped = dict(receipt)
            orig = str(wrapped.get("explanation", "")).strip()
            wrapped["explanation"] = f"{narration}\n\n{orig}" if orig else narration
            steps = list(wrapped.get("thought_steps", []))
            steps.append("LoRA Language Brain narrated verified receipt (passed Contradiction Guard)")
            wrapped["thought_steps"] = steps
            return wrapped
        return super().wrap_verified_receipt(receipt, tone_hint=tone_hint)
