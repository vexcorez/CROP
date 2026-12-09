"""Lightweight local Streamlit viewer and plain-English ask interface for CROP."""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
from typing import Any


def load_metrics_jsonl(metrics_path: str | Path) -> list[dict[str, Any]]:
    """Load training or self-play metrics rows from a JSONL file."""
    path = Path(metrics_path)
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_discovery_logs(discoveries_dir: str | Path = "data/discoveries") -> dict[str, list[dict[str, Any]]]:
    """Load disproved, proved, created_and_proved, extremal, and open_created JSONL logs."""
    base = Path(discoveries_dir)
    names = ("disproved", "proved", "created_and_proved", "extremal", "open_created")
    return {name: load_metrics_jsonl(base / f"{name}.jsonl") for name in names}


def render_streamlit_app(
    metrics_path: str | Path = "checkpoints/selfplay/metrics.jsonl",
    discoveries_dir: str | Path = "data/discoveries",
) -> None:
    """Render Streamlit dashboard with plain-English Ask CROP + discovery viewer."""
    if importlib.util.find_spec("streamlit") is None:
        raise RuntimeError("streamlit is not installed; install streamlit to run the UI.")
    st = importlib.import_module("streamlit")

    from src.dsl.ast_nodes import DSLParseError
    from src.narrator.translator import NarratorBrain

    st.set_page_config(page_title="CROP Discovery Dashboard", layout="wide")
    st.title("CROP Mathematical Discovery Engine")
    st.caption("Two-Brain Architecture: English Narrator Middleman + Zero-Hallucination Math Kernel")

    st.subheader("Ask CROP in Plain English")
    examples = [
        "For any connected graph, is the average degree at most the largest eigenvalue?",
        "Is the spectral radius at most the square root of the number of edges?",
        "For any connected graph, is the chromatic number at most maximum degree + 1?",
        "Is graph energy at most 2n - 2 for all connected graphs?",
    ]
    selected = st.selectbox("Pick an example question (or type your own below):", ["(Custom)"] + examples)
    default_q = examples[0] if selected == "(Custom)" else selected
    question = st.text_input("Question:", value=default_q)

    if st.button("Solve / Prove / Disprove", type="primary"):
        brain = NarratorBrain()
        try:
            with st.spinner("Translating and verifying with the Math Kernel..."):
                result = brain.solve_english_question(question)
            st.success(f"Status: {result['status'].upper()} (Translator: {result['translator_source']})")
            st.markdown(f"**Formal Translation:** `{result['spec_summary']}`")
            st.latex(result["latex"])
            st.text(result["explanation"])
        except (DSLParseError, ValueError, RuntimeError) as exc:
            st.error(f"Could not parse question: {exc}")

    st.divider()
    metrics = load_metrics_jsonl(metrics_path)
    logs = load_discovery_logs(discoveries_dir)

    cols = st.columns(4)
    cols[0].metric("Disproved", len(logs["disproved"]))
    cols[1].metric("Proved", len(logs["proved"]))
    cols[2].metric("Created & Proved", len(logs["created_and_proved"]))
    cols[3].metric("Extremal", len(logs["extremal"]))

    if metrics:
        st.subheader("Training / Self-Play Metrics")
        st.dataframe(metrics)

    for key in ("disproved", "proved", "created_and_proved", "extremal"):
        if logs[key]:
            st.subheader(key.replace("_", " ").title())
            st.dataframe(logs[key])


if __name__ == "__main__" and importlib.util.find_spec("streamlit") is not None:
    render_streamlit_app()
