"""Lightweight local Streamlit viewer for CROP metrics.jsonl and data/discoveries/."""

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
    """Render Streamlit dashboard when streamlit is installed."""
    if importlib.util.find_spec("streamlit") is None:
        raise RuntimeError("streamlit is not installed; install streamlit to run the UI.")
    st = importlib.import_module("streamlit")

    st.set_page_config(page_title="CROP Discovery Dashboard", layout="wide")
    st.title("CROP Mathematical Discovery Engine")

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
