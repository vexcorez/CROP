"""Integration tests for the CROP dark glassmorphic UI HTTP server."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

from app.server import create_server


@pytest.fixture()
def ui_server():
    """Start the CROP UI server on an ephemeral localhost port for testing."""
    server, state = create_server(host="127.0.0.1", port=0, repo_root=Path(__file__).resolve().parents[1])
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def _post_json(url: str, payload: dict[str, object]) -> dict[str, object]:
    """Send a JSON POST request and decode the JSON response."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def test_index_and_status(ui_server: tuple[str, object]) -> None:
    """Verify static index HTML and engine status endpoint."""
    base_url, _state = ui_server
    with urllib.request.urlopen(f"{base_url}/", timeout=10) as resp:
        assert resp.status == 200
        html = resp.read().decode("utf-8")
        assert '<div id="root">' in html

    with urllib.request.urlopen(f"{base_url}/api/status", timeout=10) as resp:
        assert resp.status == 200
        status = json.loads(resp.read().decode("utf-8"))
        assert status["math_params"] == 19823255

    with urllib.request.urlopen(f"{base_url}/crop-logo.png", timeout=10) as resp:
        assert resp.status == 200
        assert resp.headers.get("Content-Type", "").startswith("image/png")
        assert resp.read().startswith(b"\x89PNG")

    with urllib.request.urlopen(f"{base_url}/crop-logo.svg", timeout=10) as resp:
        assert resp.status == 200
        assert "<svg" in resp.read().decode("utf-8")


def test_ask_prove_disprove_graph_and_conjecture(ui_server: tuple[str, object]) -> None:
    """Verify prove, disprove, graph rendering PNG, and conjecture generation endpoints."""
    base_url, _state = ui_server

    proved = _post_json(
        f"{base_url}/api/ask",
        {
            "question": "For any connected graph, is the average degree at most the largest eigenvalue?",
            "model": "kernel-only",
            "effort": "Medium",
        },
    )
    assert proved["status"] == "proved"
    assert isinstance(proved["thought_steps"], list)
    assert len(proved["thought_steps"]) > 0

    disproved = _post_json(
        f"{base_url}/api/ask",
        {
            "question": "Is the spectral radius at most the square root of the number of edges?",
            "model": "kernel-only",
            "effort": "High",
        },
    )
    assert disproved["status"] == "disproved"
    g6 = str(disproved["graph6"])
    assert g6
    assert float(disproved["margin_50dp"]) > 1e-9
    disproved_types = {w["type"] for w in disproved.get("widgets", [])}
    assert {"network_graph", "spectrum_chart"}.issubset(disproved_types)

    plot_res = _post_json(
        f"{base_url}/api/ask",
        {
            "question": "plot sin(x) from -3 to 3",
            "model": "crop-20m",
            "effort": "Low",
        },
    )
    assert plot_res["status"] == "solved"
    assert plot_res["domain"] == "plotting"
    assert plot_res["widgets"][0]["type"] == "function_plot"

    encoded_g6 = urllib.parse.quote(g6, safe="")
    with urllib.request.urlopen(f"{base_url}/api/graph.png?g6={encoded_g6}", timeout=10) as resp:
        assert resp.status == 200
        assert resp.headers.get("Content-Type", "").startswith("image/png")
        png_bytes = resp.read()
        assert png_bytes.startswith(b"\x89PNG")

    conjectures = _post_json(
        f"{base_url}/api/ask",
        {
            "question": "/conjecture",
            "model": "crop-20m",
            "effort": "Low",
        },
    )
    assert conjectures["status"] == "conjectures"
    assert isinstance(conjectures["conjectures"], list)
    assert len(conjectures["conjectures"]) == 5

    chat_res = _post_json(f"{base_url}/api/ask", {"question": "Hello!", "model": "crop-20m", "effort": "Low"})
    assert chat_res["status"] == "chat"
    assert chat_res["route"] == "CHAT"

    concept_res = _post_json(
        f"{base_url}/api/ask", {"question": "What is Mantel's theorem?", "model": "crop-20m", "effort": "Low"}
    )
    assert concept_res["status"] == "concept"
    assert concept_res["route"] == "CONCEPT"

    calc_res = _post_json(
        f"{base_url}/api/ask", {"question": "derivative of x^3 * sin(x)", "model": "crop-20m", "effort": "Low"}
    )
    assert calc_res["status"] == "solved"
    assert calc_res["route"] == "GENERAL_MATH"

    hybrid_res = _post_json(
        f"{base_url}/api/ask",
        {
            "question": "Hey CROP, is the spectral radius always at most the square root of the edges? Explain it simply!",
            "model": "kernel-only",
            "effort": "Medium",
        },
    )
    assert hybrid_res["route"] == "HYBRID"
    assert hybrid_res["status"] == "disproved"
    assert hybrid_res["graph6"] in {"Bw", "C~"}
    assert float(hybrid_res["margin_50dp"]) > 1e-9


def test_graph_lab_and_streaming_ask(ui_server: tuple[str, object]) -> None:
    """Verify Graph Lab presets/analyzer and SSE /api/ask-stream telemetry."""
    base_url, _state = ui_server

    with urllib.request.urlopen(f"{base_url}/api/graph/presets", timeout=10) as resp:
        assert resp.status == 200
        presets = json.loads(resp.read().decode("utf-8"))["presets"]
        assert len(presets) >= 8

    k4_eval = _post_json(
        f"{base_url}/api/graph/analyze",
        {
            "num_nodes": 4,
            "edges": [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]],
            "claim": "Is the spectral radius at most the square root of the number of edges?",
        },
    )
    assert k4_eval["graph6"] == "C~"
    assert abs(float(k4_eval["invariants"]["LAM_1"]) - 3.0) < 1e-6
    assert k4_eval["predicates"]["cubic"] is True
    assert k4_eval["claim_eval"]["satisfied"] is False
    assert float(k4_eval["claim_eval"]["margin_50dp"]) > 0.55

    req = urllib.request.Request(
        f"{base_url}/api/ask-stream",
        data=json.dumps(
            {
                "question": "Is the spectral radius at most the square root of the number of edges?",
                "model": "kernel-only",
                "effort": "Medium",
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        assert resp.status == 200
        assert resp.headers.get("Content-Type", "").startswith("text/event-stream")
        raw_sse = resp.read().decode("utf-8")
    assert "event: step" in raw_sse
    assert "event: result" in raw_sse
    result_line = [ln for ln in raw_sse.splitlines() if ln.startswith("data:")][-1]
    streamed_res = json.loads(result_line.removeprefix("data:").strip())
    assert streamed_res["status"] == "disproved"


def test_crop_ui_console_script_resolves_app_outside_repo(tmp_path: Path) -> None:
    """Verify crop CLI and app.server resolve cleanly when launched outside the repo root."""
    crop_exe = Path(sys.executable).parent / "crop.exe"
    cmd = [str(crop_exe) if crop_exe.exists() else sys.executable]
    if not crop_exe.exists():
        cmd.extend(["-m", "src.cli"])
    help_proc = subprocess.run(
        [*cmd, "ui", "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--no-browser" in help_proc.stdout

    import_proc = subprocess.run(
        [sys.executable, "-c", "import app.server; print(app.server.start_server)"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "function start_server" in import_proc.stdout


def test_discovery_sessions_api(ui_server: tuple[str, object]) -> None:
    """Verify background /discovery session start, list, detail, report, and stop."""
    import time

    base_url, _state = ui_server
    started = _post_json(
        f"{base_url}/api/discovery/start",
        {"minutes": 0.5, "mode": "clean", "cooldown_ms": 0},
    )
    sid = started["id"]
    assert started["status"] == "running"
    assert started["title"]

    with urllib.request.urlopen(f"{base_url}/api/discovery/sessions", timeout=10) as resp:
        listing = json.loads(resp.read().decode("utf-8"))
    assert any(s["id"] == sid for s in listing["sessions"])

    time.sleep(0.8)

    with urllib.request.urlopen(f"{base_url}/api/discovery/session?id={sid}", timeout=10) as resp:
        detail = json.loads(resp.read().decode("utf-8"))
    assert detail["id"] == sid
    assert isinstance(detail["discoveries"], list)
    assert isinstance(detail["thought_log"], list)
    assert "candidates_per_min" in detail
    assert "score_history" in detail

    with urllib.request.urlopen(f"{base_url}/api/discovery/report?id={sid}", timeout=10) as resp:
        report = json.loads(resp.read().decode("utf-8"))
    assert "top_noteworthy_discoveries" in report

    with urllib.request.urlopen(f"{base_url}/api/discovery/export_md?id={sid}", timeout=10) as resp:
        md_text = resp.read().decode("utf-8")
    assert "# CROP Discovery" in md_text
    assert "## Run Summary" in md_text

    stopped = _post_json(f"{base_url}/api/discovery/stop", {"session_id": sid})
    assert stopped["id"] == sid
    assert stopped["status"] in ("stopped", "stopping", "completed")

    deleted = _post_json(f"{base_url}/api/discovery/delete", {"session_id": sid})
    assert deleted["deleted"] == sid


