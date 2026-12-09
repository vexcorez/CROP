"""Unit tests for Post-Part-2 Readiness Addons (telemetry, importer, hog_check, CLI, dashboard)."""

from __future__ import annotations

import http.server
import json
import threading
from pathlib import Path

import networkx as nx
import torch

from app.dashboard import load_discovery_logs, load_metrics_jsonl
from src.audit.hog_check import identify_named_graph
from src.cli import main as cli_main
from src.data.import_conjectures import import_conjectures
from src.dsl.tokenizer import encode_conjecture, parse_relation_prefix
from src.model.transformer import (
    CROPModelConfig,
    CROPTransformer,
    compute_multitask_loss,
)
from src.utils.telemetry import (
    load_checkpoint,
    notify_webhook,
    save_checkpoint,
    set_deterministic_seeds,
)

MODEL_CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "model_20m.yaml"


def test_checkpoint_resume_parity(tmp_path: Path) -> None:
    """Checkpoint save/reload restores exact model, optimizer, scheduler, step, and RNG parity."""
    set_deterministic_seeds(123)
    cfg = CROPModelConfig.from_yaml(MODEL_CFG_PATH)
    m1 = CROPTransformer(cfg)
    opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-4)
    sch1 = torch.optim.lr_scheduler.StepLR(opt1, step_size=1, gamma=0.9)

    spec = parse_relation_prefix(["LEQ", "DIV", "MUL", "C_2", "M", "N", "LAM_1"])
    ids = torch.tensor([encode_conjecture(spec, mode="CONJECTURE")], dtype=torch.long)
    batch = {"lm_input_ids": ids}

    # Advance 1 step
    loss1, _ = compute_multitask_loss(m1, batch)
    loss1.backward()
    opt1.step()
    sch1.step()
    opt1.zero_grad()

    ckpt_path = save_checkpoint(tmp_path / "step_1.pt", m1, optimizer=opt1, scheduler=sch1, step=1, epoch=1)

    # Restore into fresh model/optimizer/scheduler
    m2 = CROPTransformer(cfg)
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-4)
    sch2 = torch.optim.lr_scheduler.StepLR(opt2, step_size=1, gamma=0.9)
    info = load_checkpoint(ckpt_path, m2, optimizer=opt2, scheduler=sch2, map_location="cpu")
    assert info["step"] == 1
    assert info["epoch"] == 1

    # Take an identical next step with dropout disabled
    m1.eval()
    m2.eval()
    t1_rand = torch.rand(4)
    loss_a, _ = compute_multitask_loss(m1, batch)
    loss_a.backward()
    opt1.step()

    # Reload again to sync RNG right before step 2
    load_checkpoint(ckpt_path, m2, optimizer=opt2, scheduler=sch2, map_location="cpu")
    m2.eval()
    t2_rand = torch.rand(4)
    assert torch.allclose(t1_rand, t2_rand)

    loss_b, _ = compute_multitask_loss(m2, batch)
    loss_b.backward()
    opt2.step()

    for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
        assert torch.allclose(p1, p2, atol=1e-7)


def test_webhook_notifier_noop_and_mock_server(monkeypatch) -> None:
    """Webhook notifier safely no-ops offline and delivers JSON payload when URL is set."""
    monkeypatch.delenv("CROP_WEBHOOK_URL", raising=False)
    assert not notify_webhook("test_event", {"id": "none"})

    received: list[dict] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            received.append(json.loads(body.decode("utf-8")))
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args) -> None:
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.handle_request, daemon=True)
    t.start()
    try:
        sent = notify_webhook(
            "frontier_disproved",
            {"id": "F01"},
            webhook_url=f"http://127.0.0.1:{port}/hook",
            wait=True,
        )
        assert sent
        t.join(timeout=2.0)
        assert len(received) == 1
        assert received[0]["event"] == "frontier_disproved"
        assert received[0]["payload"]["id"] == "F01"
    finally:
        server.server_close()


def test_frontier_importer_json_csv_dedup_and_validation(tmp_path: Path) -> None:
    """Importer validates DSL syntax, rejects malformed items, and deduplicates by ast_hash."""
    json_in = tmp_path / "ext.json"
    csv_in = tmp_path / "ext.csv"
    out_pack = tmp_path / "frontier_pack.json"

    json_in.write_text(
        json.dumps(
            [
                {
                    "id": "C1",
                    "graph_class": "CLASS_CONN",
                    "prefix_tokens": ["LEQ", "CHI", "ADD", "LAM_1", "C_1"],
                },
                {
                    "id": "C1_bad",
                    "graph_class": "CLASS_CONN",
                    "prefix_tokens": ["LEQ", "ADD", "N"],
                },
            ]
        ),
        encoding="utf-8",
    )
    csv_in.write_text(
        "id,graph_class,prefix_tokens,description\n"
        "C1_comm_dup,CLASS_CONN,LEQ CHI ADD C_1 LAM_1,Duplicate via commutativity\n"
        "C2_new,CLASS_CUBIC,LEQ ZERO_FORCE ADD ALPHA C_1,Valid frontier\n",
        encoding="utf-8",
    )

    summary = import_conjectures([json_in, csv_in], out_path=out_pack)
    assert summary["input_count"] == 4
    assert summary["accepted_count"] == 2
    assert summary["rejected_count"] == 2
    assert out_pack.exists()
    saved = json.loads(out_pack.read_text(encoding="utf-8"))
    assert len(saved["conjectures"]) == 2


def test_hog_named_graph_matcher() -> None:
    """Famous spectral/extremal graphs match cleanly by isomorphism / canonical graph6."""
    from src.audit.hog_check import (
        _build_clebsch_graph,
        _build_hoffman_singleton_graph,
        _build_shrikhande_graph,
    )

    assert identify_named_graph(nx.petersen_graph()).name == "Petersen"
    assert identify_named_graph(nx.heawood_graph()).name == "Heawood"
    assert identify_named_graph(nx.LCF_graph(24, [12, 7, -7], 8)).name == "McGee"
    assert identify_named_graph(_build_clebsch_graph()).name == "Clebsch"
    assert identify_named_graph(nx.paley_graph(13)).name == "Paley(13)"
    assert identify_named_graph(_build_shrikhande_graph()).name == "Shrikhande"
    assert identify_named_graph(_build_hoffman_singleton_graph()).name == "Hoffman-Singleton"


def test_cli_smoke_and_dashboard_loaders(tmp_path: Path, capsys) -> None:
    """crop CLI subcommands (conjecture, disprove, prove, audit) and dashboard loaders work."""
    targets_path = Path(__file__).resolve().parents[1] / "data" / "open_conjectures" / "targets.json"

    assert cli_main(["conjecture", "--count", "2", "--seed", "42"]) == 0
    conj_out = json.loads(capsys.readouterr().out)
    assert len(conj_out) == 2

    assert (
        cli_main(
            [
                "disprove",
                "--target-id",
                "R01_spec_sqrt_m",
                "--targets-path",
                str(targets_path),
                "--node-schedule",
                "4",
                "6",
                "--max-generations",
                "5",
                "--population-size",
                "32",
            ]
        )
        == 0
    )
    dis_out = json.loads(capsys.readouterr().out)
    assert dis_out["refuted"] is True

    assert (
        cli_main(
            [
                "prove",
                "--target-id",
                "T01_rayleigh_handshake",
                "--targets-path",
                str(targets_path),
                "--simulations",
                "32",
            ]
        )
        == 0
    )
    prv_out = json.loads(capsys.readouterr().out)
    assert prv_out["proved"] is True

    disc_dir = tmp_path / "discoveries"
    disc_dir.mkdir(parents=True, exist_ok=True)
    k4_g6 = nx.to_graph6_bytes(nx.complete_graph(4), header=False).decode("ascii").strip()
    (disc_dir / "disproved.jsonl").write_text(
        json.dumps(
            {
                "id": "R01_cli",
                "graph_class": "CLASS_CONN",
                "prefix_tokens": ["LEQ", "LAM_1", "SQRT", "M"],
                "graph6": k4_g6,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert cli_main(["audit", "--discoveries-dir", str(disc_dir)]) == 0
    aud_out = json.loads(capsys.readouterr().out)
    assert aud_out["accepted_disproved"] == 1

    # Dashboard loaders
    metrics_file = tmp_path / "metrics.jsonl"
    metrics_file.write_text('{"epoch": 1, "mean_loss": 0.42}\n', encoding="utf-8")
    assert len(load_metrics_jsonl(metrics_file)) == 1
    logs = load_discovery_logs(disc_dir)
    assert len(logs["disproved"]) == 1
