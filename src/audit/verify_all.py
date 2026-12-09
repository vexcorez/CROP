"""Subprocess-isolated zero-ML verification gate (src/audit/verify_all.py)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def verify_discoveries(
    discoveries_dir: str | Path = "data/discoveries",
    verified_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Spawn a clean zero-ML Python subprocess to independently verify all discoveries."""
    disc = Path(discoveries_dir).resolve()
    ver = Path(verified_dir).resolve() if verified_dir is not None else (disc / "verified")
    repo_root = Path(__file__).resolve().parents[2]

    cmd = [
        sys.executable,
        "-m",
        "src.audit._isolated_worker",
        "--discoveries-dir",
        str(disc),
        "--verified-dir",
        str(ver),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Isolated audit worker failed (exit={proc.returncode}): {proc.stderr or proc.stdout}"
        )
    return dict(json.loads(proc.stdout.strip()))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run zero-ML isolated verification gate.")
    parser.add_argument("--discoveries-dir", type=str, default="data/discoveries")
    parser.add_argument("--verified-dir", type=str, default=None)
    args = parser.parse_args(argv)

    summary = verify_discoveries(args.discoveries_dir, args.verified_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
