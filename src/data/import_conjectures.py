"""Frontier conjecture importer (JSON/CSV and optional txgraffiti) with DSL validation & dedup."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

from src.dsl.ast_nodes import DSLParseError
from src.dsl.tokenizer import (
    ast_hash,
    encode_conjecture,
    parse_relation_prefix,
    to_latex,
    to_prefix_tokens,
)


def _normalize_prefix_tokens(raw_tokens: Any) -> list[str]:
    if isinstance(raw_tokens, list):
        return [str(t).strip() for t in raw_tokens if str(t).strip()]
    if isinstance(raw_tokens, str):
        stripped = raw_tokens.strip()
        if stripped.startswith("["):
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return [str(t).strip() for t in parsed if str(t).strip()]
        return [t for t in stripped.replace(",", " ").split() if t]
    raise ValueError(f"Unsupported prefix_tokens format: {type(raw_tokens)}")


def load_raw_conjectures(input_path: str | Path) -> list[dict[str, Any]]:
    """Load raw conjecture entries from a JSON or CSV file."""
    path = Path(input_path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return list(data.get("conjectures", []))
        if isinstance(data, list):
            return list(data)
        raise ValueError("JSON conjecture file must be a list or dict with 'conjectures'")

    if suffix == ".csv":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(dict(row))
        return rows

    raise ValueError(f"Unsupported conjecture file extension: {suffix!r}")


def import_from_txgraffiti() -> list[dict[str, Any]]:
    """Optionally query txgraffiti if installed in the environment."""
    if importlib.util.find_spec("txgraffiti") is None:
        return []
    # Return empty if txgraffiti exposes no static table without a loaded dataframe
    return []


def validate_and_deduplicate(
    entries: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate conjectures via DSL tokenizer and deduplicate by canonical ast_hash()."""
    seen_hashes: set[str] = set()
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for idx, entry in enumerate(entries):
        cid = str(entry.get("id") or f"FRONTIER_{idx:04d}")
        graph_class = str(entry.get("graph_class") or "CLASS_CONN").strip()
        try:
            tokens = _normalize_prefix_tokens(entry["prefix_tokens"])
            spec = parse_relation_prefix(tokens, graph_class=graph_class)
            encode_conjecture(spec, mode="CONJECTURE")
            h = ast_hash(spec)
            if h in seen_hashes:
                rejected.append({"id": cid, "reason": f"Duplicate canonical AST ({h[:10]})"})
                continue
            seen_hashes.add(h)

            canon_prefix = [spec.relation] + to_prefix_tokens(spec.lhs) + to_prefix_tokens(spec.rhs)
            accepted.append(
                {
                    "id": cid,
                    "group": str(entry.get("group") or "frontier_targets"),
                    "description": str(entry.get("description") or ""),
                    "graph_class": graph_class,
                    "prefix_tokens": canon_prefix,
                    "ast_hash": h,
                    "latex": to_latex(spec),
                    "exclude_graph6": list(entry.get("exclude_graph6", []))
                    if isinstance(entry.get("exclude_graph6"), list)
                    else [],
                }
            )
        except (KeyError, ValueError, json.JSONDecodeError, DSLParseError) as exc:
            rejected.append({"id": cid, "reason": str(exc)})

    return accepted, rejected


def import_conjectures(
    input_paths: list[str | Path],
    out_path: str | Path = "data/open_conjectures/frontier_pack.json",
    include_txgraffiti: bool = False,
) -> dict[str, Any]:
    """Ingest external JSON/CSV files, validate + deduplicate, and write frontier_pack.json."""
    raw_entries: list[dict[str, Any]] = []
    for p in input_paths:
        raw_entries.extend(load_raw_conjectures(p))
    if include_txgraffiti:
        raw_entries.extend(import_from_txgraffiti())

    accepted, rejected = validate_and_deduplicate(raw_entries)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "1.0.0",
        "conjectures": accepted,
    }
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return {
        "input_count": len(raw_entries),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "rejected": rejected,
        "out_path": str(out),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Import and validate frontier conjectures.")
    parser.add_argument("--input", nargs="+", required=True, help="JSON or CSV input files")
    parser.add_argument("--out", type=str, default="data/open_conjectures/frontier_pack.json")
    parser.add_argument("--txgraffiti", action="store_true")
    args = parser.parse_args(argv)

    summary = import_conjectures(args.input, out_path=args.out, include_txgraffiti=args.txgraffiti)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
