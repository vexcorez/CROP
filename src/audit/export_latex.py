"""Automated LaTeX research dossier and graph figure generator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import sympy

from src.dsl.tokenizer import load_vocab, parse_relation_prefix
from src.kernel.tactics import ProofEnv


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _render_graph_figure(graph6: str, out_path: Path, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    G = nx.from_graph6_bytes(graph6.strip().encode("ascii"))
    fig, ax = plt.subplots(figsize=(4.0, 4.0), dpi=160)
    pos = nx.spring_layout(G, seed=42) if G.number_of_nodes() > 6 else nx.circular_layout(G)
    nx.draw_networkx(
        G,
        pos=pos,
        ax=ax,
        node_color="#2563eb",
        node_size=320,
        font_color="white",
        font_size=8,
        edge_color="#475569",
        width=1.4,
    )
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def export_latex_dossier(
    verified_dir: str | Path = "data/discoveries/verified",
    out_tex: str | Path = "reports/crop_discoveries.tex",
    figures_dir: str | Path = "reports/figures",
) -> Path:
    """Export verified disproofs, proofs, and extremal bounds to LaTeX + PNG figures."""
    vdir = Path(verified_dir)
    tex_path = Path(out_tex)
    fig_dir = Path(figures_dir)
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    disproved = _read_jsonl(vdir / "disproved.jsonl")
    proved = _read_jsonl(vdir / "proved.jsonl")
    extremal = _read_jsonl(vdir / "extremal.jsonl")
    vocab_tokens = load_vocab()["tokens"]

    lines: list[str] = [
        r"\documentclass[11pt]{article}",
        r"\usepackage{amsmath,amssymb,amsthm,graphicx,booktabs}",
        r"\newtheorem{theorem}{Theorem}",
        r"\newtheorem{conjecture}{Conjecture}",
        r"\title{CROP Mathematical Discovery Dossier}",
        r"\date{}",
        r"\begin{document}",
        r"\maketitle",
        "",
        r"\section{Verified Counterexamples}",
    ]

    for idx, row in enumerate(disproved, start=1):
        g6 = str(row["graph6"])
        fig_file = fig_dir / f"disproof_{idx}.png"
        named = row.get("named_graph")
        title = f"{row.get('id', f'CE-{idx}')}"
        if named:
            title += f" ({named['name']}, {named['hog_id']})"
        _render_graph_figure(g6, fig_file, title)

        lines.extend(
            [
                rf"\subsection*{{Disproof {idx}: \texttt{{{row.get('id', '')}}}}}",
                rf"\[ {row.get('latex', '')} \]",
                rf"Refuted by graph6 \texttt{{{g6}}} ($n={row.get('num_nodes', '?')}$, $m={row.get('num_edges', '?')}$)",
            ]
        )
        if named:
            lines.append(rf"— Matched canonical graph: \textbf{{{named['name']}}} ({named['hog_id']}).")
        lines.extend(
            [
                rf"Verified 50-digit violation margin: $\texttt{{{row.get('margin_50dp', '')}}}$.",
                r"\begin{center}",
                rf"\includegraphics[width=0.45\linewidth]{{figures/{fig_file.name}}}",
                r"\end{center}",
                "",
            ]
        )

    lines.append(r"\section{Verified Symbolic Proofs}")
    for idx, row in enumerate(proved, start=1):
        spec = parse_relation_prefix(row["prefix_tokens"], graph_class=row["graph_class"])
        env = ProofEnv(spec)
        lines.extend(
            [
                rf"\begin{{theorem}}[{row.get('id', f'Thm-{idx}')}]",
                rf"$ {row.get('latex', '')} $",
                r"\end{theorem}",
                r"\begin{proof}",
                r"\begin{align*}",
                rf"D_0 &= {sympy.latex(env.goal)} \ge 0 \\",
            ]
        )
        for step_i, tac in enumerate(row.get("tactics", []), start=1):
            tac_latex = vocab_tokens.get(tac, {}).get("latex", tac)
            env.step(tac)
            lines.append(rf"D_{step_i} &= {sympy.latex(env.goal)} \ge 0 && \text{{({tac_latex})}} \\")
        lines.extend([r"\end{align*}", r"\end{proof}", ""])

    lines.append(r"\section{Extremal Bounds \& Saliency}")
    for idx, row in enumerate(extremal, start=1):
        lines.extend(
            [
                rf"\subsection*{{Extremal {idx}: \texttt{{{row.get('id', '')}}}}}",
                rf"\[ {row.get('latex', '')} \]",
                rf"Best observed margin: $\texttt{{{row.get('best_margin', 0.0):.6f}}}$.",
                "",
            ]
        )

    lines.append(r"\end{document}")
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tex_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export verified CROP discoveries to LaTeX.")
    parser.add_argument("--verified-dir", type=str, default="data/discoveries/verified")
    parser.add_argument("--out-tex", type=str, default="reports/crop_discoveries.tex")
    parser.add_argument("--figures-dir", type=str, default="reports/figures")
    args = parser.parse_args(argv)

    out = export_latex_dossier(args.verified_dir, args.out_tex, args.figures_dir)
    print(f"Exported LaTeX dossier to {out}")


if __name__ == "__main__":
    main()
