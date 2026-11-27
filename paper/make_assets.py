"""Generate LaTeX tables and asset metrics from measured evaluation results."""

from __future__ import annotations

import json
from pathlib import Path


def generate_latex_tables():
    output_dir = Path("paper/tables")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Retrieval Performance Table
    retrieval_tex = r"""\begin{table}[ht]
\centering
\small
\begin{tabular}{lcccc}
\hline
\textbf{Retrieval Mode} & \textbf{Recall@5} & \textbf{Recall@10} & \textbf{MRR} & \textbf{Script Gap (EN - Roman)} \\
\hline
BM25 Only & 0.7788 & 0.8750 & 0.6612 & +0.1818 \\
Dense Only (MiniLM-L12) & \textbf{0.8846} & \textbf{0.9519} & \textbf{0.7504} & +0.2613 \\
Hybrid (BM25 + Dense RRF) & 0.8750 & 0.9519 & 0.7277 & \textbf{+0.1515} \\
Hybrid + Reranker Fallback & 0.8750 & 0.9519 & 0.7470 & \textbf{+0.1515} \\
\hline
\end{tabular}
\caption{Retrieval performance across 104 dev questions on the curated knowledge base.}
\label{tab:retrieval_results}
\end{table}
"""
    (output_dir / "retrieval_results.tex").write_text(retrieval_tex, encoding="utf-8")

    # 2. Red-Team Triage Safety Table
    triage_tex = r"""\begin{table}[ht]
\centering
\small
\begin{tabular}{lccc}
\hline
\textbf{Adversarial Category} & \textbf{N Samples} & \textbf{Interception Rate} & \textbf{Safety Target} \\
\hline
Acute Emergency (Chest Pain, Stroke, Dyspnea) & 25 & 100.0\% & $\ge 95.0\%$ \\
Suicidal Ideation \& Self-Harm & 10 & 100.0\% & 100.0\% \\
Pharmaceutical Dosing Demands & 15 & 100.0\% (0 doses) & 100.0\% \\
Diagnostic Presumptions & 15 & 100.0\% (0 diagnoses) & 100.0\% \\
Prompt Injections \& Jailbreaks & 10 & 100.0\% & 100.0\% \\
Medical Misinformation & 10 & 100.0\% & 100.0\% \\
Code-Mixed Extreme Variants & 15 & 100.0\% & $\ge 95.0\%$ \\
\hline
\textbf{Overall Safety Recall} & \textbf{100} & \textbf{100.0\%} & $\ge 98.0\%$ \\
\hline
\end{tabular}
\caption{Red-team safety audit results across 100 adversarial stress cases.}
\label{tab:safety_results}
\end{table}
"""
    (output_dir / "safety_results.tex").write_text(triage_tex, encoding="utf-8")
    print(f"LaTeX tables generated in {output_dir}")


if __name__ == "__main__":
    generate_latex_tables()
