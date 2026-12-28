# Publication figure scripts

Pure-matplotlib regenerators for Figures 1-6 of the paper. Every number is inlined in the script
itself (there is no dependency on a run directory, a cache, or a checkpoint), so a reviewer can
rebuild the whole figure set from a clean clone:

```bash
pip install matplotlib
for f in scripts/figures/fig*.py; do python "$f"; done
```

Each script writes `figures/<name>.pdf` at the repository root plus a 300 DPI
`figures/preview/<name>.png`.

| Script | Paper figure | Content |
| --- | --- | --- |
| `fig1_overview.py` | Figure 1 | Repeat-explore interference and unified signed ranking (schematic) |
| `fig1_hero_vector.py` | Figure 1 | Vector rebuild of the same three-panel hero scenario |
| `fig2_architecture.py` | Figure 3 | `USRP-Signed` architecture vs. three standard ranking stacks |
| `fig2_asymmetry_progression.py` | Figure 2 | Denominator-asymmetry dose-response + Blind-Val progression |
| `fig3_reality_check_trap.py` | Figure 4 | Cross-benchmark reality check and TRAP recovery |
| `fig4_llm_scaling_pareto.py` | Figure 5 | LLM scaling paradox and the ALL-TRAP Pareto frontier |
| `fig5_polarity_hypergraph.py` | Figure 6 | Signed polarity forensics and the long-slate rescue |

`style.py` holds the shared palette, font setup, spine cleanup, overlap checks, and `savefig`.
It is imported as a sibling module, so run the scripts from this directory or with the repository
root on `PYTHONPATH`.
