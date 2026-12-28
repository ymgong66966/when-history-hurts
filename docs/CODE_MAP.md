# Code map: every paper claim to its source file

A one-to-one index from each section, table, and figure of *When History Hurts: Diagnosing and
Resolving Repeat-Explore Interference in Personalized Product Search* to the exact module and
entrypoint that produced it.

Conventions used throughout: `$WHH_DATA_DIR` is the read-only benchmark root, `$WHH_OUTPUT_DIR` the
artifact root (see [`src/whh/config.py`](../src/whh/config.py)). All paths below are relative to the
repository root.

---

## 1. Start here

| Read this | Why |
| --- | --- |
| [`src/whh/models/usrp.py`](../src/whh/models/usrp.py) | Canonical, dependency-light statement of the architecture and the loss. Every claim about the anchored global softmax, the zero-initialised residual, the logit-space gate, the Residual Purchase Bypass, and the Repeat Teacher Anchor is readable here in about 400 lines. |
| [`src/whh/eval/metrics.py`](../src/whh/eval/metrics.py) | The evaluation protocol: `first_positive_rank`, `float32` exact analytical tie-breaking, the slice taxonomy, and the user-clustered bootstrap. |
| [`docs/LEAKAGE_AUDIT.md`](LEAKAGE_AUDIT.md) | The three benchmark protocols, the banned fields, and the two leaks that were caught and closed. |
| [`src/whh/baselines/heuristics.py`](../src/whh/baselines/heuristics.py) | The zero-training anchors that decide how every other row should be read. |

The production trainers next to `usrp.py` are the authentic research code that produced the numbers;
they share the same math but also carry the data plumbing, the compliance locks, and the seed/arm
bookkeeping.

---

## 2. Section 3 — Problem setup and the TRAP regime

| Claim | Source |
| --- | --- |
| Canonical single-target `first_positive_rank` (Eq. 1) | `src/whh/eval/metrics.py::first_positive_rank` |
| Exact analytical expected reciprocal rank under ties, `float32` | `src/whh/eval/metrics.py::analytic_rank_block`, `::rank_metrics`; production copy in `scripts/eval_pass4_blind.py::evaluate_flat_float32_analytical` |
| 1,000x user-clustered bootstrap CIs | `src/whh/eval/metrics.py::user_clustered_bootstrap_ci`, `::paired_user_bootstrap_ci` |
| Six-class behaviour taxonomy | `src/whh/eval/metrics.py::BEHAVIOUR_CLASSES`; benchmark-side labelling in `src/whh/data/kuaisearch/build/p5_history_labels_v11.py` and `src/whh/data/jdsearch/target_class.py` |
| TRAP definition (Eq. 2) and slice sizes | `src/whh/eval/metrics.py::is_trap_session`; decompositions in `src/whh/data/kuaisearch/decomposition/decompose_6class_trap_v2.py` and `src/whh/data/jdsearch/decomposition/classify.py` |

## 3. Section 4 — First-principles failure analysis

| Claim | Source |
| --- | --- |
| Proposition 1, disjoint-simplex partition bias (Eqs. 3-4) | `src/whh/models/usrp.py::DisjointSimplexMoE`, `::disjoint_simplex_log_odds_bias`; numerically verified in `tests/test_usrp_smoke.py::test_proposition_1_calibrated_gate_still_pins_the_old_distractor` |
| `log(|N_s|/|O_s|)` dose-response on JDsearch and KuaiSearch (Fig. 2a) | `src/whh/models/moe_ablations/jdsearch_39d/dose_response.py`; arms in `.../jdsearch_39d/models.py` (`separate_simplex_moe` vs `logit_space_moe`) |
| Gate-supervision relaxation `w_g: 0.50 -> 0.05` | `src/whh/models/moe_ablations/jdsearch_39d/train_eval.py` (`--gate-weight`); Instacart analogue in `src/whh/models/moe_ablations/instacart_4arm/train_eval.py` |
| Forensics: 91.7% of TRAP distractors clicked-without-purchase vs 45.1% of repurchases; 51.9% with prior skips | `src/whh/models/components/dual_polarity/forensics.py` |
| Query-trajectory pivot: 91.5% follow an earlier query, 77.9% reformulate | `src/whh/data/kuaisearch/blocks/signed_abc/extract_blocks.py` (Block C, `compute_split_block_c_q_reform`) |
| Polarity cancellation (`-51` bps ALL) and dual-polarity decoupling (`+308` bps TRAP) | `src/whh/models/signed_dynamics.py` arms `S1` / `S2` / `S3`; subspaces in `src/whh/models/components/dual_polarity/dual_polarity_core.py` |

## 4. Section 5 — Unified Global-Softmax Residual Personalization

| Component | Source |
| --- | --- |
| Anchored single global softmax (Eq. 5) | `src/whh/models/usrp.py::USRP.forward`, `::unified_global_log_softmax`; production path `src/whh/models/components/listwise_core/forward.py` |
| 2-layer bidirectional Set Transformer, `h_ctx = h_pt + lambda_ctx * TF(h_pt)` | `src/whh/models/usrp.py::USRP.encode_slate`; production `src/whh/models/components/listwise_core/models.py` (`listwise_tf`, `ctx_scale`) |
| Logit-space gate (Eq. 6), 12d buyer profile + contrastive new/old gap | `src/whh/models/usrp.py::USRP.forward`; production `src/whh/models/components/listwise_core/forward.py` (`gate_net`, `gate_scale`) |
| ID-free decoupled semantics (`USRP-Sem`) | `src/whh/models/components/event_stream/market_prior.py`; frozen encoder extraction in `src/whh/diagnostics/encoder_ladder/qwen3_encode.py` and `.../jina_probe.py` |
| Wrongful-displacement penalty + Repeat Teacher Anchor (`USRP-TRAP`) | `src/whh/models/components/listwise_core/loss.py::compute_v12_moe_loss` (`disp_weight`, `trap_margin`, teacher KL); reference form `src/whh/models/usrp.py::repeat_teacher_anchor` |
| Click pretraining (650k) + Residual Purchase Bypass (`USRP-Click`) | `src/whh/models/components/listwise_core/models.py` (`jina_bypass_*`, zero-init), `src/whh/models/components/listwise_core/train.py`; reference form `src/whh/models/usrp.py::USRP.apply_purchase_bypass` |
| Signed Fatigue (16d) / Conversion Velocity (18d) / Query-Shift (12d) | `src/whh/data/kuaisearch/blocks/signed_abc/extract_blocks.py`; consumed by `src/whh/models/signed_dynamics.py` |
| `USRP-Listwise` (no click pretraining, no signed dynamics) | `src/whh/models/moe_ablations/jdsearch_39d/models.py`, `src/whh/models/moe_ablations/instacart_4arm/models.py` (`single_list` arm) |
| `+ESMM` (CTR x CVR) | `src/whh/models/esmm.py`; signed-stream variant `src/whh/models/esmm_signed.py` |
| `+Pairformer (+SoftMRR)` | `src/whh/models/pairformer.py` (`V14PairformerModel`, `compute_top_rank_surrogate_loss`); 4-layer variants `src/whh/models/pairformer_v2.py` |
| `+Aux35` (zero-init residual graph/entity branch) | `src/whh/models/pairformer.py::build_or_load_knowledge_profile36` and `KEEP_KNOW35_IDX` in `src/whh/models/pairformer_v2.py` |

## 5. Section 6 — Benchmarks, protocols, leakage forensics

| Benchmark | Builder | Datasheet |
| --- | --- | --- |
| KuaiSearch v1.1 (Zh, out-of-time) | `src/whh/data/kuaisearch/build/p0_download_and_verify.py` ... `p7_datasheet_v11.py` | `src/whh/data/kuaisearch/README.md` |
| JDsearch (Zh, unseen-user) | `src/whh/data/jdsearch/build.py`, `parsing.py`, `pairs_builder.py` | `src/whh/data/jdsearch/DATASHEET.md` |
| Instacart-v2 (En, unseen-user) | `src/whh/data/instacart_v2/build_v2.py` | `src/whh/data/instacart_v2/DATASHEET_v2.md` |

| Audit | Source |
| --- | --- |
| Cross-split product-key cluster leak (`+0.0207` phantom MRR on RepeatNet) | `src/whh/data/kuaisearch/decomposition/leak_check.py`; runtime bans in `src/whh/models/components/listwise_core/__init__.py::assert_permitted_parquet_columns` |
| Static Top-K negative-sampler oracle | `src/whh/data/instacart_v2/build_v2.py` (full-support smoothed-popularity sampler) |
| Zero-history GBDT probe (50 trees, `0.2247` ALL / `0.0636` tail) | `src/whh/data/instacart_v2/eval_baselines_v2.py`; assertions in `src/whh/data/instacart_v2/tests/test_v2_anti_oracle.py` |
| Exact Leave-One-User-Out subtraction (`0.0000%` self-leakage) | `src/whh/models/moe_ablations/jdsearch_39d/audit.py`, `.../audit_raw.py` |
| Pass-4 pre-flight gates (cache SHA-256, 18/18 checkpoint parity) | `scripts/eval_pass4_blind.py` (Gate 1 / Gate 2) |

## 6. Tables

| Table | Content | Source |
| --- | --- | --- |
| Table 1 | Three leakage-audited benchmarks | `docs/LEAKAGE_AUDIT.md`; the three datasheets above |
| Table 2 | KuaiSearch Blind-Val (`n = 15,738`) | `scripts/eval_pass4_blind.py` over checkpoints from `scripts/train_usrp_kuaisearch.py`; tabular rows from `src/whh/baselines/parity/run_frozen_pass4_eval.py` |
| Table 3 | KuaiSearch Blind-Test (`n = 19,790`) | same, `--eval-splits test_19790`; published PPS rows from `src/whh/baselines/prodsearch/`, `src/whh/baselines/tifu_knn/`, `src/whh/baselines/repeatnet/`, `src/whh/baselines/din_sim/` |
| Table 4 Panel A | JDsearch unseen-user test (`n = 17,033`) | `scripts/train_usrp_jdsearch.py`; Core-39d / Rich-133d arms in `src/whh/models/moe_ablations/jdsearch_39d/` |
| Table 4 Panel B | Instacart-v2 unseen-user test (`n = 24,873`) | `scripts/train_usrp_instacart.py`; 4-arm suites in `src/whh/models/moe_ablations/instacart_4arm/` and `.../instacart_bge/`; tabular rows in `src/whh/baselines/tabular/instacart/run_instacart.py` |
| Table 5 (aggregates) | 3-seed means / Ens-3 probability averages | `src/whh/baselines/parity/aggregate_v12_parity.py`, `src/whh/baselines/tabular/aggregate_results.py`, `src/whh/diagnostics/encoder_ladder/aggregate_3seed.py` |

## 7. Figures

Every figure script inlines its own numbers and needs no run directory. Regenerate the whole set:

```bash
for f in scripts/figures/fig*.py; do python "$f"; done   # writes figures/*.pdf
```

| Figure | Script | Underlying run |
| --- | --- | --- |
| Fig. 1 — repeat-explore interference & unified signed ranking | `scripts/figures/fig1_overview.py`, `scripts/figures/fig1_hero_vector.py` | schematic |
| Fig. 2 — denominator asymmetry + Blind-Val progression | `scripts/figures/fig2_asymmetry_progression.py` | `src/whh/models/moe_ablations/jdsearch_39d/dose_response.py`; `scripts/eval_pass4_blind.py` |
| Fig. 3 — `USRP-Signed` architecture vs standard stacks | `scripts/figures/fig2_architecture.py` | schematic |
| Fig. 4 — cross-benchmark reality check & TRAP recovery | `scripts/figures/fig3_reality_check_trap.py` | `src/whh/baselines/*`, `scripts/eval_pass4_blind.py` |
| Fig. 5 — LLM scaling paradox & ALL-TRAP Pareto frontier | `scripts/figures/fig4_llm_scaling_pareto.py` | `src/whh/diagnostics/modality_starvation/`, `.../domain_rerank/`, `.../ic_arbiter/` |
| Fig. 6 — signed polarity forensics & long-slate rescue | `scripts/figures/fig5_polarity_hypergraph.py` | `src/whh/models/components/dual_polarity/forensics.py`; `src/whh/models/hyperslate.py` |

## 8. Section 7 — Mechanistic diagnostics

| Claim | Source |
| --- | --- |
| Modality gradient starvation, `0.0000` slope from 24M to 14B | `src/whh/diagnostics/modality_starvation/modeling.py`, `.../data.py` |
| `Qwen3-Reranker-8B` zero-shot through the native LM head (`0.2293` TRAP) | `src/whh/diagnostics/domain_rerank/qwen3/blind_top24.py` |
| LoRA text fine-tuning `+154` bps standalone, then `gamma -> 0` in fusion | `src/whh/diagnostics/domain_rerank/qwen3/train_ddp.py`, `.../metrics_oof.py`; 0.56B analogue `src/whh/diagnostics/domain_rerank/jina/train_ddp.py` |
| 5-fold out-of-fold fusion selecting `w in [0, 0.005]` | `src/whh/diagnostics/encoder_ladder/fusion_oof.py`, `.../fusion_gated.py` |
| Monotone frozen-encoder ladder (`E5-small` -> `Qwen3-8B` -> `+Jina-v3.5`) | `src/whh/diagnostics/encoder_ladder/qwen3_encode.py`, `.../jina_probe.py`, `.../train_eval.py` |
| Signed vs unsigned history prefix (`+282` bps vs `-62` bps) | `src/whh/diagnostics/ic_arbiter/bgicl_prompt.py` |
| `IC-Arbiter-7B (Blind)` `+99/+102` bps TRAP, `+15` bps ALL | `src/whh/diagnostics/ic_arbiter/bgicl_model.py`, `.../train_bgicl_ddp.py`, `.../summarize_bgicl.py` |
| Top-4 14B arbiter, `gamma: 0.25 -> 0.086` | `src/whh/diagnostics/ic_arbiter/run_top4_arbiter_14b.py` |
| Top-64 truncation misses 38.1% of gold; `HyperSlate` restores 89.7% | `src/whh/models/hyperslate.py::FullSlateHypergraphLayer`, `::run_step0_redundancy_diag` |
| `HyperSlate` `+102` bps ALL R@20, `+583` bps tail R@20 | `src/whh/models/hyperslate.py::run_beyond_arm` (arms `R1`/`R2`/`R3`) via `scripts/run_hyperslate_and_mmr.py` |
| 237-configuration MMR grid costing `-30` to `-34` bps R@10 | `src/whh/models/hyperslate.py::run_mmr_pareto_oof` |

## 9. Entrypoints

| Command | What it does |
| --- | --- |
| `python scripts/train_usrp_kuaisearch.py signed --arm S3_v2 --seeds 0,1,2` | `USRP-Signed` on KuaiSearch Dev-Diag |
| `python scripts/train_usrp_kuaisearch.py esmm --arm E1 --seeds 0,1,2` | `+ESMM` saturation control |
| `python scripts/train_usrp_kuaisearch.py pairformer --arm P3_res --seeds 0,1,2` | `+Pairformer +SoftMRR` |
| `python scripts/train_usrp_jdsearch.py --arm pf_rich133 --seeds 0,1,2` | JDsearch Rich-133d `USRP-Listwise` / `USRP-Pairformer` |
| `python scripts/train_usrp_instacart.py --arm pf_single_jina --seeds 0,1,2` | Instacart-v2 `USRP-Listwise` / `USRP-Pairformer` |
| `python scripts/run_hyperslate_and_mmr.py --arm R2 --seeds 0,1,2` | `HyperSlate` long-slate rescue |
| `python scripts/run_hyperslate_and_mmr.py --arm mmr_pareto_oof` | the 237-config MMR grid |
| `python scripts/eval_pass4_blind.py --eval-splits dev_holdout_15738,test_19790` | the pre-registered single-pass blind evaluation |

Add `--help` to any of them for the full flag list. Every script resolves its inputs from
`$WHH_DATA_DIR` and writes under `$WHH_OUTPUT_DIR` unless overridden.

## 10. Package-local test suites

`pytest` at the repository root runs `tests/` only (see `[tool.pytest.ini_options]` in
`pyproject.toml`). The per-track research suites below are the originals and are kept for reading
and for targeted runs; several need optional dependencies or a staged benchmark release.

| Suite | Needs |
| --- | --- |
| `src/whh/baselines/tifu_knn/tests/` | numpy, pyarrow (synthetic fixtures included) |
| `src/whh/baselines/prodsearch/tests/` | gensim, pandas (fixtures in `../fixtures/`) |
| `src/whh/baselines/unifiedssr/tests/` | the upstream UnifiedSSR / UnifiedSSR+ sources (not vendored here; see §11) |
| `src/whh/baselines/din_sim/tests/`, `src/whh/baselines/repeatnet/tests/` | torch |
| `src/whh/baselines/tabular/tests/`, `src/whh/baselines/parity/tests/` | catboost, scikit-learn |
| `src/whh/data/jdsearch/tests/`, `src/whh/data/instacart_v2/tests/` | a staged benchmark release under `$WHH_DATA_DIR` |
| `src/whh/models/moe_ablations/*/tests/`, `src/whh/diagnostics/*/tests/` | torch, transformers |

## 11. Deliberate omissions

| Omitted | Why |
| --- | --- |
| Benchmark releases, feature caches, checkpoints (`*.pt`, `*.cbm`, `*.npy`, `*.parquet`) | Not redistributable from this repository; rebuild with `src/whh/data/*` or stage under `$WHH_DATA_DIR`. |
| Vendored upstream UnifiedSSR / UnifiedSSR+ model sources | Third-party licensing. `src/whh/baselines/unifiedssr/vendor_loader.py` documents the expected layout; fetch the upstream trees into `vendor/`. |
| KuaiSearch v1.0 build scripts and the Instacart `english_bench` v1 build | Superseded. v1.0 predates the `product_key` ban; `english_bench` v1 carried the Top-25 sampler oracle. Only the clean generations are shipped. |
| Cluster orchestration (pod specs, schedulers, object-store credentials) | Infrastructure, not science. Artifact I/O goes through `whh.config`, which reads and writes plain directories. |
| Internal staging reports and scratch audits | Working notes, superseded by `docs/LEAKAGE_AUDIT.md` and the per-benchmark datasheets. |
