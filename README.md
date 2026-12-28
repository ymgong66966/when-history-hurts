# When History Hurts

**Diagnosing and Resolving Repeat-Explore Interference in Personalized Product Search**
SIGIR 2027 submission — research code, benchmark builders, baselines, and diagnostics.

---

## The problem in one paragraph

A shopper bought road-running shoes last month and searches today for *"waterproof trail shoes."*
Retrieval returns fifty candidates: forty-nine trail shoes and, via lexical overlap and store
popularity, the exact road shoe they already own or a sneaker they clicked three times without
buying. Ignoring history forfeits repeat-purchase gains; uniformly boosting interacted items pins
irrelevant history to Rank 1 and buries the intended product. We call the second failure a **TRAP
session**: a query in which a previously interacted item appears in the slate as a distractor while
the shopper buys something new.

Under identical leakage-audited protocols on KuaiSearch, JDsearch, and Instacart-v2, published
neural personalization models (ZAM, TEM, TIFU-KNN, UnifiedSSR+, pure-sequence RepeatNet) **trail a
zero-training exact-memory heuristic** (`Mem+Pop`) by 0.017 to 0.091 MRR — while that same
memorization cuts **TRAP MRR by 27.7% to 37.0%** across three benchmarks and two languages.

## Why both failures happen

1. **Disjoint-simplex Mixture-of-Experts rankers provably carry a pool-size bias.** Normalising
   seen and unseen candidates on *separate* simplices and blending them with a session gate
   introduces an additive `log(|N_s| / |O_s|)` log-odds term between session calibration and item
   ranking. With one seen item against 100 unseen ones, a gate that *correctly* predicts 80%
   exploration still hands 20% of the mass to the single old item versus 0.8% to each new one.
2. **Positive-only history confuses loyalty with rejection.** **91.7%** of TRAP distractors had been
   clicked *without* purchase, against only **45.1%** of genuine repurchase targets. A positive-only
   encoder has to represent two opposite posteriors with one sign.
3. **Mixing both polarities in one attention stream cancels them.** Attention weights are
   non-negative and sum to one, so a candidate that resembles both a past purchase and a rejected
   click sees `+v` and `-v` cancel on the shared convex simplex — a loss of **-51 bps** ALL MRR.

## What fixes them

**Unified Global-Softmax Residual Personalization (USRP)** scores every candidate inside **one**
softmax anchored on a strictly causal, non-personalised conversion prior:

```
P(c | s) = exp(l_s(c)) / sum_{c' in C_s} exp(l_s(c'))
l_s(c)  = alpha_base * b_s(c) + Delta_theta(c | s)        # Delta zero-initialised at the output
```

Candidates interact across the full uncapped slate through a 2-layer permutation-equivariant
bidirectional Set Transformer. On mixed slates a **logit-space** gate modulates repeat and explore
logits *inside the shared normaliser*, which removes the `log(|N_s| / |O_s|)` bias by construction.
**USRP-Signed** adds three strictly causal, polarity-separated dynamic blocks — signed fatigue (16d),
conversion velocity (18d), query-shift trajectory (12d) — so bought loyalty and unbought-click
fatigue never share a value vector. It holds ~2.7M parameters and scores a full slate in **under
3 ms**.

Read [`src/whh/models/usrp.py`](src/whh/models/usrp.py) first; it states the whole architecture and
loss in one file.

---

## Headline results

All comparisons are at **identical feature matrices and identical splits**, 3-seed means, with
95% CIs from a 1,000x user-clustered bootstrap.

### KuaiSearch Blind-Test (`n = 19,790`, out-of-time)

| Method | MRR (3-seed) | Ens-3 | NDCG@10 | R@1 (%) | TRAP MRR | Cold-Item |
| --- | --- | --- | --- | --- | --- | --- |
| ZAM (CIKM'19) / TEM (SIGIR'20) | 0.3027 / 0.3066 | — | 0.3809 / 0.3841 | 12.67 / 12.90 | — | — |
| TIFU-KNN (SIGIR'20) | 0.3046 | — | 0.3862 | 13.74 | 0.1958 | — |
| RepeatNet (AAAI'19, pure sequence) | 0.3410 | — | 0.4150 | 18.12 | 0.1464 | — |
| **Mem+Pop (zero-training floor)** | **0.3577** | — | 0.4292 | 19.86 | **0.1391** | 0.3887 |
| DIN (KDD'18) / SIM (CIKM'20) + priors | 0.3650 / 0.3654 | — | 0.4388 / 0.4392 | 20.51 / 20.59 | 0.1543 | — |
| CatBoost YetiRank (Full-660d) | 0.3837 | 0.3837 | 0.4573 | 22.39 | 0.1741 | 0.4039 |
| DCN-v2 (Full-660d) | 0.3823 | 0.3854 | 0.4555 | 22.40 | 0.1803 | 0.4118 |
| **USRP-Signed** | **0.3892** | **0.3904** | **0.4620** | **23.10** | **0.1937** | 0.4209 |
| USRP-Signed + ESMM | 0.3886 | 0.3896 | 0.4613 | 23.01 | 0.1944 | **0.4293** |
| USRP-Signed + Pairformer (+SoftMRR) | 0.3894 | 0.3899 | 0.4625 | 23.04 | 0.1915 | 0.4231 |
| USRP-Signed + Pairformer + Aux35 | 0.3898 | 0.3904 | 0.4630 | 23.09 | 0.1929 | 0.4198 |

Against same-feature DCN-v2: **+69 bps [+48, +91] ALL** and **+134 bps [+96, +172] TRAP**. The TRAP
gain is roughly twice the ALL gain — bidirectional self-attention helps most among near-substitutes
and least where memory alone decides.

### Cross-benchmark, at feature parity

| Benchmark | Regime | `rho` | USRP vs DCN-v2 | USRP vs CatBoost | TRAP recovery |
| --- | --- | --- | --- | --- | --- |
| KuaiSearch (Zh, `M ~ 20`) | out-of-time | 12.6% | +55 to +69 bps | +55 to +69 bps | 75%-77% of the collapse |
| JDsearch (Zh, `M ~ 90-200`) | unseen-user | 4.3% | +67 to +79 bps | +137 to +149 bps | 0.2437 vs 0.2053 CatBoost |
| Instacart-v2 (En, `M = 50`) | unseen-user | 61.6% | **+564 bps** | **+593 bps** | 0.2478 — *above* No-History |

A phase diagram, not a leaderboard. Short, text-rich, low-repeat search is
*representation- and dynamics-bound*; long anonymous slates are *competition-bound* (dozens of
near-substitutes, almost no repeat signal, so listwise competition is the mechanism); high-repeat
replenishment is *periodicity-bound* (a frequency-recency heuristic sets a high floor and listwise
attention resolves same-aisle substitution). Reading one cell as universal is what produced the
field's contradictory conclusions about history, heuristics, and heavy architectures.

### Where extra capacity stops paying

| Addition | Effect |
| --- | --- |
| Signed dynamics over positive-only `USRP-Click` | **+96 bps [+61, +131] TRAP**, +39 bps [+22, +57] ALL |
| `ESMM` (CTR x CVR) | ALL and TRAP unchanged; **+84 bps [+59, +112] Cold-Item** — repairs an identifiability hole, not a general gain |
| `Pairformer + SoftMRR` | +17 bps [+5, +29] ALL on Blind-Val, a tie on Blind-Test, and a significant TRAP cost (-28 / -29 bps) |
| `Aux-35` graph / entity features | nothing out of sample, both intervals containing zero |
| Joint CausalLM + tabular fine-tuning, 24M to 14B | **0.0000 scaling slope** (modality gradient starvation) |
| Residual 0.56B-14B rerankers atop `USRP-Signed` | shrink to `gamma -> 0`; out-of-fold fusion selects `w in [0, 0.005]` |
| `IC-Arbiter-7B (Blind)` on ambiguous slates | **+99 bps [+61, +138] TRAP**, only +15 bps [+1, +30] ALL |
| `HyperSlate` uncapped `O(M.K)` routing | **+102 bps [+34, +174] ALL R@20**, **+583 bps [+90, +1041] tail R@20** |
| 237-configuration post-hoc MMR grid | **-30 to -34 bps R@10** — diversification fights a calibrated posterior |

---

## Repository map

```
when-history-hurts/
├── README.md                     # you are here
├── docs/
│   ├── CODE_MAP.md               # every paper section / table / figure -> exact source file
│   └── LEAKAGE_AUDIT.md          # the three protocols, banned fields, and the two closed leaks
├── src/whh/
│   ├── config.py                 # WHH_DATA_DIR / WHH_OUTPUT_DIR; no hard-coded machine paths
│   ├── eval/metrics.py           # first_positive_rank, float32 analytical ties, slices, bootstrap
│   ├── models/
│   │   ├── usrp.py               # canonical reference implementation  <-- read first
│   │   ├── signed_dynamics.py    # USRP-Signed: the 4-polarity signed event-stream ranker
│   │   ├── esmm.py               # entire-space CTR x CVR factorization
│   │   ├── pairformer.py         # pairwise-bias attention + SoftMRR
│   │   ├── hyperslate.py         # uncapped O(M.K) ISAB routing, hypergraph, 237-config MMR grid
│   │   ├── components/           # collators, loaders, market priors, losses, metrics, OOF
│   │   └── moe_ablations/        # 4-arm no-hist / single-list / separate-simplex / logit-space
│   ├── data/
│   │   ├── kuaisearch/           # v1.1 build, causal Blocks A-F, Pass-4 caches, decompositions
│   │   ├── jdsearch/             # build, Rich-133d features, gap/leak decomposition
│   │   └── instacart_v2/         # anti-oracle builder + 7-assertion zero-history GBDT probe
│   ├── baselines/
│   │   ├── heuristics.py         # Pop+BM25, Mem+Pop, FreqMem+Pop, No-History anchors
│   │   ├── tabular/  parity/     # same-feature CatBoost YetiRank & DCN-v2 (Full-660d parity)
│   │   ├── prodsearch/           # ZAM, TEM
│   │   ├── tifu_knn/  unifiedssr/  repeatnet/  din_sim/
│   └── diagnostics/
│       ├── modality_starvation/  # joint LLM + tabular fine-tuning (the 0.0000 slope)
│       ├── domain_rerank/        # 2-fold OOF jina-v3.5 and Qwen3-Reranker-8B LoRA shrinkage
│       ├── ic_arbiter/           # IC-Arbiter-7B (blind) and Top-4 14B in-context TRAP arbiters
│       └── encoder_ladder/       # frozen-encoder extraction ladder
├── scripts/                      # five CLI entrypoints + figures/
└── tests/                        # metrics protocol + USRP/HyperSlate/Proposition-1 smoke tests
```

324 Python modules; the research code under `src/whh/models`, `src/whh/data`, `src/whh/baselines`,
and `src/whh/diagnostics` is the code that produced the paper's numbers, with cluster orchestration
and object-store credentials removed and all paths routed through `whh.config`.

---

## Setup

```bash
git clone <this-repository> && cd when-history-hurts
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # core: numpy, scipy, pandas, pyarrow, torch, pytest
# optional extras, install what you need:
pip install -e ".[tabular]"        # catboost, scikit-learn      -> tabular baselines
pip install -e ".[llm]"            # transformers, peft          -> LLM diagnostics
pip install -e ".[build]"          # jieba, datasketch, gensim   -> benchmark builders
pip install -e ".[figures]"        # matplotlib                  -> figure regeneration
```

Two environment variables decide where everything lives; both have repo-relative defaults, so a
fresh clone runs the tests and the figures with no configuration at all:

```bash
export WHH_DATA_DIR=/path/to/benchmarks     # default ./data   (read-only releases)
export WHH_OUTPUT_DIR=/path/to/runs         # default ./outputs (caches, checkpoints, metrics)
```

Expected layout under `$WHH_DATA_DIR`:

```
kuaisearch/build/v1.1/{sessions,items,user_events,labels,pairs}.parquet
jdsearch/build/v1/{sessions,items,user_events}.parquet
english_bench/build/v2/{sessions,items,user_events,train_prior_pop}.parquet
models/{Qwen/Qwen3-Embedding-8B, jinaai/jina-reranker-v3.5, intfloat/multilingual-e5-small}/
```

The benchmark releases are not redistributed here. Rebuild them from the public sources with
`src/whh/data/*` (each package ships its datasheet and its audit), or stage an existing release
under `$WHH_DATA_DIR`.

---

## Quickstart

```bash
# 1. Verify the evaluation protocol and the architecture claims (no data needed, ~2 s)
pytest                                     # 42 tests: ties, slices, bootstrap, USRP, Proposition 1

# 2. Regenerate every publication figure (no data needed)
for f in scripts/figures/fig*.py; do python "$f"; done     # -> figures/*.pdf

# 3. Reproduce the zero-training heuristic floors on a staged release
python -c "from whh.baselines.heuristics import HEURISTIC_REFERENCE as H; print(H)"

# 4. Train USRP-Signed on KuaiSearch Dev-Diag (3 seeds)
python scripts/train_usrp_kuaisearch.py signed --arm S3_v2 --seeds 0,1,2

# 5. Cross-benchmark
python scripts/train_usrp_jdsearch.py  --seeds 0,1,2       # JDsearch Rich-133d
python scripts/train_usrp_instacart.py --seeds 0,1,2       # Instacart-v2

# 6. Long-slate recall rescue and the diversification grid
python scripts/run_hyperslate_and_mmr.py --arm R2 --seeds 0,1,2
python scripts/run_hyperslate_and_mmr.py --arm mmr_pareto_oof

# 7. Pre-registered single-pass blind evaluation (two mandatory pre-flight gates)
python scripts/eval_pass4_blind.py --eval-splits dev_holdout_15738,test_19790
```

Add `--help` to any entrypoint for its full flag list.

---

## Evaluation protocol

Full specification in [`docs/LEAKAGE_AUDIT.md`](docs/LEAKAGE_AUDIT.md). In brief:

* **One canonical target per session**, scored by `first_positive_rank`, so multi-positive slates
  cannot inflate a result.
* **`float32` comparison with exact analytical tie-breaking.** Ties are resolved by expectation over
  the tie block, never by slate position or a random draw, and tie rates are reported per slice.
* **1,000x user-clustered bootstrap CIs.** Whole users are resampled, because one shopper
  contributes many correlated sessions.
* **Blind discipline.** Development happens on Dev-Diag only; frozen checkpoints touch the blind
  splits exactly once, behind two mechanical pre-flight gates (cache digests and 18/18 checkpoint
  parity).
* **Banned at runtime:** cross-split `product_key` and every derivative, raw item / seller / user
  IDs, and the key-map Parquet files. `USRP` carries no learnable ID embedding at all.

Two leaks were caught and closed, each of which would have produced a publishable-looking
improvement invisible in aggregate metrics: the cross-split product-key cluster (`+0.0207` phantom
MRR on RepeatNet) and the static Top-25 negative-sampler oracle
(`P(y = 1 | rank > 25) = 99.66%`, replaced by full-support smoothed-popularity sampling at
`1.39%` and verified by a zero-history GBDT probe).

---

## What we recommend other benchmarks report

1. `Mem+Pop` (or `FreqMem+Pop`) and a matched `No-History` control, alongside every learned model.
2. TRAP slices — aggregate MRR hides repeat-explore interference entirely.
3. A standardised `first_positive_rank` with its tie rate.
4. A zero-history GBDT probe on every sampled candidate pool.
5. A ban on cross-split cluster keys and raw item identifiers.

## Known limits

TRAP precision at rank 1 stays below the no-history controls on every benchmark (3.6%-4.5% versus
~8.5% on KuaiSearch, 7.5%-8.0% versus 15.7% on JDsearch, 6.3% versus 8.6% on Instacart-v2). Under an
underspecified query such as *"running shoes"*, a Bayes-optimal ranker arguably *should* keep mass on
a non-fatigued item the shopper has already seen, because nothing negates it; closing that gap needs
interaction, not a better offline loss. The deep tail of truncated long slates is the other place
where capacity is still genuinely missing.

## License

MIT — see [LICENSE](LICENSE). Author attribution is withheld pending double-blind review.
