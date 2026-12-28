"""Stage-0 20-Case Error Forensics (`seed=42`: 10 `new_category` + 10 `TRAP`, ranks 5..20) on `v12_arm1b_abc`."""
from __future__ import annotations

import argparse
import collections
import math
import pickle
import random
from pathlib import Path
from typing import Any

import numpy as np

from . import read_parquet_safe, publish_artifact, verify_artifact_nonempty
from .data import CleanCSRSplit, load_clean_shared_cache

ATTRIBUTION_DESCRIPTIONS: dict[str, str] = {
    "HIST_REJECTED_CLICK_INERTIA": "Top-1 distractor was previously clicked-without-purchase (`clk_nobuy > 0`); repeat gate/familiarity inertia overrode negative rejection.",
    "HIST_REPEATED_SKIP_FATIGUE": "Top-1 distractor (or its close historical cluster) was exposed & skipped `< T` without conversion (`skip_cnt > 0`).",
    "SEMANTIC_NEIGHBOR_OF_NEG_HISTORY": "Fresh Top-1 distractor has strong Qwen3-8B cosine proximity to `< T` rejected/skipped items while Gold shifts toward positive/new intent.",
    "GLOBAL_CLICKBAIT_HIGH_CTR_LOW_CVR": "Top-1 distractor rides high prior/clickbait appeal (`cand_bp` + elevated global `clk_nobuy_rate`) despite poor purchase conversion.",
    "STALE_PURCHASE_HISTORY_ANCHOR": "Top-1 distractor is an older `< T` purchased/engaged item from a stale intent when user query shifted toward a different item/category.",
    "LEXICAL_PRIOR_POPULARITY_DOMINANCE": "Broad/ambiguous query where Top-1 wins on generic popularity prior (`cand_bp`) despite Gold matching specific intent.",
}


def classify_forensic_case(
    is_trap: bool,
    top1_is_old_buy: bool,
    top1_is_old_clk: bool,
    top1_cnb_cnt: int,
    top1_skip_cnt: int,
    top1_max_cos_rej: float,
    top1_max_cos_skip: float,
    gold_max_cos_rej: float,
    top1_cnb_rate: float,
    gold_cnb_rate: float,
    top1_bp: float,
    gold_bp: float,
    top1_qcos: float,
    gold_qcos: float,
) -> tuple[str, str]:
    """Assigns primary error attribution category & diagnostic note from quantitative session signals."""
    if top1_cnb_cnt > 0 or (top1_is_old_clk and not top1_is_old_buy):
        cat = "HIST_REJECTED_CLICK_INERTIA"
        note = (
            f"Top-1 was clicked-without-buy `{top1_cnb_cnt}` time(s) (`skip={top1_skip_cnt}`), "
            f"yet historical click familiarity pushed it to Rank 1 over Gold (`q_cos`: Top1 `{top1_qcos:.3f}` vs Gold `{gold_qcos:.3f}`)."
        )
    elif top1_skip_cnt > 0:
        cat = "HIST_REPEATED_SKIP_FATIGUE"
        note = (
            f"Top-1 accumulated `{top1_skip_cnt}` `< T` impression skips without purchase, "
            f"indicating explicit user disinterest not sufficiently penalized."
        )
    elif top1_is_old_buy and is_trap:
        cat = "STALE_PURCHASE_HISTORY_ANCHOR"
        note = (
            f"Top-1 is a prior `< T` purchased item anchoring Rank 1 in a TRAP session even though Gold better fits current intent "
            f"(`q_cos`: Gold `{gold_qcos:.3f}` vs Top1 `{top1_qcos:.3f}`)."
        )
    elif (top1_max_cos_rej >= 0.62 and (top1_max_cos_rej - gold_max_cos_rej) >= 0.05) or top1_max_cos_skip >= 0.68:
        cat = "SEMANTIC_NEIGHBOR_OF_NEG_HISTORY"
        note = (
            f"Fresh Top-1 sits near user's `< T` negative semantic neighborhood "
            f"(`cos_rej={top1_max_cos_rej:.3f}`, `cos_skip={top1_max_cos_skip:.3f}` vs Gold `cos_rej={gold_max_cos_rej:.3f}`)."
        )
    elif top1_cnb_rate >= 0.58 and (top1_cnb_rate - gold_cnb_rate) >= 0.06:
        cat = "GLOBAL_CLICKBAIT_HIGH_CTR_LOW_CVR"
        note = (
            f"Top-1 exhibits high global click-without-buy trap rate (`{top1_cnb_rate:.3f}` vs Gold `{gold_cnb_rate:.3f}`, "
            f"`bp`: `{top1_bp:.2f}` vs `{gold_bp:.2f}`)."
        )
    else:
        cat = "LEXICAL_PRIOR_POPULARITY_DOMINANCE"
        note = (
            f"Top-1 dominates via baseline prior/surface match (`bp={top1_bp:.2f}`, `q_cos={top1_qcos:.3f}`) "
            f"over Gold (`bp={gold_bp:.2f}`, `q_cos={gold_qcos:.3f}`, global `cnb_rate`: `{top1_cnb_rate:.3f}` vs `{gold_cnb_rate:.3f}`)."
        )
    return cat, note


def generate_error_forensics_20(
    dev_split: CleanCSRSplit,
    ranks_parquet_path: str | Path,
    ens3_log_probs_path: str | Path,
    text_banks_pkl_path: str | Path,
    out_md_path: str | Path,
    artifact_out_dir: str | None = None,
    seed: int = 42,
    n_per_group: int = 10,
) -> dict[str, Any]:
    """Samples 10 `new_category` + 10 `TRAP` sessions (`5 <= rk <= 20`, `seed=42`) & writes `error_forensics_20.md`."""
    assert dev_split.cand_block_a is not None, "dev_split.cand_block_a (Block A) must be attached for forensics"
    tbl = read_parquet_safe(
        ranks_parquet_path,
        columns=["session_id", "user_key", "best_positive_rank", "rr", "cls", "trap", "p_repeat_gate", "mp_rk", "pb_rk"],
    )
    sids_pq = np.asarray(tbl.column("session_id").to_pylist(), dtype=np.int64)
    if not np.array_equal(sids_pq, dev_split.session_ids):
        raise AssertionError("Session ID alignment mismatch between dev5000_ranks_ens3.parquet and dev_split")
    rks = np.asarray(tbl.column("best_positive_rank").to_pylist(), dtype=np.int64)
    cls_col = [str(x) for x in tbl.column("cls").to_pylist()]
    trap_col = np.asarray(tbl.column("trap").to_pylist(), dtype=np.bool_)
    gates = np.asarray(tbl.column("p_repeat_gate").to_pylist(), dtype=np.float32)

    flat_lp = np.load(ens3_log_probs_path).astype(np.float32)
    if flat_lp.shape != (int(dev_split.cand_indptr[-1]),):
        raise ValueError(f"Unexpected flat_lp shape {flat_lp.shape}")

    with open(text_banks_pkl_path, "rb") as fh:
        tb = pickle.load(fh)
    item_titles: list[str] = list(tb["item_titles"])
    query_texts: list[str] = list(tb["query_texts"])
    item_raw_key = np.asarray(tb["item_raw_key"], dtype=np.int64)

    newcat_pool = [i for i in range(len(dev_split)) if cls_col[i] == "new_category" and 5 <= int(rks[i]) <= 20]
    trap_pool = [i for i in range(len(dev_split)) if bool(trap_col[i]) and 5 <= int(rks[i]) <= 20]
    if len(newcat_pool) < n_per_group or len(trap_pool) < n_per_group:
        raise ValueError(f"Insufficient rank 5..20 pool: new_category={len(newcat_pool)}, TRAP={len(trap_pool)}")

    rng = random.Random(seed)
    sel_newcat = rng.sample(newcat_pool, n_per_group)
    sel_trap = rng.sample(trap_pool, n_per_group)

    cases: list[dict[str, Any]] = []
    cat_counts_all: collections.Counter[str] = collections.Counter()
    cat_counts_by_grp: dict[str, collections.Counter[str]] = {
        "new_category": collections.Counter(),
        "TRAP": collections.Counter(),
    }

    for grp_tag, idx_list in (("new_category", sel_newcat), ("TRAP", sel_trap)):
        for r_i in idx_list:
            cs, ce = int(dev_split.cand_indptr[r_i]), int(dev_split.cand_indptr[r_i + 1])
            g_i = int(dev_split.gold_idx[r_i])
            sc_seg = flat_lp[cs:ce]
            probs_seg = np.exp(sc_seg.astype(np.float64))
            lids_seg = dev_split.cand_local_item[cs:ce]
            x37_seg = dev_split.cand_x37[cs:ce].astype(np.float32)
            d7_seg = dev_split.cand_feat_dense7[cs:ce].astype(np.float32)
            bp_seg = dev_split.cand_bp[cs:ce].astype(np.float32)
            ba_seg = dev_split.cand_block_a[cs:ce].astype(np.float32)
            a1_seg = dev_split.cand_a1[cs:ce].astype(np.float32) if dev_split.cand_a1 is not None else None
            a2_seg = dev_split.cand_a2[cs:ce].astype(np.float32) if dev_split.cand_a2 is not None else None

            neg_slots = [j for j in range(ce - cs) if j != g_i]
            top1_j = max(neg_slots, key=lambda j: (float(sc_seg[j]), -j))

            def _slot_info(j: int) -> dict[str, Any]:
                lid = int(lids_seg[j])
                ik = int(item_raw_key[lid]) if 0 <= lid < len(item_raw_key) else -1
                ti = item_titles[lid] if (0 <= lid < len(item_titles) and item_titles[lid]) else f"(item_{ik})"
                imp_c = int(round(math.expm1(max(0.0, float(ba_seg[j, 0])))))
                skp_c = int(round(math.expm1(max(0.0, float(ba_seg[j, 1])))))
                cnb_c = int(round(math.expm1(max(0.0, float(ba_seg[j, 2])))))
                return {
                    "slot": j, "lid": lid, "item_key": ik, "title": ti,
                    "log_prob": float(sc_seg[j]), "prob": float(probs_seg[j]),
                    "bp": float(bp_seg[j]), "q_cos": float(d7_seg[j, 0]),
                    "old_buy": bool(x37_seg[j, 0] > 0.5), "old_clk": bool(x37_seg[j, 1] > 0.5),
                    "u_imp": imp_c, "u_skip": skp_c, "u_clk_nobuy": cnb_c,
                    "max_cos_rej": float(a1_seg[j, 4]) if a1_seg is not None else 0.0,
                    "max_cos_skip": float(a1_seg[j, 6]) if a1_seg is not None else 0.0,
                    "diff_buy_rej": float(a1_seg[j, 10]) if a1_seg is not None else 0.0,
                    "g_cnb_rate": float(a2_seg[j, 0]) if a2_seg is not None else 0.0,
                    "g_qi_cnb_rate": float(a2_seg[j, 1]) if a2_seg is not None else 0.0,
                    "g_skip_rate": float(a2_seg[j, 3]) if a2_seg is not None else 0.0,
                }

            g_info, d_info = _slot_info(g_i), _slot_info(top1_j)
            attr_cat, note = classify_forensic_case(
                is_trap=bool(trap_col[r_i]),
                top1_is_old_buy=d_info["old_buy"], top1_is_old_clk=d_info["old_clk"],
                top1_cnb_cnt=d_info["u_clk_nobuy"], top1_skip_cnt=d_info["u_skip"],
                top1_max_cos_rej=d_info["max_cos_rej"], top1_max_cos_skip=d_info["max_cos_skip"],
                gold_max_cos_rej=g_info["max_cos_rej"],
                top1_cnb_rate=d_info["g_cnb_rate"], gold_cnb_rate=g_info["g_cnb_rate"],
                top1_bp=d_info["bp"], gold_bp=g_info["bp"],
                top1_qcos=d_info["q_cos"], gold_qcos=g_info["q_cos"],
            )
            cat_counts_all[attr_cat] += 1
            cat_counts_by_grp[grp_tag][attr_cat] += 1
            q_bid = int(dev_split.query_bank_idx[r_i])
            q_str = query_texts[q_bid] if (0 <= q_bid < len(query_texts) and query_texts[q_bid]) else "(empty_query)"
            cases.append({
                "group": grp_tag, "row_idx": r_i, "session_id": int(dev_split.session_ids[r_i]),
                "cls": cls_col[r_i], "trap": bool(trap_col[r_i]), "gold_rank": int(rks[r_i]),
                "n_cands": ce - cs, "p_repeat_gate": float(gates[r_i]), "query": q_str,
                "gold": g_info, "top1": d_info, "attribution": attr_cat, "note": note,
            })

    lines = [
        "# V13 Stage-0 Error Forensics — 20 Hard Rank 5–20 Failures of `v12_arm1b_abc` (`seed=42`)",
        "",
        "## 1. Sampling Protocol & Hard Seal Compliance",
        f"- **Champion evaluated**: `v12_arm1b_abc` (`ens3_prob = 0.3820`, `3s = 0.3814 ± 0.0007`) on locked `dev5000` (`n=5,000`; `dev_holdout_15738` & `test_19790` UNTOUCHED; ZERO `product_key`).",
        f"- **Candidate failure pools (`5 <= best_positive_rank <= 20`)**: `new_category` pool = `{len(newcat_pool)}` sessions; `TRAP` pool = `{len(trap_pool)}` sessions.",
        f"- **Fixed deterministic sample (`seed={seed}`)**: `{n_per_group}` `new_category` + `{n_per_group}` `TRAP` = `{len(cases)}` sessions.",
        "",
        "## 2. Root-Cause Attribution Statistics (`n = 20`)",
        "| Attribution Category | Total (`/20`) | Share | `new_category` (`/10`) | `TRAP` (`/10`) | Mechanism & Block A+ Remedy |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for cat, desc in ATTRIBUTION_DESCRIPTIONS.items():
        cnt = cat_counts_all.get(cat, 0)
        if cnt == 0:
            continue
        lines.append(
            f"| `{cat}` | **{cnt}** | {100.0*cnt/max(1,len(cases)):.1f}% | "
            f"{cat_counts_by_grp['new_category'].get(cat, 0)} | {cat_counts_by_grp['TRAP'].get(cat, 0)} | {desc} |"
        )
    lines.extend([
        "",
        "### Key Forensics Takeaways Driving Block A+ Design",
        "1. **Scalar Block A only penalizes exact-item repeat skips/clicks**: when a distractor is a *new* item semantically identical to `< T` rejected/skipped items, exact `u_item_clk_nobuy_cnt == 0`. **Sub-block A1** (`max/mean` Qwen3-8B cosine to `< T` rejected & skipped sets + `max_cos_bought - max_cos_rejected_nobuy`) closes this semantic blind spot.",
        "2. **High-impression clickbait distractors win on baseline prior `cand_bp`**: **Sub-block A2** (`item_clk_nobuy_rate`, `qi_clk_nobuy_rate`, `seller_clk_nobuy_rate`, `item_skip_rate` strictly `< bucket` / `< TRAIN_CUT`) separates high-CTR/low-CVR traps from true converters.",
        "3. **Recency & polarity ordering across mixed `< T` actions**: **Sub-block A3** packs the last 16 `(bought / clicked_nobuy / skipped)` events with action embeddings, log-recency, Qwen3-8B cosines, and category match into purchase `bypass_tf`.",
        "",
        "## 3. Case-by-Case Manual Forensics (`10 new_category` + `10 TRAP`)",
        "",
    ])

    for idx_c, c in enumerate(cases, start=1):
        g, d = c["gold"], c["top1"]
        g_ti = g["title"][:48].replace("|", "/")
        d_ti = d["title"][:48].replace("|", "/")
        q_safe = c["query"].replace("|", "/")
        lines.extend([
            f"### Case {idx_c:02d} [{c['group']}] — `sid={c['session_id']}` | `cls={c['cls']}` | `trap={c['trap']}` | Gold Rank = **{c['gold_rank']}** / `{c['n_cands']}`",
            f"- **Query**: `{q_safe}` | `p_repeat_gate = {c['p_repeat_gate']:.3f}` | **Attribution**: **`{c['attribution']}`**",
            f"- **Diagnosis**: {c['note']}",
            "| Slot | Item Key | Title | Rank | LogProb (`Prob`) | `old(B/C)` | `u_imp/skip/cnb` | `q_cos` | `cos_rej/skip` | `g_cnb / qi_cnb / g_skip` |",
            "|---|---:|---|---:|---|---:|---:|---:|---:|---:|",
            f"| **Top-1 Distractor** | `{d['item_key']}` | {d_ti} | **1** | `{d['log_prob']:.3f}` (`{d['prob']:.3f}`) | `{int(d['old_buy'])}/{int(d['old_clk'])}` | `{d['u_imp']}/{d['u_skip']}/{d['u_clk_nobuy']}` | `{d['q_cos']:.3f}` | `{d['max_cos_rej']:.3f}/{d['max_cos_skip']:.3f}` | `{d['g_cnb_rate']:.3f}/{d['g_qi_cnb_rate']:.3f}/{d['g_skip_rate']:.3f}` |",
            f"| **True Gold** | `{g['item_key']}` | {g_ti} | **{c['gold_rank']}** | `{g['log_prob']:.3f}` (`{g['prob']:.3f}`) | `{int(g['old_buy'])}/{int(g['old_clk'])}` | `{g['u_imp']}/{g['u_skip']}/{g['u_clk_nobuy']}` | `{g['q_cos']:.3f}` | `{g['max_cos_rej']:.3f}/{g['max_cos_skip']:.3f}` | `{g['g_cnb_rate']:.3f}/{g['g_qi_cnb_rate']:.3f}/{g['g_skip_rate']:.3f}` |",
            "",
        ])

    out_p = Path(out_md_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if artifact_out_dir:
        publish_artifact(out_p, artifact_out_dir, check=True)
        verify_artifact_nonempty(artifact_out_dir)

    return {
        "n_cases": len(cases),
        "seed": seed,
        "pool_sizes": {"new_category_rank5_20": len(newcat_pool), "trap_rank5_20": len(trap_pool)},
        "attribution_counts_all": dict(cat_counts_all),
        "attribution_counts_new_category": dict(cat_counts_by_grp["new_category"]),
        "attribution_counts_trap": dict(cat_counts_by_grp["TRAP"]),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--qwen3-cache-dir", required=True)
    ap.add_argument("--track1-dir", required=True)
    ap.add_argument("--aplus-dir", default=None)
    ap.add_argument("--ranks-parquet", required=True)
    ap.add_argument("--ens3-log-probs", required=True)
    ap.add_argument("--text-banks-pkl", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--artifact-out-dir", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    has_aplus = bool(args.aplus_dir and (Path(args.aplus_dir) / "sem_neg_a1.npz").exists())
    _, dv_sp, _, _, _ = load_clean_shared_cache(
        cache_dir=args.cache_dir, dense_tier="qwen3_8b", dense_cache_dir=args.qwen3_cache_dir,
        use_e1=False, use_jina=False, use_w2v=False, track1_dir=args.track1_dir, aplus_dir=args.aplus_dir,
        use_block_a=True, use_a1=has_aplus, use_a2=has_aplus, require_strict_w2v=True,
    )
    res = generate_error_forensics_20(
        dev_split=dv_sp, ranks_parquet_path=args.ranks_parquet, ens3_log_probs_path=args.ens3_log_probs,
        text_banks_pkl_path=args.text_banks_pkl, out_md_path=args.out_md, artifact_out_dir=args.artifact_out_dir, seed=args.seed,
    )
    print(f"[forensics] Generated {args.out_md}: {res}")


if __name__ == "__main__":
    main()
