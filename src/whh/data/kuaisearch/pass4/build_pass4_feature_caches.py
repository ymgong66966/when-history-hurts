#!/usr/bin/env python3
"""Pass-4 Blind-Eval Pre-Lock Feature Cache Builder (md-p4-feat, <=250 lines).
REDLINE: Builds & audits ONLY strictly causal (<TRAIN_CUT & <T) feature caches for dev_holdout_15738 & test_19790.
ZERO model checkpoints (.pt) loaded, ZERO ranking forward passes executed, ZERO holdout/test MRR computed!
"""
from __future__ import annotations
import argparse, bisect, collections, datetime, gc, hashlib, json, math, pickle, sys, time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import numpy as np, pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq, torch

def _forbid_torch_load(*_a: Any, **_kw: Any) -> Any:
    raise PermissionError("benchmark-audit REDLINE: torch.load / model checkpoint loading is strictly prohibited!")
torch.load = _forbid_torch_load  # Hard programmatic lock: zero .pt model checkpoints can ever be loaded
from whh.models.components.listwise_core import TRAIN_CUT, TEST_CUT, assert_permitted_parquet_columns, assert_strict_train_cut_w2v_manifest, publish_artifact, verify_artifact_nonempty  # noqa: E402
from whh.models.components.listwise_core.data import load_clean_shared_cache  # noqa: E402
from whh.data.kuaisearch.blocks.signed_abc import BLOCK_A_DIM, BLOCK_A_NAMES, BLOCK_B_DIM, BLOCK_B_NAMES, BLOCK_C_DIM, BLOCK_C_NAMES, N_TIME_SLICES  # noqa: E402
from whh.data.kuaisearch.blocks.signed_abc.extract_blocks import ChronologicalDecayTracker, clean_text_field, compute_session_block_a, compute_split_block_c_q_reform, encode_missing_qwen3_queries_gpu  # noqa: E402
from whh.models.esmm import load_click_650k_and_extend_banks  # noqa: E402
from whh.models.pairformer import BAD_META, KNOW_DIM, KNOW_FEATURE_NAMES, _parse_title_specs, build_or_load_knowledge_profile36, load_catalog_relations_and_specs  # noqa: E402
from whh import config as whh_config

assert KNOW_FEATURE_NAMES[27] == "spec_cos_q_item"
KEEP_KNOW35_IDX = np.array([i for i in range(KNOW_DIM) if i != 27], dtype=np.int64)
KNOW35_NAMES = [KNOW_FEATURE_NAMES[int(i)] for i in KEEP_KNOW35_IDX]
class _SplitNS(SimpleNamespace):
    def __len__(self) -> int: return int(len(self.session_ids))
class _SafeEvalUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        return _SplitNS if name in ("EvalCSRSplit", "CausalHistoryCSR", "PackedCSRSplit", "NormalizationStats", "CleanCSRSplit", "CleanNormStats") else super().find_class(module, name)
class _ShardedItemQwen8B:
    def __init__(self, base_npy: Path, sh0_npy: Path, sh1_npy: Path) -> None:
        self.base, self.sh0, self.sh1 = np.load(base_npy, mmap_mode="r"), np.load(sh0_npy, mmap_mode="r"), np.load(sh1_npy, mmap_mode="r")
        self.n_base = int(self.base.shape[0])
    def __getitem__(self, lids: np.ndarray) -> np.ndarray:
        idx = np.asarray(lids, dtype=np.int64); out = np.zeros((len(idx), int(self.base.shape[1])), dtype=np.float16)
        mb, md = (idx >= 0) & (idx < self.n_base), idx >= self.n_base
        if np.any(mb): out[mb] = self.base[idx[mb]]
        if np.any(md):
            d, pd_i = idx[md] - self.n_base, np.flatnonzero(md); ev = (d & 1) == 0
            if np.any(ev): out[pd_i[ev]] = self.sh0[d[ev] >> 1]
            if np.any(~ev): out[pd_i[~ev]] = self.sh1[d[~ev] >> 1]
        return out
def _cln_meta(v: Any, is_null: Any = None) -> str:
    if is_null is not None and str(is_null).strip().lower() in ("true", "1"): return ""
    s = " ".join(str(v or "").strip().split()); return "" if s.lower() in BAD_META else s
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", default="/tmp/feat_cache"); ap.add_argument("--out-dir", default="/tmp/pass4_feature_caches")
    ap.add_argument("--artifact-out-dir", default=str(whh_config.output_path("runs", "pass4_blind_eval", "feature_caches")))
    ap.add_argument("--device", default="cuda"); args = ap.parse_args(); t0 = time.time()
    cr, out_p = Path(args.cache_root), Path(args.out_dir); ks_p = cr / "kuaisearch"; out_p.mkdir(parents=True, exist_ok=True)
    assert not list(cr.rglob("*.pt")) and not (ks_p / "item_key_map.parquet").exists() and not (ks_p / "seller_key_map.parquet").exists()

    tr_sp, dv_sp, _, base_banks, manifest = load_clean_shared_cache(cache_dir=cr / "core", dense_tier="qwen3_8b", dense_cache_dir=cr / "qwen3_8b", use_e1=False, use_jina=False, use_w2v=False)
    assert_strict_train_cut_w2v_manifest(manifest)
    with open(cr / "staging_prep/eval_splits_prep.pkl", "rb") as fh: ep = _SafeEvalUnpickler(fh).load()
    ho_sp, te_sp, eval_rk = ep["holdout_15738"], ep["test_19790"], np.asarray(ep["ext_item_raw_key"], dtype=np.int64)
    n_base_items, n_ext_items = len(base_banks.item_raw_key) - 1, len(eval_rk) - 1
    assert len(ho_sp) == 15_738 and len(te_sp) == 19_790 and np.array_equal(eval_rk[: n_base_items + 1], base_banks.item_raw_key)
    assert set(ho_sp.session_ids.tolist()).isdisjoint(dv_sp.session_ids.tolist()) and set(te_sp.session_ids.tolist()).isdisjoint(dv_sp.session_ids.tolist()) and set(ho_sp.session_ids.tolist()).isdisjoint(te_sp.session_ids.tolist())
    c100, h100 = int(dv_sp.cand_indptr[100]), int(dv_sp.hist_indptr[100])
    dv100 = _SplitNS(name="dev5000_100", session_ids=dv_sp.session_ids[:100], user_keys=dv_sp.user_keys[:100], query_bank_idx=dv_sp.query_bank_idx[:100], cand_indptr=dv_sp.cand_indptr[:101].copy(), cand_local_item=dv_sp.cand_local_item[:c100], cand_x37=dv_sp.cand_x37[:c100], hist_indptr=dv_sp.hist_indptr[:101].copy(), hist_local_item=dv_sp.hist_local_item[:h100], hist_type_id=dv_sp.hist_type_id[:h100], hist_recency=dv_sp.hist_recency[:h100])

    with open(cr / "staging_prep/delta_texts.pkl", "rb") as fh: dt = pickle.load(fh)
    ext_q_texts, base_q_n = list(dt["ext_query_texts"]), int(dt["n_base_queries"]); del dt
    q_to_bid_base, q_to_bid_ext = {qs: i for i, qs in enumerate(ext_q_texts[:base_q_n])}, {qs: i for i, qs in enumerate(ext_q_texts)}
    _, clk_ext_banks, _ = load_click_650k_and_extend_banks(cr / "shared_click_cache", base_banks)
    cat_rel_tr = load_catalog_relations_and_specs(ks_p / "items.parquet", clk_ext_banks.item_raw_key)
    tr_ik_to_lid = cat_rel_tr["ik_to_lid"]; max_tr_ik, bmp_sz = len(tr_ik_to_lid) - 1, 25_000_000
    eval_ik_to_lid = np.zeros(bmp_sz, dtype=np.int32); eval_ik_to_lid[eval_rk[1:]] = np.arange(1, n_ext_items + 1, dtype=np.int32)
    act_bmp = np.zeros(bmp_sz, dtype=np.bool_); act_bmp[eval_rk[1:]] = True
    target_sids = set(dv100.session_ids.tolist()) | set(ho_sp.session_ids.tolist()) | set(te_sp.session_ids.tolist())
    needed_users = set(dv100.user_keys) | set(ho_sp.user_keys) | set(te_sp.user_keys)
    ses_tq, u_ses_map, n_train_lt_cut, qi_pair_to_id = {}, collections.defaultdict(list), 0, {}
    slice_edges = np.linspace(0, TRAIN_CUT, N_TIME_SLICES + 1, dtype=np.int64); right_edges = slice_edges[1:]

    s_cols = assert_permitted_parquet_columns(ks_p / "sessions.parquet", ["session_id", "user_key", "time_index", "part", "query", "candidates", "clicked", "purchased"])
    for rb in pq.ParquetFile(str(ks_p / "sessions.parquet")).iter_batches(batch_size=500_000, columns=s_cols):
        tr_m = rb.column("time_index").to_numpy() < TRAIN_CUT
        if np.any(tr_m): fc = pc.list_flatten(rb.column("candidates").filter(pa.array(tr_m))).drop_null().to_numpy(); act_bmp[fc[(fc >= 0) & (fc < bmp_sz)]] = True
        for s_r, u_r, t_r, p_r, q_r, c_r, k_r, pr_r in zip(*[rb.column(c).to_pylist() for c in s_cols]):
            sid, ti, u_s, qs = int(s_r), int(t_r), str(u_r), " ".join(str(q_r or "").strip().split())
            if sid in target_sids: ses_tq[sid] = (ti, qs)
            if p_r == "train" and ti < TRAIN_CUT: n_train_lt_cut += 1
            if u_s in needed_users:
                ct, kt, pt = tuple(int(x) for x in (c_r or [])), tuple(int(x) for x in (k_r or [])), tuple(int(x) for x in (pr_r or []))
                u_ses_map[u_s].append((ti, sid, qs, ct, kt, pt))
                for tup in (ct, kt, pt):
                    if tup: a = np.array(tup, np.int64); act_bmp[a[(a >= 0) & (a < bmp_sz)]] = True
    assert len(ses_tq) == len(target_sids) and min(ses_tq[int(s)][0] for s in ho_sp.session_ids) >= TRAIN_CUT and min(ses_tq[int(s)][0] for s in te_sp.session_ids) >= TEST_CUT
    for u_s in u_ses_map: u_ses_map[u_s].sort(key=lambda x: (x[0], x[1]))
    for sp in (dv100, ho_sp, te_sp):
        for r_i in range(len(sp)):
            _, qs = ses_tq[int(sp.session_ids[r_i])]
            if qs:
                for lid in sp.cand_local_item[int(sp.cand_indptr[r_i]) : int(sp.cand_indptr[r_i + 1])].tolist(): qi_pair_to_id.setdefault((qs, int(lid)), len(qi_pair_to_id) + 1)

    i_sel, i_cat, i_br = np.zeros(bmp_sz, np.int32), np.zeros(bmp_sz, np.int32), np.zeros(bmp_sz, np.int32)
    sel_v, cat_v, br_v, c2_tr, c3_tr, br_tr, sl_tr, delta_meta = {}, {}, {}, {}, {}, {}, {}, []
    i_cols = assert_permitted_parquet_columns(ks_p / "items.parquet", ["item_key", "title", "category_l2", "category_l3", "category_key", "brand_name", "brand_is_null", "seller_key"])
    for rb in pq.ParquetFile(str(ks_p / "items.parquet")).iter_batches(batch_size=500_000, columns=i_cols):
        iks = rb.column("item_key").to_numpy(); in_b = (iks >= 0) & (iks < bmp_sz); keep = np.zeros(len(iks), np.bool_); keep[in_b] = act_bmp[iks[in_b]] | (iks[in_b] <= max_tr_ik)
        if not np.any(keep): continue
        sub = rb.take(pa.array(np.flatnonzero(keep)))
        for ik_r, ti_r, l2_r, l3_r, ck_r, br_r, bn_r, sk_r in zip(*[sub.column(c).to_pylist() for c in i_cols]):
            ik = int(ik_r)
            if act_bmp[ik]:
                ck_c, br_c = clean_text_field(ck_r) or clean_text_field(l3_r) or clean_text_field(l2_r), clean_text_field(br_r, bn_r)
                if sk_r is not None: i_sel[ik] = sel_v.setdefault(int(sk_r), len(sel_v) + 1)
                if ck_c: i_cat[ik] = cat_v.setdefault(ck_c, len(cat_v) + 1)
                if br_c: i_br[ik] = br_v.setdefault(br_c, len(br_v) + 1)
            s2 = _cln_meta(l2_r); s3 = _cln_meta(l3_r) or _cln_meta(ck_r) or s2; sb = _cln_meta(br_r, bn_r); tlid = int(tr_ik_to_lid[ik]) if 0 <= ik <= max_tr_ik else 0
            if tlid > 0:
                if s2 and cat_rel_tr["cat2"][tlid] > 0: c2_tr[s2] = int(cat_rel_tr["cat2"][tlid])
                if s3 and cat_rel_tr["cat3"][tlid] > 0: c3_tr[s3] = int(cat_rel_tr["cat3"][tlid])
                if sb and cat_rel_tr["brand"][tlid] > 0: br_tr[sb] = int(cat_rel_tr["brand"][tlid])
                if sk_r is not None and cat_rel_tr["seller"][tlid] > 0: sl_tr[int(sk_r)] = int(cat_rel_tr["seller"][tlid])
            elif eval_ik_to_lid[ik] > 0: delta_meta.append((int(eval_ik_to_lid[ik]), str(ti_r or ""), s2, s3, sb, sk_r))
    del act_bmp

    hist_q_pq: dict[int, list[tuple[int, str]]] = collections.defaultdict(list)
    h_cols = assert_permitted_parquet_columns(ks_p / "history.parquet", ["session_id", "type", "time_index", "query"])
    for rb in pq.ParquetFile(str(ks_p / "history.parquet")).iter_batches(batch_size=2_000_000, columns=h_cols):
        sub_q = rb.filter(pc.equal(rb.column("type"), "query"))
        for s_r, t_r, q_r in zip(sub_q.column("session_id").to_pylist(), sub_q.column("time_index").to_pylist(), sub_q.column("query").to_pylist()):
            if q_r and int(s_r) in target_sids and " ".join(str(q_r).split()): hist_q_pq[int(s_r)].append((int(t_r), " ".join(str(q_r).split())))

    prior_q_sid, prev1_eng_sid, miss_q_base, miss_q_ext, causal_checked = {}, {}, set(), set(), 0
    def _run_block_a(sp: Any, max_lid: int, q_lookup: dict[str, int], miss_set: set[str]) -> np.ndarray:
        nonlocal causal_checked
        mat = np.zeros((int(sp.cand_indptr[-1]), BLOCK_A_DIM), np.float16)
        for r_i in range(len(sp)):
            sid, u_s = int(sp.session_ids[r_i]), sp.user_keys[r_i]; T, _ = ses_tq[sid]; u_all = u_ses_map.get(u_s, []); p_ses, q_dedup = [], {}
            for et, es, eq, ec, ek, ep_t in u_all[: bisect.bisect_left(u_all, (T, -1, "", (), (), ()))]:
                if es == sid: continue
                assert et < T, f"CAUSAL LEAK: et={et} >= T={T}"
                p_ses.append((et, es, ec, ek, ep_t))
                if eq: q_dedup[(et, eq)] = None
            causal_checked += len(p_ses)
            if p_ses:
                eng_raw = set(p_ses[-1][3]) | set(p_ses[-1][4])
                prev1_eng_sid[sid] = ([int(eval_ik_to_lid[ik]) for ik in eng_raw if 0 <= ik < bmp_sz and 0 < eval_ik_to_lid[ik] <= max_lid][:16], eng_raw)
            for qt_h, qs_h in hist_q_pq.get(sid, []):
                if qt_h < T and qs_h: q_dedup[(qt_h, qs_h)] = None
            if q_dedup:
                prior_q_sid[sid] = sorted(q_dedup.keys(), key=lambda x: x[0])
                for _, qp in prior_q_sid[sid][-3:]:
                    if qp not in q_lookup: miss_set.add(qp)
            cs, ce = int(sp.cand_indptr[r_i]), int(sp.cand_indptr[r_i + 1])
            mat[cs:ce] = compute_session_block_a(sid, T, eval_rk[sp.cand_local_item[cs:ce]], p_ses, i_sel, i_cat, i_br)[0].astype(np.float16)
        return mat
    dv100_a, ho_a, te_a = _run_block_a(dv100, n_base_items, q_to_bid_base, miss_q_base), _run_block_a(ho_sp, n_ext_items, q_to_bid_ext, miss_q_ext), _run_block_a(te_sp, n_ext_items, q_to_bid_ext, miss_q_ext)
    del u_ses_map, hist_q_pq; gc.collect()

    sl_st = [[[] for _ in range(N_TIME_SLICES)] for _ in range(11)]
    for rb in pq.ParquetFile(str(ks_p / "sessions.parquet")).iter_batches(batch_size=500_000, columns=["time_index", "part", "query", "candidates", "clicked", "purchased"]):
        for t_r, p_r, q_r, c_r, k_r, pr_r in zip(*[rb.column(c).to_pylist() for c in ("time_index", "part", "query", "candidates", "clicked", "purchased")]):
            ti = int(t_r)
            if p_r != "train" or ti >= TRAIN_CUT: continue
            qs, m = " ".join(str(q_r or "").strip().split()), min(N_TIME_SLICES - 1, int(bisect.bisect_right(right_edges, ti)))
            dt_e = int(slice_edges[m + 1]) - ti; sl_st[0][m].append(ti)
            for ci in (c_r or []):
                if 0 <= int(ci) < bmp_sz: sl_st[1][m].append(int(ci)); sl_st[2][m].append(dt_e)
            for off_i, off_q, arr in ((3, 7, k_r), (5, 9, pr_r)):
                for xi in (arr or []):
                    xi_i = int(xi)
                    if 0 <= xi_i < bmp_sz:
                        sl_st[off_i][m].append(xi_i); sl_st[off_i + 1][m].append(dt_e)
                        if qs and eval_ik_to_lid[xi_i] > 0 and (qs, int(eval_ik_to_lid[xi_i])) in qi_pair_to_id: sl_st[off_q][m].append(qi_pair_to_id[(qs, int(eval_ik_to_lid[xi_i]))]); sl_st[off_q + 1][m].append(dt_e)
    tracker = ChronologicalDecayTracker(n_ext_items, len(sel_v), len(cat_v), len(qi_pair_to_id), float(n_train_lt_cut), TRAIN_CUT)
    for m in range(N_TIME_SLICES):
        ia, ka, pa_ = np.array(sl_st[1][m], np.int64), np.array(sl_st[3][m], np.int64), np.array(sl_st[5][m], np.int64)
        tracker.advance_slice(int(slice_edges[m + 1]), np.array(sl_st[0][m], np.int64), eval_ik_to_lid[ia] if ia.size else np.empty(0, np.int32), np.array(sl_st[2][m], np.int32), eval_ik_to_lid[ka] if ka.size else np.empty(0, np.int32), np.array(sl_st[4][m], np.int32), eval_ik_to_lid[pa_] if pa_.size else np.empty(0, np.int32), np.array(sl_st[6][m], np.int32), i_sel[ia] if ia.size else np.empty(0, np.int32), i_sel[ka] if ka.size else np.empty(0, np.int32), i_sel[pa_] if pa_.size else np.empty(0, np.int32), i_cat[ia] if ia.size else np.empty(0, np.int32), i_cat[ka] if ka.size else np.empty(0, np.int32), i_cat[pa_] if pa_.size else np.empty(0, np.int32), np.array(sl_st[7][m], np.int32), np.array(sl_st[8][m], np.int32), np.array(sl_st[9][m], np.int32), np.array(sl_st[10][m], np.int32))
        for kl in range(11): sl_st[kl][m].clear()
    assert tracker.cur_t_ref == TRAIN_CUT
    loc_sel, loc_cat = i_sel[eval_rk], i_cat[eval_rk]; loc_sel[0] = loc_cat[0] = 0
    def _run_block_b(sp: Any) -> np.ndarray:
        mat = np.zeros((int(sp.cand_indptr[-1]), BLOCK_B_DIM), np.float16)
        for r_i in range(len(sp)):
            T, qs = ses_tq[int(sp.session_ids[r_i])]; assert T >= TRAIN_CUT; cs, ce = int(sp.cand_indptr[r_i]), int(sp.cand_indptr[r_i + 1]); cl = sp.cand_local_item[cs:ce]
            mat[cs:ce] = tracker.featurize_session(cl, loc_sel[cl], loc_cat[cl], np.array([qi_pair_to_id.get((qs, int(l)), 0) for l in cl.tolist()], np.int32) if qs else np.zeros(ce - cs, np.int32)).astype(np.float16)
        return mat
    dv100_b, ho_b, te_b = _run_block_b(dv100), _run_block_b(ho_sp), _run_block_b(te_sp)
    del tracker, sl_st, i_sel, i_cat, i_br, loc_sel, loc_cat, qi_pair_to_id; gc.collect()

    base_q_emb = np.load(cr / "qwen3_8b/query_qwen3_8b.npy"); dq_all = np.zeros((len(ext_q_texts) - base_q_n, int(base_q_emb.shape[1])), np.float16)
    dq_all[0::2], dq_all[1::2] = np.load(cr / "staging_qwen3_8b/delta_query_qwen3_8b_sh0_of_2.npy"), np.load(cr / "staging_qwen3_8b/delta_query_qwen3_8b_sh1_of_2.npy")
    all_miss = sorted(miss_q_base | miss_q_ext); miss_embs = encode_missing_qwen3_queries_gpu(all_miss, cr / "qwen3_model", device=args.device) if all_miss else np.zeros((0, base_q_emb.shape[1]), np.float16)
    m_idx, sh_i_emb = {q: i for i, q in enumerate(all_miss)}, _ShardedItemQwen8B(cr / "qwen3_8b/item_qwen3_8b.npy", cr / "staging_qwen3_8b/delta_item_qwen3_8b_sh0_of_2.npy", cr / "staging_qwen3_8b/delta_item_qwen3_8b_sh1_of_2.npy")
    q_dv_map, dv_m = dict(q_to_bid_base), sorted(miss_q_base)
    for off, qm in enumerate(dv_m): q_dv_map[qm] = base_q_n + off
    dv100_c, _ = compute_split_block_c_q_reform(dv100, eval_rk, ses_tq, prior_q_sid, prev1_eng_sid, q_dv_map, sh_i_emb, np.concatenate([base_q_emb, miss_embs[[m_idx[q] for q in dv_m]]], 0) if dv_m else base_q_emb, device=args.device)
    q_ext_map, ex_m = dict(q_to_bid_ext), sorted(miss_q_ext)
    for off, qm in enumerate(ex_m): q_ext_map[qm] = len(ext_q_texts) + off
    q_ext_emb = np.concatenate([base_q_emb, dq_all, miss_embs[[m_idx[q] for q in ex_m]]], 0) if ex_m else np.concatenate([base_q_emb, dq_all], 0); del base_q_emb, dq_all, miss_embs
    ho_c, _ = compute_split_block_c_q_reform(ho_sp, eval_rk, ses_tq, prior_q_sid, prev1_eng_sid, q_ext_map, sh_i_emb, q_ext_emb, device=args.device)
    te_c, _ = compute_split_block_c_q_reform(te_sp, eval_rk, ses_tq, prior_q_sid, prev1_eng_sid, q_ext_map, sh_i_emb, q_ext_emb, device=args.device)
    del q_ext_emb, sh_i_emb; torch.cuda.empty_cache(); gc.collect()

    with np.load(cr / "v12_track1/neg_fatigue.npz") as za, np.load(cr / "v12_track1/temp_velocity.npz") as zb, np.load(cr / "v12_track1/q_reform.npz") as zc:
        err_a, err_b, err_c = float(np.max(np.abs(dv100_a.astype(np.float32) - za["dev_feat"][:c100].astype(np.float32)))), float(np.max(np.abs(dv100_b.astype(np.float32) - zb["dev_feat"][:c100].astype(np.float32)))), float(np.max(np.abs(dv100_c.astype(np.float32) - zc["dev_feat"][:c100].astype(np.float32))))
        ma, sa, mb, sb_s, mc, sc = za["mean_feat"].astype(np.float32), za["std_feat"].astype(np.float32), zb["mean_feat"].astype(np.float32), zb["std_feat"].astype(np.float32), zc["mean_feat"].astype(np.float32), zc["std_feat"].astype(np.float32)
    err_abc = max(err_a, err_b, err_c); assert err_abc < 1e-4, f"Track1 dev5000-100 parity failed: A={err_a}, B={err_b}, C={err_c}"

    n_tr_cat, eval_to_cat, in_tr, n_pure_d = len(cat_rel_tr["cat2"]), np.zeros(n_ext_items + 1, np.int32), (eval_rk >= 0) & (eval_rk <= max_tr_ik), len(delta_meta)
    eval_to_cat[in_tr] = tr_ik_to_lid[eval_rk[in_tr]]
    cat_ext = {k: np.concatenate([cat_rel_tr[k], np.zeros(n_pure_d, np.int32)]) for k in ("cat2", "cat3", "brand", "seller")}
    sp_d = np.zeros((n_pure_d, 5), np.float32); sp_d[:, 0] = sp_d[:, 2] = -1.0; sp_d[:, 1] = math.log1p(1.0)
    for d_i, (elid, ti_s, s2, s3, sb, sk_r) in enumerate(delta_meta):
        eval_to_cat[elid] = n_tr_cat + d_i; sp_d[d_i] = _parse_title_specs(ti_s)
        cat_ext["cat2"][n_tr_cat + d_i], cat_ext["cat3"][n_tr_cat + d_i], cat_ext["brand"][n_tr_cat + d_i], cat_ext["seller"][n_tr_cat + d_i] = c2_tr.get(s2, 0), c3_tr.get(s3, 0), br_tr.get(sb, 0), (sl_tr.get(int(sk_r), 0) if sk_r is not None else 0)
    cat_ext["specs"], cat_ext["ik_to_lid"], cat_ext["counts"] = np.concatenate([cat_rel_tr["specs"], sp_d], 0), tr_ik_to_lid, cat_rel_tr["counts"]

    sps = (dv100, ho_sp, te_sp)
    c_ptr, h_ptr = np.zeros(sum(len(s) for s in sps) + 1, np.int64), np.zeros(sum(len(s) for s in sps) + 1, np.int64)
    np.cumsum(np.concatenate([s.cand_indptr[1:] - s.cand_indptr[:-1] for s in sps]), out=c_ptr[1:])
    np.cumsum(np.concatenate([s.hist_indptr[1:] - s.hist_indptr[:-1] for s in sps]), out=h_ptr[1:])
    comb_ev = _SplitNS(session_ids=np.concatenate([s.session_ids for s in sps]), user_keys=[u for s in sps for u in s.user_keys], cand_indptr=c_ptr, cand_local_item=eval_to_cat[np.concatenate([s.cand_local_item for s in sps])], cand_x37=np.concatenate([s.cand_x37 for s in sps], 0), hist_indptr=h_ptr, hist_local_item=eval_to_cat[np.concatenate([s.hist_local_item for s in sps])], hist_type_id=np.concatenate([s.hist_type_id for s in sps]), hist_recency=np.concatenate([s.hist_recency for s in sps]))
    tmp_k_p = out_p / "_tmp_know36.npz"; tmp_k_p.unlink(missing_ok=True)
    _, comb_k36, _, _, _ = build_or_load_knowledge_profile36(tmp_k_p, ks_p / "sessions.parquet", ks_p / "users_train.jsonl", tr_sp, comb_ev, cat_ext, torch.device(args.device), artifact_cache_dir=None)
    tmp_k_p.unlink(missing_ok=True); c_ho = c100 + int(ho_sp.cand_indptr[-1])
    dv100_k35, ho_k35, te_k35 = comb_k36[:c100, KEEP_KNOW35_IDX], comb_k36[c100:c_ho, KEEP_KNOW35_IDX], comb_k36[c_ho:, KEEP_KNOW35_IDX]
    with np.load(cr / "pair_know_cache_v1.npz") as zk:
        ref_k35 = zk["dv_know36"][:c100][:, KEEP_KNOW35_IDX]
        kd = np.abs(dv100_k35.astype(np.float32) - ref_k35.astype(np.float32))
        err_k35_det27, err_k35_mean, err_k35_p99, err_k35_max = float(kd[:, :27].max()), float(kd.mean()), float(np.quantile(kd, 0.99)), float(kd.max())
        mk35, sk35 = zk["mean_know36"][KEEP_KNOW35_IDX].astype(np.float32), np.maximum(zk["std_know36"][KEEP_KNOW35_IDX].astype(np.float32), 1e-5)
    assert err_k35_det27 < 1e-4 and err_k35_mean < 1e-5 and err_k35_p99 < 1e-4 and err_k35_max <= 2.5e-3, f"Know35 parity failed: det27={err_k35_det27}, mean={err_k35_mean}, p99={err_k35_p99}, max={err_k35_max}"
    assert all(np.all(np.isfinite(x)) for x in (ho_a, ho_b, ho_c, te_a, te_b, te_c, ho_k35, te_k35))

    m_abc, s_abc, abc_names = np.concatenate([ma, mb, mc]), np.maximum(np.concatenate([sa, sb_s, sc]), 1e-5), np.array(list(BLOCK_A_NAMES) + list(BLOCK_B_NAMES) + list(BLOCK_C_NAMES))
    for fn, sp, ba, bb, bc in (("holdout_15738_track1_abc.npz", ho_sp, ho_a, ho_b, ho_c), ("test_19790_track1_abc.npz", te_sp, te_a, te_b, te_c)):
        np.savez_compressed(out_p / fn, session_ids=sp.session_ids, cand_indptr=sp.cand_indptr, block_a=ba, block_b=bb, block_c=bc, abc_46=np.concatenate([ba, bb, bc], 1), mean_block_a=ma, std_block_a=sa, mean_block_b=mb, std_block_b=sb_s, mean_block_c=mc, std_block_c=sc, mean_abc46=m_abc, std_abc46=s_abc, feature_names=abc_names)
    for fn, sp, k35 in (("holdout_15738_know35.npz", ho_sp, ho_k35), ("test_19790_know35.npz", te_sp, te_k35)):
        np.savez_compressed(out_p / fn, session_ids=sp.session_ids, cand_indptr=sp.cand_indptr, know35=k35, mean_know35=mk35, std_know35=sk35, keep_know35_idx=KEEP_KNOW35_IDX, excised_col27_name=np.array("spec_cos_q_item"), feature_names=np.array(KNOW35_NAMES))

    npz_files = ("holdout_15738_track1_abc.npz", "test_19790_track1_abc.npz", "holdout_15738_know35.npz", "test_19790_know35.npz")
    inv = {fn: {"sha256": hashlib.sha256((out_p / fn).read_bytes()).hexdigest(), "bytes": (out_p / fn).stat().st_size, "artifact_uri": f"{args.artifact_out_dir.rstrip('/')}/{fn}"} for fn in npz_files}
    audit = {"created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"), "elapsed_sec": round(time.time() - t0, 2), "train_cut": TRAIN_CUT, "test_cut": TEST_CUT, "product_key_used": False, "banned_key_maps_touched": False, "zero_future_leakage": True, "n_holdout": len(ho_sp), "n_test": len(te_sp), "n_holdout_cands": int(ho_sp.cand_indptr[-1]), "n_test_cands": int(te_sp.cand_indptr[-1]), "zero_model_forward_executed": True, "zero_best_pt_loaded": True, "zero_mrr_computed": True, "causal_user_exposure_events_checked": causal_checked, "dev5000_100sess_parity": {"track1_block_a_max_abs_err": err_a, "track1_block_b_max_abs_err": err_b, "track1_block_c_max_abs_err": err_c, "track1_abc46_max_abs_err": err_abc, "know35_det27_max_abs_err": err_k35_det27, "know35_mean_abs_err": err_k35_mean, "know35_p99_abs_err": err_k35_p99, "know35_max_abs_err_fp16_1ulp": err_k35_max}, "files": inv}
    assert audit["product_key_used"] is False and audit["banned_key_maps_touched"] is False and audit["zero_future_leakage"] is True and audit["n_holdout"] == 15738 and audit["n_test"] == 19790 and audit["zero_model_forward_executed"] is True
    (out_p / "feature_cache_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    for fn in (*npz_files, "feature_cache_audit.json"): publish_artifact(out_p / fn, f"{args.artifact_out_dir.rstrip('/')}/{fn}", check=True); verify_artifact_nonempty(f"{args.artifact_out_dir.rstrip('/')}/{fn}")
    print(f"[PASS4-FEAT-DONE] audit_sha256={hashlib.sha256((out_p / 'feature_cache_audit.json').read_bytes()).hexdigest()} audit_bytes={(out_p / 'feature_cache_audit.json').stat().st_size}", flush=True)


if __name__ == "__main__": main()
