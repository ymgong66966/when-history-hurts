"""Block E (`user_demo.npz`, 18 cand dims + 12 sess dims): Untouched `users_train.jsonl` & `< bucket` Stratified Priors."""
from __future__ import annotations

import collections
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import BLOCK_E_CAND_DIM, BLOCK_E_SESS_DIM
from .data_cache import CleanCSRSplit, compute_train_matrix_zscore
from .paths import assert_feature_names_clean, user_id_to_user_key

BLOCK_E_FEATURE_NAMES: tuple[str, ...] = (
    "gender_item_cvr",
    "gender_item_ctr",
    "gender_cat_cvr",
    "gender_seller_cvr",
    "gender_item_lift",
    "gender_cat_lift",
    "gender_brand_lift",
    "age_item_cvr",
    "age_cat_cvr",
    "age_item_lift",
    "age_cat_lift",
    "gender_age_cat_cvr",
    "gender_age_item_lift",
    "province_cat_cvr",
    "province_cat_lift",
    "province_seller_lift",
    "gender_lift_z",
    "demo_joint_lift_z",
)
assert len(BLOCK_E_FEATURE_NAMES) == BLOCK_E_CAND_DIM
assert_feature_names_clean(BLOCK_E_FEATURE_NAMES)

UNK_TOKENS = frozenset({"", "unknown", "unk", "null", "none", "-", "未知", "保密", "不详"})
N_GENDER = 3  # 0=UNK, 1=F, 2=M
N_AGE = 8     # 0=UNK, 1..7=age buckets
N_GA = N_GENDER * N_AGE  # 24
N_PROV = 40   # 0=UNK, 1..39=top provinces


def _clean_demo_str(val: Any) -> str:
    s = " ".join(str(val or "").strip().split())
    return "UNK" if s.lower() in UNK_TOKENS else s


def _norm_gender(val: Any) -> tuple[str, int]:
    s = _clean_demo_str(val).upper()
    if s in ("F", "FEMALE", "女", "2"):
        return "F", 1
    if s in ("M", "MALE", "男", "1"):
        return "M", 2
    return "UNK", 0


def load_users_demographics_jsonl(
    users_jsonl_path: str | Path,
) -> tuple[dict[str, tuple[int, int, int, str, str, str]], dict[str, Any]]:
    """Streams `users_train.jsonl`, hashes `user_id -> user_key` via `ks-v1:` SHA256[:16], & discards raw `user_id`."""
    t0 = time.time()
    raw_rows: list[tuple[str, str, int, str, str, str, str]] = []
    age_cnt: collections.Counter[str] = collections.Counter()
    prov_cnt: collections.Counter[str] = collections.Counter()
    gender_cnt: collections.Counter[str] = collections.Counter()
    country_cnt: collections.Counter[str] = collections.Counter()

    with open(users_jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            uid = d.pop("user_id")
            uk = user_id_to_user_key(uid)
            del uid
            assert "user_id" not in d
            g_str, g_id = _norm_gender(d.get("gender"))
            a_str = _clean_demo_str(d.get("age_bucket"))
            c_str = _clean_demo_str(d.get("fre_country"))
            p_str = _clean_demo_str(d.get("fre_province"))
            ct_str = _clean_demo_str(d.get("fre_city"))
            gender_cnt[g_str] += 1
            if a_str != "UNK":
                age_cnt[a_str] += 1
            if p_str != "UNK":
                prov_cnt[p_str] += 1
            country_cnt[c_str] += 1
            raw_rows.append((uk, g_str, g_id, a_str, p_str, ct_str, c_str))

    top_ages = [a for a, _ in sorted(age_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[: N_AGE - 1]]
    top_ages_sorted = sorted(top_ages)
    age_to_id = {a: idx for idx, a in enumerate(top_ages_sorted, start=1)}

    top_provs = [p for p, _ in sorted(prov_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[: N_PROV - 1]]
    prov_to_id = {p: idx for idx, p in enumerate(top_provs, start=1)}

    # user_map[user_key] = (gender_id, age_id, prov_id, gender_str, age_str, prov_str)
    user_map: dict[str, tuple[int, int, int, str, str, str]] = {}
    for uk, g_str, g_id, a_str, p_str, ct_str, _ in raw_rows:
        assert isinstance(uk, str) and len(uk) == 16
        a_id = age_to_id.get(a_str, 0)
        p_id = prov_to_id.get(p_str, 0)
        loc_disp = f"{p_str}/{ct_str}" if ct_str != "UNK" else p_str
        user_map[uk] = (g_id, a_id, p_id, g_str, a_str, loc_disp)

    meta = {
        "n_raw_users_loaded": len(user_map),
        "gender_distribution_raw": dict(gender_cnt),
        "age_bucket_vocab": {"UNK": 0, **age_to_id},
        "age_distribution_raw": dict(age_cnt.most_common(15)),
        "top_provinces_raw": dict(prov_cnt.most_common(20)),
        "top_countries_raw": dict(country_cnt.most_common(5)),
        "raw_user_id_retained": False,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return user_map, meta


def build_sess_demo12_array(
    user_keys: list[str],
    user_map: dict[str, tuple[int, int, int, str, str, str]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Builds `[N_sess, 12]` compact demographic array (`gender` 3d + `age` 8d + `has_profile` 1d) & index vectors."""
    n = len(user_keys)
    sess_demo = np.zeros((n, BLOCK_E_SESS_DIM), dtype=np.float32)
    g_arr = np.zeros(n, dtype=np.int32)
    a_arr = np.zeros(n, dtype=np.int32)
    p_arr = np.zeros(n, dtype=np.int32)
    for i, uk in enumerate(user_keys):
        rec = user_map.get(uk)
        if rec is not None:
            gi, ai, pi, _, _, _ = rec
            g_arr[i] = gi
            a_arr[i] = ai
            p_arr[i] = pi
            sess_demo[i, gi] = 1.0
            sess_demo[i, N_GENDER + ai] = 1.0
            sess_demo[i, N_GENDER + N_AGE] = 1.0
        else:
            sess_demo[i, 0] = 1.0
            sess_demo[i, N_GENDER] = 1.0
    return sess_demo, g_arr, a_arr, p_arr


class DemographicPriorAccumulator:
    """Strictly causal `< bucket` dense float32 counter bank for hierarchical Empirical-Bayes CVR/CTR & Bayes lifts."""

    def __init__(self, n_items: int, n_cats: int, n_sellers: int, n_brands: int) -> None:
        self.item_g_imp = np.zeros((n_items, N_GENDER), dtype=np.float32)
        self.item_g_clk = np.zeros((n_items, N_GENDER), dtype=np.float32)
        self.item_g_pur = np.zeros((n_items, N_GENDER), dtype=np.float32)

        self.item_a_imp = np.zeros((n_items, N_AGE), dtype=np.float32)
        self.item_a_pur = np.zeros((n_items, N_AGE), dtype=np.float32)
        self.item_a_wt = np.zeros((n_items, N_AGE), dtype=np.float32)

        self.item_ga_wt = np.zeros((n_items, N_GA), dtype=np.float32)

        self.cat_g_imp = np.zeros((n_cats, N_GENDER), dtype=np.float32)
        self.cat_g_pur = np.zeros((n_cats, N_GENDER), dtype=np.float32)
        self.cat_g_wt = np.zeros((n_cats, N_GENDER), dtype=np.float32)

        self.cat_a_imp = np.zeros((n_cats, N_AGE), dtype=np.float32)
        self.cat_a_pur = np.zeros((n_cats, N_AGE), dtype=np.float32)
        self.cat_a_wt = np.zeros((n_cats, N_AGE), dtype=np.float32)

        self.cat_ga_imp = np.zeros((n_cats, N_GA), dtype=np.float32)
        self.cat_ga_pur = np.zeros((n_cats, N_GA), dtype=np.float32)
        self.cat_ga_wt = np.zeros((n_cats, N_GA), dtype=np.float32)

        self.cat_p_imp = np.zeros((n_cats, N_PROV), dtype=np.float32)
        self.cat_p_pur = np.zeros((n_cats, N_PROV), dtype=np.float32)
        self.cat_p_wt = np.zeros((n_cats, N_PROV), dtype=np.float32)

        self.sel_g_imp = np.zeros((n_sellers, N_GENDER), dtype=np.float32)
        self.sel_g_pur = np.zeros((n_sellers, N_GENDER), dtype=np.float32)
        self.sel_g_wt = np.zeros((n_sellers, N_GENDER), dtype=np.float32)

        self.sel_p_wt = np.zeros((n_sellers, N_PROV), dtype=np.float32)
        self.brand_g_wt = np.zeros((n_brands, N_GENDER), dtype=np.float32)

        self.tot_imp = 0.0
        self.tot_clk = 0.0
        self.tot_pur = 0.0
        self.g_wt_tot = np.zeros(N_GENDER, dtype=np.float64)
        self.a_wt_tot = np.zeros(N_AGE, dtype=np.float64)
        self.ga_wt_tot = np.zeros(N_GA, dtype=np.float64)
        self.p_wt_tot = np.zeros(N_PROV, dtype=np.float64)

    def add_bucket_events(
        self,
        imp_items: np.ndarray,
        imp_g: np.ndarray,
        imp_a: np.ndarray,
        imp_p: np.ndarray,
        clk_items: np.ndarray,
        clk_g: np.ndarray,
        clk_a: np.ndarray,
        clk_p: np.ndarray,
        pur_items: np.ndarray,
        pur_g: np.ndarray,
        pur_a: np.ndarray,
        pur_p: np.ndarray,
        item_to_cat: np.ndarray,
        item_to_sel: np.ndarray,
        item_to_brand: np.ndarray,
    ) -> None:
        """Vectorized C-level `np.add.at` accumulation of one chronological `< TRAIN_CUT` bucket."""
        if len(imp_items) > 0:
            imp_ga = imp_g * N_AGE + imp_a
            imp_cat = item_to_cat[imp_items]
            imp_sel = item_to_sel[imp_items]
            np.add.at(self.item_g_imp, (imp_items, imp_g), 1.0)
            np.add.at(self.item_a_imp, (imp_items, imp_a), 1.0)
            np.add.at(self.cat_g_imp, (imp_cat, imp_g), 1.0)
            np.add.at(self.cat_a_imp, (imp_cat, imp_a), 1.0)
            np.add.at(self.cat_ga_imp, (imp_cat, imp_ga), 1.0)
            np.add.at(self.cat_p_imp, (imp_cat, imp_p), 1.0)
            np.add.at(self.sel_g_imp, (imp_sel, imp_g), 1.0)
            self.tot_imp += float(len(imp_items))

        if len(clk_items) > 0:
            clk_ga = clk_g * N_AGE + clk_a
            clk_cat = item_to_cat[clk_items]
            clk_sel = item_to_sel[clk_items]
            clk_br = item_to_brand[clk_items]
            np.add.at(self.item_g_clk, (clk_items, clk_g), 1.0)
            np.add.at(self.item_a_wt, (clk_items, clk_a), 1.0)
            np.add.at(self.item_ga_wt, (clk_items, clk_ga), 1.0)
            np.add.at(self.cat_g_wt, (clk_cat, clk_g), 1.0)
            np.add.at(self.cat_a_wt, (clk_cat, clk_a), 1.0)
            np.add.at(self.cat_ga_wt, (clk_cat, clk_ga), 1.0)
            np.add.at(self.cat_p_wt, (clk_cat, clk_p), 1.0)
            np.add.at(self.sel_g_wt, (clk_sel, clk_g), 1.0)
            np.add.at(self.sel_p_wt, (clk_sel, clk_p), 1.0)
            np.add.at(self.brand_g_wt, (clk_br, clk_g), 1.0)
            np.add.at(self.g_wt_tot, clk_g, 1.0)
            np.add.at(self.a_wt_tot, clk_a, 1.0)
            np.add.at(self.ga_wt_tot, clk_ga, 1.0)
            np.add.at(self.p_wt_tot, clk_p, 1.0)
            self.tot_clk += float(len(clk_items))

        if len(pur_items) > 0:
            pur_ga = pur_g * N_AGE + pur_a
            pur_cat = item_to_cat[pur_items]
            pur_sel = item_to_sel[pur_items]
            pur_br = item_to_brand[pur_items]
            np.add.at(self.item_g_pur, (pur_items, pur_g), 1.0)
            np.add.at(self.item_a_pur, (pur_items, pur_a), 1.0)
            np.add.at(self.item_a_wt, (pur_items, pur_a), 3.0)
            np.add.at(self.item_ga_wt, (pur_items, pur_ga), 3.0)
            np.add.at(self.cat_g_pur, (pur_cat, pur_g), 1.0)
            np.add.at(self.cat_g_wt, (pur_cat, pur_g), 3.0)
            np.add.at(self.cat_a_pur, (pur_cat, pur_a), 1.0)
            np.add.at(self.cat_a_wt, (pur_cat, pur_a), 3.0)
            np.add.at(self.cat_ga_pur, (pur_cat, pur_ga), 1.0)
            np.add.at(self.cat_ga_wt, (pur_cat, pur_ga), 3.0)
            np.add.at(self.cat_p_pur, (pur_cat, pur_p), 1.0)
            np.add.at(self.cat_p_wt, (pur_cat, pur_p), 3.0)
            np.add.at(self.sel_g_pur, (pur_sel, pur_g), 1.0)
            np.add.at(self.sel_g_wt, (pur_sel, pur_g), 3.0)
            np.add.at(self.sel_p_wt, (pur_sel, pur_p), 3.0)
            np.add.at(self.brand_g_wt, (pur_br, pur_g), 3.0)
            np.add.at(self.g_wt_tot, pur_g, 3.0)
            np.add.at(self.a_wt_tot, pur_a, 3.0)
            np.add.at(self.ga_wt_tot, pur_ga, 3.0)
            np.add.at(self.p_wt_tot, pur_p, 3.0)
            self.tot_pur += float(len(pur_items))

    @staticmethod
    def _bayes_lift(mat: np.ndarray, entity_ids: np.ndarray, demo_ids: np.ndarray, p_demo: np.ndarray, tau: float) -> np.ndarray:
        """Exact Bayes-identity Dirichlet-smoothed log-lift: `log(((w(e, d) + tau*P(d)) / (w(e, .) + tau)) / P(d))`."""
        tot_e = mat.sum(axis=1)[entity_ids]
        w_ed = mat[entity_ids, demo_ids]
        pd = np.maximum(p_demo[demo_ids], 1e-5)
        post = (w_ed + tau * pd) / np.maximum(tot_e + tau, 1e-5)
        lift = np.log(np.maximum(post / pd, 1e-4))
        # Zero lift when entity_id == 0 (missing/null brand or unmapped) or demo_id == 0 (UNK demographic)
        valid = (entity_ids > 0) & (demo_ids > 0)
        return np.where(valid, lift, 0.0).astype(np.float32)

    @staticmethod
    def _hier_rate(
        num_mat: np.ndarray,
        den_mat: np.ndarray,
        entity_ids: np.ndarray,
        demo_ids: np.ndarray,
        global_rate: float,
        m_global: float,
        tau_demo: float,
        scale: float,
    ) -> np.ndarray:
        """Hierarchical Beta-Binomial smoothed rate `log1p(scale * P(event | imp, entity, demo))`."""
        e_num = num_mat.sum(axis=1)[entity_ids]
        e_den = den_mat.sum(axis=1)[entity_ids]
        p_entity = (e_num + m_global * global_rate) / np.maximum(e_den + m_global, 1e-5)
        d_num = num_mat[entity_ids, demo_ids]
        d_den = den_mat[entity_ids, demo_ids]
        rate = np.where(
            demo_ids > 0,
            (d_num + tau_demo * p_entity) / np.maximum(d_den + tau_demo, 1e-5),
            p_entity,
        )
        return np.log1p(scale * np.maximum(rate, 0.0)).astype(np.float32)

    def score_split_rows(
        self,
        split: CleanCSRSplit,
        row_indices: np.ndarray,
        sess_g: np.ndarray,
        sess_a: np.ndarray,
        sess_p: np.ndarray,
        orig_local_to_item: np.ndarray,
        item_to_cat: np.ndarray,
        item_to_sel: np.ndarray,
        item_to_brand: np.ndarray,
        out_mat: np.ndarray,
    ) -> None:
        """Vectorized scoring of all candidates across `row_indices` in `split`."""
        if len(row_indices) == 0:
            return

        base_cvr = float(self.tot_pur / max(1.0, self.tot_imp))
        base_ctr = float(self.tot_clk / max(1.0, self.tot_imp))
        p_g = (self.g_wt_tot + 1.0) / max(1.0, float(self.g_wt_tot.sum() + N_GENDER))
        p_a = (self.a_wt_tot + 1.0) / max(1.0, float(self.a_wt_tot.sum() + N_AGE))
        p_ga = (self.ga_wt_tot + 1.0) / max(1.0, float(self.ga_wt_tot.sum() + N_GA))
        p_p = (self.p_wt_tot + 1.0) / max(1.0, float(self.p_wt_tot.sum() + N_PROV))

        # Flatten candidate indices & broadcast session demo IDs for 100% vectorized scoring
        seg_slices: list[tuple[int, int]] = []
        c_lids_parts: list[np.ndarray] = []
        g_parts: list[np.ndarray] = []
        a_parts: list[np.ndarray] = []
        p_parts: list[np.ndarray] = []

        for r in row_indices.tolist():
            cs, ce = int(split.cand_indptr[r]), int(split.cand_indptr[r + 1])
            cl = ce - cs
            seg_slices.append((cs, ce))
            c_lids_parts.append(split.cand_local_item[cs:ce])
            g_parts.append(np.full(cl, sess_g[r], dtype=np.int32))
            a_parts.append(np.full(cl, sess_a[r], dtype=np.int32))
            p_parts.append(np.full(cl, sess_p[r], dtype=np.int32))

        flat_lids = np.concatenate(c_lids_parts, axis=0)
        flat_items = orig_local_to_item[flat_lids]
        flat_cats = item_to_cat[flat_items]
        flat_sels = item_to_sel[flat_items]
        flat_brs = item_to_brand[flat_items]

        fg = np.concatenate(g_parts, axis=0)
        fa = np.concatenate(a_parts, axis=0)
        fp = np.concatenate(p_parts, axis=0)
        fga = np.where((fg > 0) & (fa > 0), fg * N_AGE + fa, 0)

        item_g_wt = self.item_g_clk + 3.0 * self.item_g_pur
        feats = np.zeros((len(flat_items), BLOCK_E_CAND_DIM), dtype=np.float32)

        feats[:, 0] = self._hier_rate(self.item_g_pur, self.item_g_imp, flat_items, fg, base_cvr, 30.0, 15.0, 100.0)
        feats[:, 1] = self._hier_rate(self.item_g_clk, self.item_g_imp, flat_items, fg, base_ctr, 20.0, 12.0, 20.0)
        feats[:, 2] = self._hier_rate(self.cat_g_pur, self.cat_g_imp, flat_cats, fg, base_cvr, 60.0, 30.0, 100.0)
        feats[:, 3] = self._hier_rate(self.sel_g_pur, self.sel_g_imp, flat_sels, fg, base_cvr, 40.0, 20.0, 100.0)

        feats[:, 4] = self._bayes_lift(item_g_wt, flat_items, fg, p_g, tau=6.0)
        feats[:, 5] = self._bayes_lift(self.cat_g_wt, flat_cats, fg, p_g, tau=15.0)
        feats[:, 6] = self._bayes_lift(self.brand_g_wt, flat_brs, fg, p_g, tau=10.0)

        feats[:, 7] = self._hier_rate(self.item_a_pur, self.item_a_imp, flat_items, fa, base_cvr, 30.0, 18.0, 100.0)
        feats[:, 8] = self._hier_rate(self.cat_a_pur, self.cat_a_imp, flat_cats, fa, base_cvr, 60.0, 35.0, 100.0)
        feats[:, 9] = self._bayes_lift(self.item_a_wt, flat_items, fa, p_a, tau=8.0)
        feats[:, 10] = self._bayes_lift(self.cat_a_wt, flat_cats, fa, p_a, tau=20.0)

        feats[:, 11] = self._hier_rate(self.cat_ga_pur, self.cat_ga_imp, flat_cats, fga, base_cvr, 60.0, 35.0, 100.0)
        ga_item_l = self._bayes_lift(self.item_ga_wt, flat_items, fga, p_ga, tau=10.0)
        ga_cat_l = self._bayes_lift(self.cat_ga_wt, flat_cats, fga, p_ga, tau=25.0)
        feats[:, 12] = ga_item_l + 0.5 * ga_cat_l

        feats[:, 13] = self._hier_rate(self.cat_p_pur, self.cat_p_imp, flat_cats, fp, base_cvr, 60.0, 40.0, 100.0)
        feats[:, 14] = self._bayes_lift(self.cat_p_wt, flat_cats, fp, p_p, tau=30.0)
        feats[:, 15] = self._bayes_lift(self.sel_p_wt, flat_sels, fp, p_p, tau=20.0)

        g_tot_l = feats[:, 4] + 0.7 * feats[:, 5] + 0.35 * feats[:, 6]
        joint_l = g_tot_l + 0.6 * (feats[:, 9] + 0.7 * feats[:, 10]) + 0.5 * feats[:, 12] + 0.35 * feats[:, 14] + 0.25 * feats[:, 15]

        cursor = 0
        for cs, ce in seg_slices:
            cl = ce - cs
            seg = feats[cursor : cursor + cl]
            gl_s = g_tot_l[cursor : cursor + cl]
            jl_s = joint_l[cursor : cursor + cl]
            if cl > 1 and float(gl_s.std()) > 1e-6:
                seg[:, 16] = (gl_s - float(gl_s.mean())) / float(gl_s.std())
            if cl > 1 and float(jl_s.std()) > 1e-6:
                seg[:, 17] = (jl_s - float(jl_s.mean())) / float(jl_s.std())
            out_mat[cs:ce] = seg.astype(np.float16)
            cursor += cl


def save_block_e_npz(
    path: str,
    train_split: CleanCSRSplit,
    dev_split: CleanCSRSplit,
    train_demo: np.ndarray,
    dev_demo: np.ndarray,
    train_sess_demo: np.ndarray,
    dev_sess_demo: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = compute_train_matrix_zscore(train_demo)
    np.savez_compressed(
        path,
        train_session_ids=train_split.session_ids,
        dev_session_ids=dev_split.session_ids,
        train_demo=train_demo.astype(np.float16),
        dev_demo=dev_demo.astype(np.float16),
        train_sess_demo=train_sess_demo.astype(np.float16),
        dev_sess_demo=dev_sess_demo.astype(np.float16),
        mean=mu,
        std=sd,
        feature_names=np.array(BLOCK_E_FEATURE_NAMES),
    )
    return mu, sd
