"""Listwise core: click-pretrained shared trunk, logit-space gated head, losses, metrics, OOF.

The shared machinery every KuaiSearch arm is built on. `models.py` holds the trunk and the
logit-space gated head, `forward.py` the forward pass and the gate math of Section 5.1, `loss.py`
the single-global-softmax NLL plus the wrongful-displacement penalty and the Repeat Teacher Anchor,
and `metrics.py` the per-track copy of the canonical `first_positive_rank` evaluator.

Hard Protocol & Integrity Locks:
  1. HARD SEAL LOCK: Train strictly on `time_index < TRAIN_CUT = 1,546,477` (`part == 'train'`).
     Evaluate & select strictly on locked `dev5000` (`n = 5,000`, canonical `mem+pop == 0.3424`, `pop+bm25 == 0.3197`).
     ZERO touch of `dev_holdout_15738`, `test_19790` (`time_index >= 1,738,470`), or `product_key`.
  2. ZERO access to `item_key_map.parquet` or `seller_key_map.parquet`.
"""
from __future__ import annotations

import datetime
import subprocess
from pathlib import Path
from typing import Any, Sequence
from whh import config as whh_config

TRAIN_CUT = 1_546_477
TEST_CUT = 1_738_470
WARMUP_CUT = 296_285

ARTIFACT_ROOT_URI = str(whh_config.output_dir())
ARTIFACT_STEP1_CACHE_URI = f"{ARTIFACT_ROOT_URI}/runs/moe_w2v_id_e5/shared_cache"
ARTIFACT_STEP2_SUPP_URI = f"{ARTIFACT_ROOT_URI}/runs/moe_trap_e123/shared_supplement"
ARTIFACT_JQ_ROOT_URI = f"{ARTIFACT_ROOT_URI}/runs/jina_qwen3_ladder"
ARTIFACT_MT_ROOT_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_boost_multitask"
ARTIFACT_CLICK_CACHE_URI = f"{ARTIFACT_MT_ROOT_URI}/shared_click_cache"
ARTIFACT_TRACK1_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_v12_signals/track1"
ARTIFACT_TRACK2_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_v12_signals/track2"
ARTIFACT_CHAMP_URI = f"{ARTIFACT_ROOT_URI}/runs/rl_v12_champion"

BLOCK_A_NAMES: tuple[str, ...] = (
    "u_item_imp_cnt", "u_item_skip_cnt", "u_item_clk_nobuy_cnt", "u_item_skip_rate",
    "u_item_clk_nobuy_rate", "u_item_last_imp_gap", "u_item_last_skip_gap", "u_item_consec_skips",
    "u_seller_imp_cnt", "u_seller_skip_rate", "u_cat_imp_cnt", "u_cat_skip_rate",
    "u_brand_skip_rate", "u_session_skip_fatigue_z", "u_session_clknobuy_fatigue_z", "u_item_net_fatigue",
)
BLOCK_B_NAMES: tuple[str, ...] = (
    "item_pur_short", "item_clk_short", "item_cvr_short", "item_ctr_short",
    "item_pur_med", "item_pur_long", "item_pur_velocity", "item_pur_accel",
    "item_pur_med_vel", "item_clk_velocity", "item_imp_velocity", "qi_pur_short",
    "qi_velocity", "seller_pur_short", "seller_velocity", "cat_velocity",
    "item_pur_short_sess_z", "item_pur_velocity_sess_z",
)
BLOCK_C_NAMES: tuple[str, ...] = (
    "has_prev_q", "is_same_query_prev1", "char_bigram_jaccard", "q_reform_time_gap",
    "cos_q_prev1_cand", "delta_q_cos", "delta_q_cos_sess_z", "delta_q_vs_old",
    "q_drift", "max_prev_q_cos", "same_session_chain_len", "prev1_clicked_overlap",
)
BLOCK_D_NAMES: tuple[str, ...] = (
    "behav_cos_q_cand", "behav_cos_q_cand_z", "behav_cos_vs_old_max", "behav_cos_q_exact_cand",
    "behav_max_cos_bought", "behav_mean_cos_bought", "behav_max_cos_clicked", "behav_mean_cos_clicked",
    "behav_hist_cos_z", "behav_pool_cos", "behav_item_deg", "behav_item_deg_z",
    "behav_2hop_buy_pmi", "behav_2hop_all_pmi", "behav_2hop_pmi_z", "behav_direct_q_item_pmi",
)
BLOCK_E_NAMES: tuple[str, ...] = (
    "gender_item_cvr", "gender_item_ctr", "gender_cat_cvr", "gender_seller_cvr",
    "gender_item_lift", "gender_cat_lift", "gender_brand_lift", "age_item_cvr",
    "age_cat_cvr", "age_item_lift", "age_cat_lift", "gender_age_cat_cvr",
    "gender_age_item_lift", "province_cat_cvr", "province_cat_lift", "province_seller_lift",
    "gender_lift_z", "demo_joint_lift_z",
)

BLOCK_A_DIM = len(BLOCK_A_NAMES)  # 16
BLOCK_B_DIM = len(BLOCK_B_NAMES)  # 18
BLOCK_C_DIM = len(BLOCK_C_NAMES)  # 12
BLOCK_D_DIM = len(BLOCK_D_NAMES)  # 16
BLOCK_E_DIM = len(BLOCK_E_NAMES)  # 18
SESS_DEMO_DIM = 12

BANNED_FILENAMES = frozenset({"item_key_map.parquet", "seller_key_map.parquet"})
BANNED_PARQUET_COLUMNS = frozenset(
    {"product_key", "purchase_product_key", "target_class_product", "raw_item_id", "raw_seller_id"}
)
CST_TZ = datetime.timezone(datetime.timedelta(hours=-6), name="CST")


def format_cst_eta(remaining_seconds: float, now_utc: datetime.datetime | None = None) -> str:
    base = now_utc if now_utc is not None else datetime.datetime.now(datetime.timezone.utc)
    if base.tzinfo is None:
        base = base.replace(tzinfo=datetime.timezone.utc)
    eta = base.astimezone(CST_TZ) + datetime.timedelta(seconds=max(0.0, float(remaining_seconds)))
    return eta.strftime("%Y-%m-%d %H:%M:%S CST")


def publish_artifact(local_path: str | Path, artifact_uri: str | None, check: bool = True, profile: str | None = None) -> None:
    whh_config.publish_artifact(local_path, artifact_uri, check=check)


def verify_artifact_nonempty(artifact_uri: str, profile: str | None = None) -> int:
    return whh_config.verify_artifact_nonempty(artifact_uri)


def assert_not_banned_file(path: str | Path) -> Path:
    p = Path(path)
    if p.name in BANNED_FILENAMES:
        raise PermissionError(f"Prohibited access to banned key-map file: {p}")
    return p


def assert_permitted_parquet_columns(path: str | Path, columns: Sequence[str] | None) -> list[str]:
    assert_not_banned_file(path)
    if columns is None:
        raise PermissionError(f"Wildcard Parquet read (columns=None) is prohibited on {path}")
    col_list = [str(c) for c in columns]
    forbidden = BANNED_PARQUET_COLUMNS.intersection(col_list)
    if forbidden:
        raise PermissionError(f"Prohibited column(s) {sorted(forbidden)} requested from {path}")
    for c in col_list:
        if "product_key" in c.lower():
            raise PermissionError(f"product_key-derived column {c!r} requested from {path}")
    return col_list


def is_strict_train_cut_w2v_manifest(manifest: dict[str, Any]) -> bool:
    if manifest.get("strict_train_cut_w2v") is True:
        return True
    if isinstance(manifest.get("w2v_128d_audit"), dict) and manifest["w2v_128d_audit"].get("strict_train_cut_w2v") is True:
        return True
    if isinstance(manifest.get("hard_locks"), dict) and manifest["hard_locks"].get("strict_train_cut_w2v") is True:
        return True
    return False


def assert_strict_train_cut_w2v_manifest(manifest: dict[str, Any]) -> None:
    if not is_strict_train_cut_w2v_manifest(manifest):
        raise RuntimeError(
            "W2V compliance lock failed: `strict_train_cut_w2v == true` not found in cache_manifest.json! "
            f"Got keys={sorted(manifest.keys())}"
        )
