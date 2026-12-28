"""Loaders for KuaiSearch build/v1.1, and a v1.1-schema synthetic fixture.

Real data lives on Unity Catalog Volume:
  $WHH_DATA_DIR/kuaisearch/build/v1.1/
(resolved from `$WHH_DATA_DIR`; see whh.config)
and is strictly read-only.
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .schema import DEV, ROW_TYPE_CLICK_ONLY, ROW_TYPE_PURCHASE, TEST, TRAIN

REQUIRED_V11_FILES = ("sessions.parquet", "labels.parquet")
LEGACY_REQUIRED_FILES = ("sessions.parquet", "labels.parquet", "history.parquet", "items.parquet")

SESSIONS_READ_COLS = [
    "session_id",
    "user_key",
    "time_index",
    "query",
    "candidates",
    "part",
    "in_memory",
]


@dataclass
class KuaiSearchData:
    sessions: pd.DataFrame
    labels: pd.DataFrame
    history: pd.DataFrame | None = None
    items: pd.DataFrame | None = None
    user_events: pd.DataFrame | None = None
    synthetic: bool = False


def real_data_available(data_dir: Path, require_sha256sums: bool = False) -> bool:
    data_dir = Path(data_dir)
    if require_sha256sums and not (data_dir / "SHA256SUMS").exists():
        return False
    has_core = all((data_dir / f).exists() for f in REQUIRED_V11_FILES)
    has_events = (data_dir / "user_events.parquet").exists() or (data_dir / "history.parquet").exists()
    return has_core and has_events


def verify_sha256sums(data_dir: Path, only_files: set[str] | None = None) -> None:
    data_dir = Path(data_dir)
    sums_path = data_dir / "SHA256SUMS"
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, _, name = line.partition("  ")
        name = name.strip() or line.split()[-1]
        if only_files is not None and name not in only_files:
            continue
        path = data_dir / name
        if not path.exists():
            raise FileNotFoundError(f"SHA256SUMS lists {name}, not found at {path}")
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                chunk = f.read(8 * 1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        actual = h.hexdigest()
        if actual != expected.strip():
            raise ValueError(f"sha256 mismatch for {name}: expected {expected}, got {actual}")


def load_real(
    data_dir: Path,
    load_history: bool = False,
    load_items: bool = False,
    require_sha256sums: bool = False,
) -> KuaiSearchData:
    """Loads KuaiSearch build/v1.1 tables from `data_dir`.

    By default loads `sessions.parquet` (projected to core columns),
    `labels.parquet`, and `user_events.parquet` (39 MB uncapped ground-truth
    click/purchase history) without materializing the 1.09 GB `items.parquet`
    table that TIFU-KNN never uses as features.
    """
    data_dir = Path(data_dir)
    if not real_data_available(data_dir, require_sha256sums=require_sha256sums):
        raise FileNotFoundError(
            f"Real KuaiSearch v1.1 build not found at {data_dir} "
            f"(need {REQUIRED_V11_FILES} + user_events.parquet or history.parquet)."
        )

    ue_path = data_dir / "user_events.parquet"
    hist_path = data_dir / "history.parquet"
    items_path = data_dir / "items.parquet"

    files_to_verify = {"sessions.parquet", "labels.parquet"}
    if ue_path.exists():
        files_to_verify.add("user_events.parquet")
    if (load_history or not ue_path.exists()) and hist_path.exists():
        files_to_verify.add("history.parquet")
    if load_items and items_path.exists():
        files_to_verify.add("items.parquet")

    if (data_dir / "SHA256SUMS").exists():
        verify_sha256sums(data_dir, only_files=files_to_verify if not require_sha256sums else None)

    sessions = pd.read_parquet(data_dir / "sessions.parquet", columns=SESSIONS_READ_COLS)
    labels = pd.read_parquet(data_dir / "labels.parquet")

    user_events = pd.read_parquet(ue_path) if ue_path.exists() else None
    history = pd.read_parquet(hist_path) if ((load_history or user_events is None) and hist_path.exists()) else None
    items = pd.read_parquet(items_path) if (load_items and items_path.exists()) else None

    return KuaiSearchData(
        sessions=sessions,
        labels=labels,
        history=history,
        items=items,
        user_events=user_events,
        synthetic=False,
    )


# --- Synthetic v1.1 fixture ------------------------------------------------

_TITLES = [
    "蓝牙耳机无线运动", "儿童保温杯304不锈钢", "男士休闲运动鞋夏季",
    "女士连衣裙夏季新款", "厨房置物架不锈钢", "手机壳硅胶防摔",
    "行车记录仪高清夜视", "宠物猫砂盆全封闭", "电动牙刷充电式",
    "办公椅人体工学", "户外帐篷双人露营", "空气净化器家用静音",
]
_CATEGORIES = [
    ("数码", "音频设备", "蓝牙耳机"),
    ("家居", "厨房用品", "保温杯"),
    ("服饰", "男鞋", "休闲鞋"),
    ("服饰", "女装", "连衣裙"),
    ("家居", "收纳用品", "置物架"),
    ("数码", "手机配件", "手机壳"),
]
_BRANDS = ["小米", "无品牌", "UNKNOWN", "安克", "其他", None]
_QUERIES = ["蓝牙耳机", "保温杯 儿童", "运动鞋 男", "连衣裙 夏季", "置物架 厨房", "手机壳"]


def generate_synthetic_fixture(
    seed: int = 20261221,
    n_users: int = 40,
    n_items: int = 60,
    n_sessions_per_user: int = 8,
    include_click_only: bool = False,
) -> KuaiSearchData:
    """Small synthetic fixture in the exact KuaiSearch build/v1.1 schema
    (6 target classes, multi-purchase sessions, user_events, optional
    click_only label rows) for local unit tests and `--smoke` checks."""
    rng = random.Random(seed)

    items_rows = []
    for i in range(n_items):
        cat = rng.choice(_CATEGORIES)
        brand = rng.choice(_BRANDS)
        cat_key = cat[2] if cat[2] and cat[2] != "UNKNOWN" else cat[1]
        items_rows.append(
            {
                "item_key": i,
                "product_key": i // 3,
                "title": rng.choice(_TITLES) + str(i),
                "category_l1": cat[0],
                "category_l2": cat[1],
                "category_l3": cat[2],
                "category_key": cat_key,
                "brand_name": brand,
                "brand_is_null": str(brand in (None, "无品牌", "UNKNOWN", "其他")),
                "seller_key": i % 7,
                "is_non_product": False,
            }
        )
    items_df = pd.DataFrame(items_rows)
    item_to_cat = {r["item_key"]: r["category_key"] for r in items_rows}

    sessions_rows, history_rows, labels_rows, user_events_rows = [], [], [], []
    session_counter = 1000
    time_index = 1_000_000

    expected_total_increment = n_users * n_sessions_per_user * 25
    train_cut = 1_000_000 + int(expected_total_increment * 0.6)
    dev_cut = 1_000_000 + int(expected_total_increment * 0.8)

    for u in range(n_users):
        user_key = f"u{u:04d}"
        user_history: list[dict] = []
        user_session_parts: list[str] = []
        for _ in range(n_sessions_per_user):
            time_index += rng.randint(1, 50)
            session_id = int(session_counter)
            session_counter += 1

            if time_index < train_cut:
                part = TRAIN
            elif time_index < dev_cut:
                part = DEV
            else:
                part = TEST

            n_cand = rng.choice([4, 10, 20, 26])
            candidates = rng.sample(range(n_items), min(n_cand, n_items))
            rng.shuffle(candidates)

            has_purchase = rng.random() < 0.65
            if has_purchase:
                n_pur = 2 if (len(candidates) >= 2 and rng.random() < 0.15) else 1
                purchased = rng.sample(candidates, n_pur)
            else:
                purchased = []
            n_clicks = rng.randint(0, 3)
            clicked = rng.sample(candidates, min(n_clicks, len(candidates)))

            query = rng.choice(_QUERIES)
            in_memory = True if part == TRAIN else (TRAIN in user_session_parts)
            user_session_parts.append(part)

            earlier = [h for h in user_history if h["time_index"] < time_index]
            earlier_200 = list(reversed(earlier[-200:]))
            purchased_before = {h["item_key"] for h in earlier_200 if h["type"] == "purchase"}
            clicked_before = {h["item_key"] for h in earlier_200 if h["type"] == "click"}
            purchased_cats = {item_to_cat[i] for i in purchased_before}
            clicked_cats = {item_to_cat[i] for i in clicked_before}
            has_any_history = len(earlier_200) > 0

            qcat = item_to_cat[candidates[0]]
            qcat_hist = (
                "purchased" if qcat in purchased_cats else ("clicked" if qcat in clicked_cats else "none")
            )

            sessions_rows.append(
                {
                    "session_id": session_id,
                    "user_key": user_key,
                    "time_index": time_index,
                    "query": query,
                    "candidates": candidates,
                    "clicked": clicked,
                    "purchased": purchased,
                    "part": part,
                    "release_split": "train" if part == TRAIN else "test",
                    "in_memory": in_memory,
                    "query_category": qcat,
                    "query_category_text": qcat,
                    "query_category_in_history": qcat_hist,
                }
            )

            if purchased or clicked:
                for rank, ev in enumerate(earlier_200):
                    history_rows.append(
                        {
                            "session_id": session_id,
                            "event_rank": rank,
                            "type": ev["type"],
                            "item_key": ev["item_key"],
                            "product_key": (
                                int(items_df.loc[ev["item_key"], "product_key"])
                                if ev["item_key"] is not None
                                else None
                            ),
                            "time_index": ev["time_index"],
                            "query": ev.get("query") if ev["type"] == "query" else None,
                        }
                    )

            if purchased:
                for p_item in purchased:
                    p_cat = item_to_cat[p_item]
                    if p_item in purchased_before:
                        target_class = "repurchase"
                    elif p_item in clicked_before:
                        target_class = "reclick"
                    elif p_cat in purchased_cats:
                        target_class = "new_in_bought_category"
                    elif p_cat in clicked_cats:
                        target_class = "new_in_clicked_category"
                    elif has_any_history:
                        target_class = "new_category"
                    else:
                        target_class = "no_history"
                    labels_rows.append(
                        {
                            "session_id": session_id,
                            "part": part,
                            "in_memory": in_memory,
                            "release_split": "train" if part == TRAIN else "test",
                            "row_type": ROW_TYPE_PURCHASE,
                            "purchase_item_key": p_item,
                            "purchase_product_key": int(items_df.loc[p_item, "product_key"]),
                            "candidate_index": candidates.index(p_item),
                            "n_candidates": len(candidates),
                            "target_class_item": target_class,
                            "target_class_product": target_class,
                            "clicked_item_keys": None,
                            "clicked_candidate_indices": None,
                            "has_purchase": True,
                            "has_click": len(clicked) > 0,
                            "query_category_in_history": qcat_hist,
                        }
                    )
            elif clicked and include_click_only:
                labels_rows.append(
                    {
                        "session_id": session_id,
                        "part": part,
                        "in_memory": in_memory,
                        "release_split": "train" if part == TRAIN else "test",
                        "row_type": ROW_TYPE_CLICK_ONLY,
                        "purchase_item_key": math.nan,
                        "purchase_product_key": math.nan,
                        "candidate_index": math.nan,
                        "n_candidates": len(candidates),
                        "target_class_item": None,
                        "target_class_product": None,
                        "clicked_item_keys": clicked,
                        "clicked_candidate_indices": [candidates.index(c) for c in clicked],
                        "has_purchase": False,
                        "has_click": True,
                        "query_category_in_history": qcat_hist,
                    }
                )

            for p_item in purchased:
                user_history.append({"type": "purchase", "item_key": p_item, "time_index": time_index})
                user_events_rows.append(
                    {
                        "user_key": user_key,
                        "session_id": session_id,
                        "time_index": time_index,
                        "part": part,
                        "type": "purchase",
                        "item_key": p_item,
                        "product_key": int(items_df.loc[p_item, "product_key"]),
                    }
                )
            for c_item in clicked:
                user_history.append({"type": "click", "item_key": c_item, "time_index": time_index})
                user_events_rows.append(
                    {
                        "user_key": user_key,
                        "session_id": session_id,
                        "time_index": time_index,
                        "part": part,
                        "type": "click",
                        "item_key": c_item,
                        "product_key": int(items_df.loc[c_item, "product_key"]),
                    }
                )
            user_history.append({"type": "query", "item_key": None, "time_index": time_index, "query": query})

    user_events_df = pd.DataFrame(user_events_rows)
    if len(user_events_df):
        user_events_df = user_events_df.sort_values(["user_key", "time_index"], kind="mergesort").reset_index(
            drop=True
        )

    return KuaiSearchData(
        sessions=pd.DataFrame(sessions_rows),
        labels=pd.DataFrame(labels_rows),
        history=pd.DataFrame(history_rows),
        items=items_df,
        user_events=user_events_df,
        synthetic=True,
    )
