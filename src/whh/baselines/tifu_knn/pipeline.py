"""End-to-end TIFU-KNN evaluation pipelines:
  1. `v1.1` session-level 4D-ruler protocol (`build_v11_eval_sessions`,
     `select_best_config_on_dev`, `evaluate_frozen_config_on_sessions`),
     enforcing 19,790 distinct purchase test sessions, multi-purchase positive
     union, 6 target classes + TRAP (n=3503), strict `< T` zero-leakage
     causality, dev-only hyperparameter selection with hard TEST lock, 1,000x
     user_key-clustered bootstrap 95% CIs, and per-session `ranks.parquet`
     exports.
  2. Legacy pair-level runner (`run`, `bootstrap_report`,
     `decoy_diagnostic_report`) retained for backward compatibility with
     existing synthetic tests.
"""
from __future__ import annotations

import bisect
import math
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import KuaiSearchData
from .metrics import (
    HEADLINE_V11_FIELDS,
    METRIC_FIELDS,
    PairedRow,
    PairMetrics,
    UserMetricRow,
    cluster_bootstrap_by_user,
    mean_metrics,
    pair_metrics_from_block,
    paired_bootstrap_by_user,
    paired_scalar_bootstrap_by_user,
    session_metrics_from_scores,
    uniform_random_expected,
)
from .popularity import build_train_purchase_counts, popularity_ranks
from .schema import (
    ALL_SLICE,
    BOOTSTRAP_SEED,
    DEV,
    EXPECTED_TEST_CLASS_COUNTS,
    EXPECTED_TEST_PURCHASE_SESSIONS,
    EXPECTED_TEST_TRAP_SESSIONS,
    N_BOOTSTRAP,
    REPORT_SLICES,
    ROW_TYPE_PURCHASE,
    SEED,
    TARGET_CLASS_PRIORITY,
    TARGET_CLASSES,
    TEST,
    TEST_CUTOFF,
    TRAIN,
    TRAIN_CUTOFF,
    TRAP_SLICE,
)
from .ties import deterministic_ranked_candidates, multi_positive_tie_expectations, ranks_with_expected_ties
from .tifu_knn import (
     DEFAULT_DEV_ALPHA_GRID,
    DEFAULT_DEV_K_GRID,
    DEFAULT_DEV_M_GRID,
    DEFAULT_DEV_RB_GRID,
    DEFAULT_DEV_RG_GRID,
    PRESETS,
    CausalTifuEngine,
    KnnIndex,
    PurchaseBasket,
    TifuKnnConfig,
    build_user_vectors,
    score_candidates,
)

POPULARITY_ARM = "popularity"
RANDOM_ARM = "random"


def _is_nan(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def filter_purchase_labels(labels_df: pd.DataFrame) -> pd.DataFrame:
    """Filters `labels.parquet` strictly to `row_type == "purchase"` (or
    `has_purchase == True` on legacy fixtures without `row_type`), dropping all
    `click_only` rows and hard-asserting no null/NaN `purchase_item_key` survives."""
    df = labels_df
    if "row_type" in df.columns:
        df = df[df["row_type"] == ROW_TYPE_PURCHASE]
    elif "has_purchase" in df.columns:
        df = df[df["has_purchase"] == True]  # noqa: E712
    else:
        df = df[df["purchase_item_key"].notna()]

    if df["purchase_item_key"].isna().any():
        raise AssertionError("NaN purchase_item_key survived purchase row filter")
    if "has_purchase" in df.columns and not bool(df["has_purchase"].all()):
        raise AssertionError("has_purchase == False row survived purchase row filter")
    return df


# --- Legacy pair-level runner (kept for backward compatibility) -------------


@dataclass
class PairResult:
    session_id: object
    user_key: object
    part: str
    in_memory: bool
    target_class: str
    n_candidates: int
    metrics_by_arm: dict[str, PairMetrics] = field(default_factory=dict)
    final_blocks_by_arm: dict[str, dict] = field(default_factory=dict)
    candidates: list = field(default_factory=list)
    purchase_item: object = None
    query: str = ""
    gold_is_historical: bool = False
    has_historical_decoy: bool = False


@dataclass
class RunResult:
    pair_results: list
    synthetic: bool
    presets: tuple[TifuKnnConfig, ...]


def _train_purchase_rows(data: KuaiSearchData) -> list[dict]:
    session_by_id = {row["session_id"]: row for row in data.sessions.to_dict("records")}
    pur_labels = filter_purchase_labels(data.labels)
    return [
        {
            "user_key": session_by_id[r["session_id"]]["user_key"],
            "item_key": int(r["purchase_item_key"]) if isinstance(r["purchase_item_key"], (int, float, np.integer)) else r["purchase_item_key"],
            "time_index": int(session_by_id[r["session_id"]]["time_index"]),
            "session_id": r["session_id"],
        }
        for r in pur_labels.to_dict("records")
        if r["part"] == TRAIN and r["session_id"] in session_by_id
    ]


def _history_events_for_session(history_df: pd.DataFrame | None, session_id) -> list[dict]:
    if history_df is None or len(history_df) == 0:
        return []
    sub = history_df[history_df["session_id"] == session_id]
    return sub.to_dict("records")


def run(data: KuaiSearchData, presets: tuple[TifuKnnConfig, ...] = PRESETS) -> RunResult:
    train_rows = _train_purchase_rows(data)
    train_purchase_counts = build_train_purchase_counts(train_rows)

    user_vectors_by_preset: dict[str, dict] = {}
    knn_index_by_preset: dict[str, KnnIndex] = {}
    for cfg in presets:
        vecs = build_user_vectors(train_rows, cfg)
        user_vectors_by_preset[cfg.name] = vecs
        knn_index_by_preset[cfg.name] = KnnIndex(vecs)

    session_by_id = {row["session_id"]: row for row in data.sessions.to_dict("records")}
    pur_labels = filter_purchase_labels(data.labels)

    pair_results = []
    for row in pur_labels.to_dict("records"):
        session = session_by_id[row["session_id"]]
        candidates = list(session["candidates"])
        purchase_item = (
            int(row["purchase_item_key"])
            if isinstance(row["purchase_item_key"], (int, float, np.integer))
            else row["purchase_item_key"]
        )
        n_candidates = len(candidates)
        user_key = session["user_key"]

        blocks_by_arm: dict[str, dict] = {}
        blocks_by_arm[POPULARITY_ARM] = popularity_ranks(candidates, train_purchase_counts)
        for cfg in presets:
            scores = score_candidates(
                user_key, candidates, user_vectors_by_preset[cfg.name], knn_index_by_preset[cfg.name], cfg
            )
            blocks_by_arm[cfg.name] = ranks_with_expected_ties(candidates, [scores[c] for c in candidates])

        metrics_by_arm = {
            arm_name: pair_metrics_from_block(blocks[purchase_item], n_candidates)
            for arm_name, blocks in blocks_by_arm.items()
        }
        metrics_by_arm[RANDOM_ARM] = uniform_random_expected(n_candidates)

        history_events = _history_events_for_session(data.history, row["session_id"])
        historical_items = {
            ev["item_key"]
            for ev in history_events
            if ev.get("type") in ("click", "purchase") and not _is_nan(ev.get("item_key"))
        }
        gold_is_historical = purchase_item in historical_items
        has_historical_decoy = any(c != purchase_item and c in historical_items for c in candidates)

        pair_results.append(
            PairResult(
                session_id=row["session_id"],
                user_key=user_key,
                part=row["part"],
                in_memory=bool(row["in_memory"]),
                target_class=row["target_class_item"],
                n_candidates=n_candidates,
                metrics_by_arm=metrics_by_arm,
                final_blocks_by_arm=blocks_by_arm,
                candidates=candidates,
                purchase_item=purchase_item,
                query=session["query"] or "",
                gold_is_historical=gold_is_historical,
                has_historical_decoy=has_historical_decoy,
            )
        )

    return RunResult(pair_results=pair_results, synthetic=data.synthetic, presets=presets)


def bootstrap_report(
    run_result: RunResult,
    arm_name: str,
    base_name: str = POPULARITY_ARM,
    part: str = TEST,
    in_memory: bool | None = None,
    target_class: str | None = None,
) -> dict:
    rows = [
        r
        for r in run_result.pair_results
        if r.part == part
        and (in_memory is None or r.in_memory == in_memory)
        and (target_class is None or r.target_class == target_class)
    ]
    paired = [
        PairedRow(user_key=r.user_key, arm_a=r.metrics_by_arm[arm_name], arm_b=r.metrics_by_arm[base_name])
        for r in rows
        if arm_name in r.metrics_by_arm and base_name in r.metrics_by_arm
    ]
    result = paired_bootstrap_by_user(paired)
    result["_synthetic"] = run_result.synthetic
    result["_n_pairs"] = len(paired)
    return result


def decoy_diagnostic_report(
    run_result: RunResult,
    arm_name: str,
    base_name: str = POPULARITY_ARM,
    part: str = TEST,
) -> dict:
    rows = [
        r
        for r in run_result.pair_results
        if r.part == part and r.has_historical_decoy and not r.gold_is_historical
    ]
    paired = [
        PairedRow(user_key=r.user_key, arm_a=r.metrics_by_arm[arm_name], arm_b=r.metrics_by_arm[base_name])
        for r in rows
        if arm_name in r.metrics_by_arm and base_name in r.metrics_by_arm
    ]
    diff = paired_bootstrap_by_user(paired) if paired else {}
    return {
        "_synthetic": run_result.synthetic,
        "n_pairs": len(paired),
        "n_users": len({r.user_key for r in rows}),
        f"{arm_name}_mean": mean_metrics([p.arm_a for p in paired]),
        f"{base_name}_mean": mean_metrics([p.arm_b for p in paired]),
        "diff": diff,
    }


# --- KuaiSearch build/v1.1 session-level 4D-ruler protocol ------------------


@dataclass(frozen=True)
class EvalSession:
    session_id: int
    user_key: str
    part: str
    time_index: int
    in_memory: bool
    query: str
    candidates: tuple[int, ...]
    purchase_item_keys: tuple[int, ...]  # deduplicated union of purchased item_keys
    first_purchase_item_key: int
    cls: str
    trap: bool


class UserEventsLookup:
    """Fast strictly-earlier `< time_index` user history lookup built from
    `user_events.parquet` (`click` + `purchase`, uncapped)."""

    def __init__(self, times_by_user: dict[object, list[int]], items_by_user: dict[object, list[int]]):
        self._times = times_by_user
        self._items = items_by_user

    @classmethod
    def from_dataframe(cls, user_events_df: pd.DataFrame, relevant_users: set | None = None) -> "UserEventsLookup":
        df = user_events_df
        if relevant_users is not None:
            df = df[df["user_key"].isin(relevant_users)]
        df = df[df["type"].isin(("click", "purchase")) & df["item_key"].notna()]
        if len(df) == 0:
            return cls({}, {})

        # Ensure per-user ascending time_index order
        u_arr = df["user_key"].to_numpy()
        t_arr = df["time_index"].to_numpy(dtype=np.int64)
        i_arr = df["item_key"].to_numpy(dtype=np.int64)

        times_by_user: dict[object, list[int]] = {}
        items_by_user: dict[object, list[int]] = {}
        for u, ti, ik in zip(u_arr, t_arr, i_arr):
            times_by_user.setdefault(u, []).append(int(ti))
            items_by_user.setdefault(u, []).append(int(ik))

        for u, t_list in times_by_user.items():
            # Verify sortedness; sort only if out-of-order
            if any(t_list[j] > t_list[j + 1] for j in range(len(t_list) - 1)):
                paired = sorted(zip(t_list, items_by_user[u]), key=lambda x: x[0])
                times_by_user[u] = [p[0] for p in paired]
                items_by_user[u] = [p[1] for p in paired]

        return cls(times_by_user, items_by_user)

    def items_strictly_before(self, user_key: object, time_index: int) -> set[int]:
        t_list = self._times.get(user_key)
        if not t_list:
            return set()
        cut = bisect.bisect_left(t_list, time_index)
        if cut <= 0:
            return set()
        return set(self._items[user_key][:cut])


def _history200_items_by_session(history_df: pd.DataFrame, session_ids: set) -> dict[int, set[int]]:
    sub = history_df[
        history_df["session_id"].isin(session_ids)
        & history_df["type"].isin(("click", "purchase"))
        & history_df["item_key"].notna()
    ]
    out: dict[int, set[int]] = {}
    for sid, ik in zip(sub["session_id"].to_numpy(), sub["item_key"].to_numpy(dtype=np.int64)):
        out.setdefault(int(sid), set()).add(int(ik))
    return out


def build_purchase_baskets(data: KuaiSearchData) -> list[PurchaseBasket]:
    """Extracts all chronological purchase baskets `(time_index, user_key,
    session_id, part, item_keys)` for TIFU-KNN vector/neighbor construction."""
    grouped: dict[tuple[int, object, object, str], list[int]] = {}
    if data.user_events is not None and len(data.user_events) > 0:
        pur = data.user_events[data.user_events["type"] == "purchase"]
        for u, sid, ti, part, ik in zip(
            pur["user_key"].to_numpy(),
            pur["session_id"].to_numpy(),
            pur["time_index"].to_numpy(dtype=np.int64),
            pur["part"].to_numpy(),
            pur["item_key"].to_numpy(dtype=np.int64),
        ):
            key = (int(ti), u, int(sid) if isinstance(sid, (int, np.integer)) else sid, str(part))
            lst = grouped.setdefault(key, [])
            val = int(ik)
            if val not in lst:
                lst.append(val)
    else:
        pur_labels = filter_purchase_labels(data.labels)
        sess_sub = data.sessions[["session_id", "user_key", "time_index"]].set_index("session_id")
        for r in pur_labels.itertuples(index=False):
            srow = sess_sub.loc[r.session_id]
            sid = int(r.session_id) if isinstance(r.session_id, (int, np.integer)) else r.session_id
            key = (int(srow["time_index"]), str(srow["user_key"]), sid, str(r.part))
            lst = grouped.setdefault(key, [])
            val = int(r.purchase_item_key)
            if val not in lst:
                lst.append(val)

    baskets = [
        PurchaseBasket(
            time_index=ti,
            user_key=u,
            session_id=sid,
            part=part,
            item_keys=tuple(items),
        )
        for (ti, u, sid, part), items in grouped.items()
    ]
    baskets.sort(key=lambda b: (b.time_index, str(b.session_id)))
    return baskets


def build_v11_eval_sessions(
    data: KuaiSearchData,
    part: str,
    cls_rule: str = "first",
    trap_rule: str = "ue_all_pos",
    ue_lookup: UserEventsLookup | None = None,
    v7_reference_rows: list[dict] | None = None,
    strict_v11_checks: bool = False,
    align_v7_slices: bool = False,
) -> tuple[list[EvalSession], dict]:
    """Constructs deduplicated session-level evaluation records for `part`
    (`"dev"` or `"test"`) from `labels.parquet` (`row_type == "purchase"`)
    joined with `sessions.parquet`.

    Multi-purchase sessions (multiple rows in `labels.parquet` with the same
    `session_id`) have their `purchase_item_key` values merged into a deduplicated
    union `purchase_item_keys`.
    """
    if cls_rule not in ("first", "priority", "last"):
        raise ValueError(f"Unsupported cls_rule={cls_rule!r}")
    if trap_rule not in ("ue_all_pos", "ue_first_pos", "hist200_all_pos", "hist200_first_pos"):
        raise ValueError(f"Unsupported trap_rule={trap_rule!r}")

    pur_labels = filter_purchase_labels(data.labels)
    part_labels = pur_labels[pur_labels["part"] == part]
    n_raw_label_rows = len(part_labels)

    ordered_sids: list[int] = []
    pos_by_sid: dict[int, list[int]] = {}
    classes_by_sid: dict[int, list[str]] = {}
    in_mem_by_sid: dict[int, bool] = {}

    for sid_raw, pk_raw, cls_raw, im_raw in zip(
        part_labels["session_id"].to_numpy(),
        part_labels["purchase_item_key"].to_numpy(dtype=np.int64),
        part_labels["target_class_item"].to_numpy(),
        part_labels["in_memory"].to_numpy(),
    ):
        sid = int(sid_raw)
        pk = int(pk_raw)
        cls_str = str(cls_raw)
        if cls_str not in TARGET_CLASS_PRIORITY:
            raise ValueError(f"Unexpected target_class_item={cls_str!r} for session_id={sid}")
        if sid not in pos_by_sid:
            ordered_sids.append(sid)
            pos_by_sid[sid] = [pk]
            classes_by_sid[sid] = [cls_str]
            in_mem_by_sid[sid] = bool(im_raw)
        else:
            if pk not in pos_by_sid[sid]:
                pos_by_sid[sid].append(pk)
            classes_by_sid[sid].append(cls_str)

    sid_set = set(ordered_sids)
    sess_df = data.sessions[data.sessions["session_id"].isin(sid_set)]
    sess_map: dict[int, tuple[str, int, str, tuple[int, ...], str]] = {}
    for sid_raw, u_raw, ti_raw, q_raw, cands_raw, s_part in zip(
        sess_df["session_id"].to_numpy(),
        sess_df["user_key"].to_numpy(),
        sess_df["time_index"].to_numpy(dtype=np.int64),
        sess_df["query"].to_numpy(),
        sess_df["candidates"].to_numpy(),
        sess_df["part"].to_numpy(),
    ):
        sid = int(sid_raw)
        if str(s_part) != part:
            raise AssertionError(f"Session {sid} part mismatch: labels={part}, sessions={s_part}")
        q_str = "" if _is_nan(q_raw) else str(q_raw)
        sess_map[sid] = (str(u_raw), int(ti_raw), q_str, tuple(int(c) for c in cands_raw), str(s_part))

    if len(sess_map) != len(ordered_sids):
        missing = sid_set - set(sess_map.keys())
        raise ValueError(f"{len(missing)} session_ids in labels.parquet missing from sessions.parquet")

    need_ue = trap_rule.startswith("ue_")
    if need_ue and ue_lookup is None:
        if data.user_events is not None and len(data.user_events) > 0:
            rel_users = {sess_map[sid][0] for sid in ordered_sids}
            ue_lookup = UserEventsLookup.from_dataframe(data.user_events, relevant_users=rel_users)
        elif data.history is not None:
            trap_rule = "hist200_all_pos" if trap_rule == "ue_all_pos" else "hist200_first_pos"
            need_ue = False
        else:
            raise ValueError("Neither user_events nor history available to compute TRAP slice")

    hist200_map: dict[int, set[int]] = {}
    if not need_ue:
        if data.history is None:
            raise ValueError("history.parquet required for hist200_* trap_rule")
        hist200_map = _history200_items_by_session(data.history, sid_set)

    v7_by_sid: dict[int, dict] | None = None
    if v7_reference_rows is not None:
        v7_by_sid = {int(r["sid"]): r for r in v7_reference_rows}
        if len(v7_by_sid) != len(v7_reference_rows):
            raise AssertionError("Duplicate sid in v7_reference_rows")
        if set(v7_by_sid.keys()) != sid_set:
            only_labels = sid_set - set(v7_by_sid.keys())
            only_v7 = set(v7_by_sid.keys()) - sid_set
            raise AssertionError(
                f"Test session_id set mismatch vs v7 reference: "
                f"labels={len(sid_set)}, v7={len(v7_by_sid)}, "
                f"only_in_labels={len(only_labels)}, only_in_v7={len(only_v7)}"
            )
        # Preserve exact v7 session ordering for direct row-aligned audit
        ordered_sids = [int(r["sid"]) for r in v7_reference_rows]

    eval_sessions: list[EvalSession] = []
    n_multi_purchase = 0
    cls_matches_v7 = 0
    trap_matches_v7 = 0

    for sid in ordered_sids:
        user_key, ti, q_str, cands, _ = sess_map[sid]
        cand_set = set(cands)
        pos_list = pos_by_sid[sid]
        if len(pos_list) > 1:
            n_multi_purchase += 1
        first_pos = pos_list[0]
        pos_tuple = tuple(pos_list)
        pos_set = set(pos_tuple)

        if not (pos_set <= cand_set):
            miss = pos_set - cand_set
            raise AssertionError(f"Purchase candidate miss in session_id={sid}: {miss}")

        cls_list = classes_by_sid[sid]
        if cls_rule == "first":
            chosen_cls = cls_list[0]
        elif cls_rule == "last":
            chosen_cls = cls_list[-1]
        else:
            chosen_cls = min(cls_list, key=lambda c: TARGET_CLASS_PRIORITY[c])

        if need_ue:
            assert ue_lookup is not None
            hist_items = ue_lookup.items_strictly_before(user_key, ti)
        else:
            hist_items = hist200_map.get(sid, set())

        if trap_rule.endswith("first_pos"):
            computed_trap = (first_pos not in hist_items) and (len((cand_set - {first_pos}) & hist_items) > 0)
        else:
            computed_trap = (len(pos_set & hist_items) == 0) and (len((cand_set - pos_set) & hist_items) > 0)

        if v7_by_sid is not None:
            ref = v7_by_sid[sid]
            if str(ref["user"]) != user_key:
                raise AssertionError(
                    f"user_key mismatch vs v7 for sid={sid}: labels={user_key}, v7={ref['user']}"
                )
            if chosen_cls == ref["cls"]:
                cls_matches_v7 += 1
            if bool(computed_trap) == bool(ref["trap"]):
                trap_matches_v7 += 1
            if align_v7_slices:
                chosen_cls = str(ref["cls"])
                computed_trap = bool(ref["trap"])

        eval_sessions.append(
            EvalSession(
                session_id=sid,
                user_key=user_key,
                part=part,
                time_index=ti,
                in_memory=in_mem_by_sid[sid],
                query=q_str,
                candidates=cands,
                purchase_item_keys=pos_tuple,
                first_purchase_item_key=first_pos,
                cls=chosen_cls,
                trap=bool(computed_trap),
            )
        )

    cls_counts = dict(sorted(Counter(s.cls for s in eval_sessions).items()))
    trap_count = sum(1 for s in eval_sessions if s.trap)

    diagnostics = {
        "part": part,
        "n_raw_purchase_label_rows": n_raw_label_rows,
        "n_distinct_sessions": len(eval_sessions),
        "n_multi_purchase_sessions": n_multi_purchase,
        "n_distinct_users": len({s.user_key for s in eval_sessions}),
        "min_time_index": min((s.time_index for s in eval_sessions), default=None),
        "max_time_index": max((s.time_index for s in eval_sessions), default=None),
        "cls_rule": cls_rule,
        "trap_rule": trap_rule,
        "align_v7_slices": align_v7_slices,
        "cls_counts": cls_counts,
        "trap_count": trap_count,
    }
    if v7_by_sid is not None:
        diagnostics["v7_sid_exact_match"] = len(eval_sessions)
        diagnostics["v7_cls_rule_matches_before_override"] = cls_matches_v7
        diagnostics["v7_trap_rule_matches_before_override"] = trap_matches_v7

    if strict_v11_checks and part == TEST:
        if len(eval_sessions) != EXPECTED_TEST_PURCHASE_SESSIONS:
            raise AssertionError(
                f"Expected {EXPECTED_TEST_PURCHASE_SESSIONS} test purchase sessions, got {len(eval_sessions)}"
            )
        if trap_count != EXPECTED_TEST_TRAP_SESSIONS:
            raise AssertionError(
                f"Expected TRAP n={EXPECTED_TEST_TRAP_SESSIONS} on test, got {trap_count}"
            )
        if cls_counts != dict(sorted(EXPECTED_TEST_CLASS_COUNTS.items())):
            raise AssertionError(
                f"Test 6-class counts {cls_counts} != expected {EXPECTED_TEST_CLASS_COUNTS}"
            )

    return eval_sessions, diagnostics


def probe_v7_alignment_rules(
    data: KuaiSearchData,
    v7_reference_rows: list[dict],
) -> dict:
    """Checks all deterministic `(cls_rule, trap_rule)` pairs against
    `v7_alwayson_test_ranks.jsonl` (19,790 test sessions) without computing any
    TIFU-KNN scores on test."""
    v7_sids = {int(r["sid"]) for r in v7_reference_rows}
    sess_sub = data.sessions[data.sessions["session_id"].isin(v7_sids)]
    rel_users = set(sess_sub["user_key"].unique())
    ue_lookup = (
        UserEventsLookup.from_dataframe(data.user_events, relevant_users=rel_users)
        if data.user_events is not None and len(data.user_events) > 0
        else None
    )

    cls_results = {}
    for cr in ("first", "priority", "last"):
        _, diag = build_v11_eval_sessions(
            data,
            part=TEST,
            cls_rule=cr,
            trap_rule="ue_all_pos" if ue_lookup is not None else "hist200_all_pos",
            ue_lookup=ue_lookup,
            v7_reference_rows=v7_reference_rows,
            strict_v11_checks=False,
            align_v7_slices=False,
        )
        cls_results[cr] = {
            "matches_out_of_n": diag["v7_cls_rule_matches_before_override"],
            "cls_counts": diag["cls_counts"],
        }

    trap_rules = []
    if ue_lookup is not None:
        trap_rules.extend(["ue_all_pos", "ue_first_pos"])
    if data.history is not None and len(data.history) > 0:
        trap_rules.extend(["hist200_all_pos", "hist200_first_pos"])

    trap_results = {}
    for tr in trap_rules:
        _, diag = build_v11_eval_sessions(
            data,
            part=TEST,
            cls_rule="first",
            trap_rule=tr,
            ue_lookup=ue_lookup,
            v7_reference_rows=v7_reference_rows,
            strict_v11_checks=False,
            align_v7_slices=False,
        )
        trap_results[tr] = {
            "matches_out_of_n": diag["v7_trap_rule_matches_before_override"],
            "trap_count": diag["trap_count"],
        }

    best_cls_rule = max(cls_results.items(), key=lambda kv: kv[1]["matches_out_of_n"])[0]
    best_trap_rule = max(trap_results.items(), key=lambda kv: kv[1]["matches_out_of_n"])[0]
    return {
        "n_v7_sessions": len(v7_reference_rows),
        "cls_rules": cls_results,
        "trap_rules": trap_results,
        "best_cls_rule": best_cls_rule,
        "best_trap_rule": best_trap_rule,
    }


def assert_strict_dev_test_isolation(
    dev_sessions: list[EvalSession],
    test_sessions: list[EvalSession],
    strict_cutoffs: bool = False,
) -> None:
    """Hard check that dev and test session populations are disjoint and strictly
    time-ordered (`max(dev.time_index) < min(test.time_index)`)."""
    dev_ids = {s.session_id for s in dev_sessions}
    test_ids = {s.session_id for s in test_sessions}
    overlap = dev_ids & test_ids
    if overlap:
        raise AssertionError(f"Dev/test session_id overlap detected: {len(overlap)} sessions")
    if dev_sessions and test_sessions:
        max_dev_t = max(s.time_index for s in dev_sessions)
        min_test_t = min(s.time_index for s in test_sessions)
        if max_dev_t >= min_test_t:
            raise AssertionError(
                f"Temporal split violation: max(dev.time_index)={max_dev_t} >= min(test.time_index)={min_test_t}"
            )
    if strict_cutoffs:
        for s in dev_sessions:
            if not (TRAIN_CUTOFF <= s.time_index < TEST_CUTOFF):
                raise AssertionError(f"Dev session {s.session_id} time_index={s.time_index} outside [{TRAIN_CUTOFF}, {TEST_CUTOFF})")
        for s in test_sessions:
            if s.time_index < TEST_CUTOFF:
                raise AssertionError(f"Test session {s.session_id} time_index={s.time_index} < {TEST_CUTOFF}")


def select_best_config_on_dev(
    dev_sessions: list[EvalSession],
    baskets: list[PurchaseBasket],
    m_grid: tuple[int, ...] = DEFAULT_DEV_M_GRID,
    rg_grid: tuple[float, ...] = DEFAULT_DEV_RG_GRID,
    rb_grid: tuple[float, ...] = DEFAULT_DEV_RB_GRID,
    k_grid: tuple[int, ...] = DEFAULT_DEV_K_GRID,
    alpha_grid: tuple[float, ...] = DEFAULT_DEV_ALPHA_GRID,
    fit_windows: tuple[str, ...] = ("causal_lt_t", "train_only"),
    train_cutoff: int | None = None,
    progress_callback=None,
) -> tuple[TifuKnnConfig, list[dict]]:
    """Evaluates the TIFU-KNN hyperparameter grid strictly on `dev_sessions`
    (`part == "dev"` ONLY) and returns `(best_frozen_config, all_trials_sorted)`.

    HARD TEST LOCK: raises `ValueError` immediately if any session in
    `dev_sessions` does not have `part == "dev"`.
    """
    if not dev_sessions:
        raise ValueError("dev_sessions must be non-empty for hyperparameter selection")
    non_dev = [s.session_id for s in dev_sessions if s.part != DEV]
    if non_dev:
        raise ValueError(
            f"TEST LOCK VIOLATION: hyperparameter selection received {len(non_dev)} "
            f"non-dev sessions (e.g. {non_dev[:5]}). Only part == 'dev' is permitted."
        )

    effective_train_cutoff = (
        train_cutoff if train_cutoff is not None else min(s.time_index for s in dev_sessions)
    )

    # Sort dev sessions by ascending time_index once for causal sweep
    chron_sessions = sorted(dev_sessions, key=lambda s: (s.time_index, s.session_id))
    n_dev = len(chron_sessions)

    trials: list[dict] = []
    shapes = [
        (fw, m, rg, rb)
        for fw in fit_windows
        for m in m_grid
        for rg in rg_grid
        for rb in rb_grid
    ]

    for shape_idx, (fw, m, rg, rb) in enumerate(shapes, start=1):
        t_shape = time.time()
        max_time_excl = effective_train_cutoff if fw == "train_only" else None
        engine = CausalTifuEngine(
            baskets=baskets,
            n_groups=m,
            r_g=rg,
            r_b=rb,
            max_time_exclusive=max_time_excl,
        )

        # Deduplicate (k, alpha) pairs: when alpha == 1.0, k does not affect score
        ka_pairs: list[tuple[int, float]] = []
        for k in k_grid:
            for a in alpha_grid:
                if a >= 1.0 and k != k_grid[0]:
                    continue
                ka_pairs.append((k, a))

        mrr_sums = {ka: 0.0 for ka in ka_pairs}
        ndcg10_sums = {ka: 0.0 for ka in ka_pairs}
        rep_mrr_sums = {ka: 0.0 for ka in ka_pairs}
        trap_mrr_sums = {ka: 0.0 for ka in ka_pairs}
        n_rep = 0
        n_trap = 0

        eff_k_values = tuple(sorted({k for k, a in ka_pairs if a < 1.0} | {k_grid[0]}))
        eff_a_values = tuple(sorted({a for _, a in ka_pairs}))

        for s in chron_sessions:
            engine.advance_to(s.time_index)
            is_rep = s.cls == "repurchase"
            is_trap = s.trap
            if is_rep:
                n_rep += 1
            if is_trap:
                n_trap += 1

            pos_set = set(s.purchase_item_keys)
            cands = list(s.candidates)
            scores_by_ka = engine.score_multi_k_alpha_at_current_time(
                session_id=s.session_id,
                user_key=s.user_key,
                candidate_item_keys=cands,
                k_values=eff_k_values,
                alpha_values=eff_a_values,
            )
            # Cache identical all-zero expectation across (k, alpha) when user has empty vector
            zero_exp: dict | None = None
            for ka in ka_pairs:
                sc = scores_by_ka[ka]
                if not any(sc):
                    if zero_exp is None:
                        zero_exp = multi_positive_tie_expectations(cands, sc, pos_set)
                    exp = zero_exp
                else:
                    exp = multi_positive_tie_expectations(cands, sc, pos_set)
                rr_val = float(exp["mrr"])
                mrr_sums[ka] += rr_val
                ndcg10_sums[ka] += float(exp["ndcg_at_10"])
                if is_rep:
                    rep_mrr_sums[ka] += rr_val
                if is_trap:
                    trap_mrr_sums[ka] += rr_val

        shape_sec = round(time.time() - t_shape, 3)
        for k, a in ka_pairs:
            eff_k = 0 if a >= 1.0 else k
            cfg = TifuKnnConfig(
                name=f"tifu_m{m}_rg{rg}_rb{rb}_k{eff_k}_a{a}_{fw}",
                n_groups=m,
                k=eff_k,
                alpha=a,
                r_g=rg,
                r_b=rb,
                fit_window=fw,
            )
            trials.append(
                {
                    "config": cfg.to_dict(),
                    "_cfg_obj": cfg,
                    "dev_n": n_dev,
                    "dev_mrr": mrr_sums[(k, a)] / n_dev,
                    "dev_ndcg_at_10": ndcg10_sums[(k, a)] / n_dev,
                    "dev_repurchase_mrr": (rep_mrr_sums[(k, a)] / n_rep) if n_rep else float("nan"),
                    "dev_trap_mrr": (trap_mrr_sums[(k, a)] / n_trap) if n_trap else float("nan"),
                    "shape_elapsed_sec": shape_sec,
                }
            )

        if progress_callback is not None:
            best_so_far = max(
                trials,
                key=lambda t: (t["dev_mrr"], t["dev_ndcg_at_10"], -t["config"]["k"], -t["config"]["m"]),
            )
            progress_callback(shape_idx, len(shapes), best_so_far)

    trials.sort(
        key=lambda t: (
            -t["dev_mrr"],
            -t["dev_ndcg_at_10"],
            t["config"]["k"],
            t["config"]["m"],
            t["config"]["name"],
        )
    )
    best_cfg: TifuKnnConfig = trials[0]["_cfg_obj"]
    clean_trials = [{k: v for k, v in t.items() if k != "_cfg_obj"} for t in trials]
    return best_cfg, clean_trials


def score_sessions_with_frozen_config(
    sessions: list[EvalSession],
    baskets: list[PurchaseBasket],
    config: TifuKnnConfig,
    train_cutoff: int = TRAIN_CUTOFF,
) -> list[list[float]]:
    """Scores `sessions` in strictly causal `< T` (or `train_only`) order and
    scatters candidate score vectors back to `sessions`' original order."""
    max_time_excl = train_cutoff if config.fit_window == "train_only" else None
    engine = CausalTifuEngine(
        baskets=baskets,
        n_groups=config.n_groups,
        r_g=config.group_decay_rate,
        r_b=config.r_b,
        max_time_exclusive=max_time_excl,
    )
    indexed = sorted(enumerate(sessions), key=lambda pair: (pair[1].time_index, pair[1].session_id))
    scores_out: list[list[float]] = [[] for _ in range(len(sessions))]
    for orig_idx, s in indexed:
        engine.advance_to(s.time_index)
        scores_out[orig_idx] = engine.score_candidates_at_current_time(
            session_id=s.session_id,
            user_key=s.user_key,
            candidate_item_keys=list(s.candidates),
            k=config.k,
            alpha=config.alpha,
        )
    return scores_out


def evaluate_frozen_config_on_sessions(
    sessions: list[EvalSession],
    baskets: list[PurchaseBasket],
    config: TifuKnnConfig,
    train_cutoff: int = TRAIN_CUTOFF,
    n_bootstrap: int = N_BOOTSTRAP,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    tie_jitter_seed: int = SEED,
    v7_reference_rows: list[dict] | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Evaluates a single frozen `TifuKnnConfig` over `sessions`, computing:
      - Full 8-slice metrics (`ALL`, `TRAP`, and 6 `TARGET_CLASSES`) for
        `MRR`, `NDCG@10`, `Hits@1`, `Hits@5`, `Hits@10`, each with 1,000x
        `user_key`-clustered bootstrap 95% CIs (`seed=0`), plus paired diffs vs
        train-period `popularity_base` (and vs `v7_alwayson` when provided).
      - Per-session `ranks_df` DataFrame for `tifu_knn_{dev,test}_ranks.parquet`.
    """
    t0 = time.time()
    scores_per_session = score_sessions_with_frozen_config(
        sessions=sessions,
        baskets=baskets,
        config=config,
        train_cutoff=train_cutoff,
    )

    # Train-period popularity reference counts (strictly time_index < train_cutoff)
    train_pop_counts: dict[int, int] = {}
    for b in baskets:
        if b.part == TRAIN or b.time_index < train_cutoff:
            for ik in b.item_keys:
                train_pop_counts[int(ik)] = train_pop_counts.get(int(ik), 0) + 1

    v7_by_sid = {int(r["sid"]): r for r in v7_reference_rows} if v7_reference_rows is not None else None

    tifu_metrics: list[PairMetrics] = []
    pop_metrics: list[PairMetrics] = []
    rank_records: list[dict] = []

    for s, sc in zip(sessions, scores_per_session):
        cands = list(s.candidates)
        pos_set = set(s.purchase_item_keys)
        tm = session_metrics_from_scores(cands, sc, pos_set)
        pop_sc = [float(train_pop_counts.get(c, 0)) for c in cands]
        pm = session_metrics_from_scores(cands, pop_sc, pos_set)

        tifu_metrics.append(tm)
        pop_metrics.append(pm)

        ranked_cands, ranked_scores, jitter_rank = deterministic_ranked_candidates(
            session_id=s.session_id,
            item_keys=cands,
            scores=sc,
            positive_items=pos_set,
            seed=tie_jitter_seed,
        )

        rec = {
            "session_id": int(s.session_id),
            "user_key": str(s.user_key),
            "part": str(s.part),
            "time_index": int(s.time_index),
            "in_memory": bool(s.in_memory),
            "cls": str(s.cls),
            "trap": bool(s.trap),
            "purchase_item_keys": [int(x) for x in s.purchase_item_keys],
            "n_candidates": int(len(cands)),
            "gold_rank": float(tm.expected_gold_rank),
            "gold_rank_lo": int(tm.gold_rank_lo),
            "gold_rank_hi": int(tm.gold_rank_hi),
            "gold_rank_jitter": int(jitter_rank),
            "rr": float(tm.mrr),
            "ndcg_at_10": float(tm.ndcg_at_10),
            "ndcg_at_10_multipos": float(tm.ndcg_at_10_multipos),
            "hits_at_1": float(tm.hits_at_1),
            "hits_at_5": float(tm.hits_at_5),
            "hits_at_10": float(tm.hits_at_10),
            "popularity_rr": float(pm.mrr),
            "ranked_candidate_keys": [int(x) for x in ranked_cands],
            "ranked_candidate_scores": [float(x) for x in ranked_scores],
        }
        if v7_by_sid is not None:
            v7_row = v7_by_sid[s.session_id]
            rec["v7_alwayson_rr"] = float(v7_row["rr"])
            rec["v7_mem_pop_rr"] = float(v7_row["mp_rr"])
        rank_records.append(rec)

    def _slice_indices(slice_name: str) -> list[int]:
        if slice_name == ALL_SLICE:
            return list(range(len(sessions)))
        if slice_name == TRAP_SLICE:
            return [i for i, s in enumerate(sessions) if s.trap]
        return [i for i, s in enumerate(sessions) if s.cls == slice_name]

    slices_out: dict[str, dict] = {}
    for sl in REPORT_SLICES:
        idxs = _slice_indices(sl)
        u_rows = [UserMetricRow(user_key=sessions[i].user_key, metrics=tifu_metrics[i]) for i in idxs]
        abs_ci = cluster_bootstrap_by_user(
            u_rows,
            fields=HEADLINE_V11_FIELDS,
            n_resamples=n_bootstrap,
            seed=bootstrap_seed,
        )
        paired_pop = [
            PairedRow(user_key=sessions[i].user_key, arm_a=tifu_metrics[i], arm_b=pop_metrics[i])
            for i in idxs
        ]
        vs_pop_ci = paired_bootstrap_by_user(
            paired_pop,
            n_resamples=n_bootstrap,
            seed=bootstrap_seed,
            fields=HEADLINE_V11_FIELDS,
        )
        pop_means = mean_metrics([pop_metrics[i] for i in idxs], fields=HEADLINE_V11_FIELDS)
        ndcg_multipos_mean = (
            float(np.mean([tifu_metrics[i].ndcg_at_10_multipos for i in idxs])) if idxs else float("nan")
        )

        sl_entry: dict = {
            "n": len(idxs),
            "n_users": len({sessions[i].user_key for i in idxs}),
            "mrr": abs_ci["mrr"]["point"],
            "mrr_ci": [abs_ci["mrr"]["lo"], abs_ci["mrr"]["hi"]],
            "ndcg_at_10": abs_ci["ndcg_at_10"]["point"],
            "ndcg_at_10_ci": [abs_ci["ndcg_at_10"]["lo"], abs_ci["ndcg_at_10"]["hi"]],
            "ndcg_at_10_multipos": ndcg_multipos_mean,
            "hits_at_1": abs_ci["hits_at_1"]["point"],
            "hits_at_1_ci": [abs_ci["hits_at_1"]["lo"], abs_ci["hits_at_1"]["hi"]],
            "hits_at_5": abs_ci["hits_at_5"]["point"],
            "hits_at_5_ci": [abs_ci["hits_at_5"]["lo"], abs_ci["hits_at_5"]["hi"]],
            "hits_at_10": abs_ci["hits_at_10"]["point"],
            "hits_at_10_ci": [abs_ci["hits_at_10"]["lo"], abs_ci["hits_at_10"]["hi"]],
            "popularity_base_mean": pop_means,
            "vs_popularity_base": {
                f: {
                    "diff": vs_pop_ci[f]["point"],
                    "ci": [vs_pop_ci[f]["lo"], vs_pop_ci[f]["hi"]],
                }
                for f in HEADLINE_V11_FIELDS
            },
        }
        if v7_by_sid is not None and idxs:
            u_keys = [sessions[i].user_key for i in idxs]
            diffs_vs_v7 = [
                tifu_metrics[i].mrr - float(v7_by_sid[sessions[i].session_id]["rr"])
                for i in idxs
            ]
            diffs_vs_mp = [
                tifu_metrics[i].mrr - float(v7_by_sid[sessions[i].session_id]["mp_rr"])
                for i in idxs
            ]
            v7_boot = paired_scalar_bootstrap_by_user(
                u_keys, diffs_vs_v7, n_resamples=n_bootstrap, seed=bootstrap_seed
            )
            mp_boot = paired_scalar_bootstrap_by_user(
                u_keys, diffs_vs_mp, n_resamples=n_bootstrap, seed=bootstrap_seed
            )
            sl_entry["vs_v7_alwayson_mrr"] = {
                "diff": v7_boot["point"],
                "ci": [v7_boot["lo"], v7_boot["hi"]],
            }
            sl_entry["vs_v7_mem_pop_mrr"] = {
                "diff": mp_boot["point"],
                "ci": [mp_boot["lo"], mp_boot["hi"]],
            }
        slices_out[sl] = sl_entry

    ranks_df = pd.DataFrame(rank_records)
    summary = {
        "config": config.to_dict(),
        "n_sessions": len(sessions),
        "n_users": len({s.user_key for s in sessions}),
        "n_bootstrap": n_bootstrap,
        "bootstrap_seed": bootstrap_seed,
        "elapsed_sec": round(time.time() - t0, 3),
        "slices": slices_out,
    }
    return summary, ranks_df
