"""Raw JDsearch.tar.gz exhaustive cold-item zero-leakage & exact_mem24 (>=86400s) audit helper."""
from __future__ import annotations

import io
import random
import tarfile
from pathlib import Path
from typing import Any

import numpy as np

from .data import JDSplitArrays

MEMORY_WINDOW_SECONDS = 86400.0


def audit_raw_tar_cold_items_and_mem24(
    raw_tar_path: str | Path,
    packs: dict[str, JDSplitArrays],
) -> dict[str, Any]:
    """Exhaustive cold-item zero-leakage & exact_mem24 (>=86400s) check against raw JDsearch.tar.gz."""
    sid_to_split: dict[int, tuple[str, int]] = {}
    for sp, pk in packs.items():
        for idx, sid in enumerate(pk.sids):
            sid_to_split[int(sid)] = (sp, idx)

    train_hist_wids: set[int] = set()
    train_any_hist_wids: set[int] = set()
    train_sess_wids: set[int] = set()

    eval_records: dict[str, dict[int, tuple[list[int], list[float], set[int], set[int]]]] = {
        "dev": {},
        "test": {},
    }

    with tarfile.open(str(raw_tar_path), "r:gz") as tf:
        member = next(m for m in tf.getmembers() if m.name.endswith("user_behavior_data.txt"))
        fh = tf.extractfile(member)
        assert fh is not None
        reader = io.TextIOWrapper(fh, encoding="utf-8", errors="replace")
        header = reader.readline()
        if not header.startswith("query"):
            raise AssertionError(f"Unexpected user_behavior_data.txt header: {header[:50]!r}")

        for sid, line in enumerate(reader):
            info = sid_to_split.get(sid)
            if info is None:
                continue
            sp, row_idx = info
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                raise AssertionError(f"Malformed raw row sid={sid}")
            cands = [int(x) for x in parts[1].split("_") if x != ""]
            labs = [float(x) for x in parts[2].split("_") if x != ""]
            h_wids = [int(x) for x in parts[4].split("_") if x != ""]
            ivs = [float(x) for x in parts[6].split("_") if x != ""]
            if len(ivs) == len(h_wids) + 1 and len(h_wids) > 0:
                suffix = np.cumsum(ivs[::-1])[::-1]
                gaps = [float(suffix[i + 1]) for i in range(len(h_wids))]
            else:
                gaps = []

            if sp == "train":
                train_sess_wids.update(cands)
                train_any_hist_wids.update(h_wids)
                for w, g in zip(h_wids, gaps):
                    if g >= MEMORY_WINDOW_SECONDS:
                        train_hist_wids.add(w)
            else:
                perm = list(range(len(cands)))
                random.Random(f"jdv6-{sid}").shuffle(perm)
                c_shuf = [cands[k] for k in perm]
                l_shuf = [labs[k] for k in perm]
                mem24_set = {w for w, g in zip(h_wids, gaps) if g >= MEMORY_WINDOW_SECONDS}
                lt24_only = {w for w, g in zip(h_wids, gaps) if g < MEMORY_WINDOW_SECONDS} - mem24_set
                eval_records[sp][row_idx] = (c_shuf, l_shuf, mem24_set, lt24_only)

    out_summary: dict[str, Any] = {
        "train_distinct_all_hist_wids": len(train_any_hist_wids),
        "train_distinct_mem24_hist_wids": len(train_hist_wids),
        "train_distinct_session_cand_wids": len(train_sess_wids),
    }

    for sp in ("dev", "test"):
        pk = packs[sp]
        if len(eval_records[sp]) != pk.n_sessions:
            raise AssertionError(f"[{sp}] Matched {len(eval_records[sp])} raw rows != {pk.n_sessions}")

        cold_hist_cands = 0
        cold_hist_pos_cands = 0
        cold_sess_cands = 0
        cold_sess_pos_cands = 0
        cold_totally_unseen_cands = 0
        lt24_excluded_cands = 0
        mem24_matched_cands = 0

        for i in range(pk.n_sessions):
            c_shuf, l_shuf, mem24_set, lt24_only = eval_records[sp][i]
            o, l = int(pk.offsets[i]), int(pk.lengths[i])
            if len(c_shuf) != l:
                raise AssertionError(f"[{sp}] sid={int(pk.sids[i])} cand len {len(c_shuf)} != {l}")
            y_np = pk.labels[o : o + l]
            if not np.allclose(y_np, np.asarray(l_shuf, dtype=np.float32), atol=1e-6):
                raise AssertionError(f"[{sp}] sid={int(pk.sids[i])} Random('jdv6-{{sid}}') label mismatch!")

            seg = pk.X[o : o + l]
            is_old_x = (seg[:, 0] > 0.5) | (seg[:, 1] > 0.5) | (seg[:, 2] > 0.5)

            for k, wid in enumerate(c_shuf):
                in_m = wid in mem24_set
                if bool(is_old_x[k]) != in_m:
                    raise AssertionError(
                        f"[{sp}] sid={int(pk.sids[i])} wid={wid} exact_mem24 mismatch: X={bool(is_old_x[k])} vs raw={in_m}"
                    )
                if in_m:
                    mem24_matched_cands += 1
                if wid in lt24_only:
                    lt24_excluded_cands += 1
                    if float(np.max(np.abs(seg[k, 0:5]))) != 0.0 or abs(float(seg[k, 5]) - 1.0) > 1e-6:
                        raise AssertionError(f"[{sp}] <24h history leak on sid={int(pk.sids[i])} wid={wid}!")

                if wid not in train_any_hist_wids:
                    cold_hist_cands += 1
                    if l_shuf[k] > 0:
                        cold_hist_pos_cands += 1
                    if (
                        seg[k, 15] != 0.0
                        or seg[k, 16] != 0.0
                        or seg[k, 17] != 0.0
                        or abs(float(seg[k, 18]) - 0.05) > 1e-6
                    ):
                        raise AssertionError(
                            f"[{sp}] OOU history popularity leak on cold wid={wid}: {seg[k, 15:19].tolist()}"
                        )

                if wid not in train_sess_wids:
                    cold_sess_cands += 1
                    if l_shuf[k] > 0:
                        cold_sess_pos_cands += 1
                    if (
                        seg[k, 26] != 0.0
                        or seg[k, 27] != 0.0
                        or abs(float(seg[k, 28]) - 0.05) > 1e-6
                        or abs(float(seg[k, 29]) - 0.05) > 1e-6
                        or seg[k, 30] != 0.0
                        or abs(float(seg[k, 32]) - 0.05) > 1e-6
                    ):
                        raise AssertionError(
                            f"[{sp}] OOU session funnel leak on cold wid={wid}: {seg[k, 26:33].tolist()}"
                        )
                    if wid not in train_any_hist_wids:
                        cold_totally_unseen_cands += 1
                        if seg[k, 31] != 0.0:
                            raise AssertionError(
                                f"[{sp}] OOU qi_pos leak on totally unseen wid={wid}: {float(seg[k, 31])}"
                            )

        out_summary[sp] = {
            "verified_sessions": pk.n_sessions,
            "verified_candidates": pk.total_candidates,
            "exact_mem24_positive_matches": mem24_matched_cands,
            "within_24h_only_candidates_verified_excluded": lt24_excluded_cands,
            "cold_not_in_train_hist_candidates_verified_zero": cold_hist_cands,
            "cold_not_in_train_hist_positive_labels_verified_zero": cold_hist_pos_cands,
            "cold_not_in_train_sess_candidates_verified_zero": cold_sess_cands,
            "cold_not_in_train_sess_positive_labels_verified_zero": cold_sess_pos_cands,
            "totally_unseen_in_train_candidates_verified_zero": cold_totally_unseen_cands,
            "leak_violations": 0,
        }
    return out_summary
