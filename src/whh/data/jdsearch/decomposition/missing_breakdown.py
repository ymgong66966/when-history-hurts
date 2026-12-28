"""Break down a UnifiedSSR(+) rank parquet's missing sessions (within the
171,728-query classes.parquet population) by cause, and build:
  (1) classes_restricted.parquet -- classes.parquet filtered to the sessions
      the model actually scored, for an apples-to-apples pop / mem+pop
      re-run on the same population (metrics.py's denom differs otherwise).
  (2) a sensitivity ranks parquet where candidate-count==1 missing sessions
      get rank=1 (pop/mem+pop's own treatment of a 1-candidate session) and
      all other missing sessions get rank=n_candidates (worst case), over
      the full 171,728.

Missing-cause filters, replicated exactly from the two places they are
applied in baselines/unifiedssr (commit 7e4f948), both model-independent
(ussr and ussr_plus share the same filters):
  - sequence.py:247-249 (build_search_records_plus) / :146-148
    (build_search_records): drops a session whose pid_list (=
    history_item_ids + [pos_item]) has length < 2, i.e. the session has
    ZERO query-bearing history items at all (never reaches eval scoring).
  - harness.py:540 (evaluate_protocol_b): `if positive_ids and
    len(ex.candidate_item_ids) >= 2:` -- drops a session with exactly 1
    candidate (it has a positive and history, but the <2-candidates guard
    removes it before scoring).
A session with zero query-bearing history is dropped before the
candidate-count check ever runs, so the two causes are mutually exclusive
in the order checked below.

Input paths (local copies of build/v1/{sessions,history}.parquet,
decomposition/classes.parquet, and a model's ranks.parquet) are hardcoded
under /data -- meant to run on a throwaway pod with those files already
downloaded from S3, not as a general CLI tool. Set RANKS_PATH below to
switch which model's ranks.parquet to analyze.
"""
import json
import pandas as pd

RANKS_PATH = "/data/ussr_plus_ranks.parquet"

sessions = pd.read_parquet("/data/sessions.parquet", columns=["session_id", "candidates", "candidate_labels"])
history = pd.read_parquet("/data/history.parquet")
classes = pd.read_parquet("/data/classes.parquet")
ranks = pd.read_parquet(RANKS_PATH)

history_qb = history[history["query_terms"].map(lambda x: x is not None and len(x) > 0)]
hist_len_by_session = {}
for sid, g in history_qb.groupby("session_id"):
    hist_len_by_session[sid] = min(len(g), 50)  # history_limit=50, length only matters for the <1 check

sessions = sessions.set_index("session_id")
sessions["n_candidates"] = sessions["candidates"].map(len)

merged = classes[["session_id"]].merge(ranks[["session_id", "missing"]], on="session_id", how="left")
assert merged["missing"].isna().sum() == 0
missing_ids = set(merged.loc[merged["missing"], "session_id"])
print("total classes rows:", len(classes), "missing within them:", len(missing_ids))

reasons = {"no_query_bearing_history": 0, "candidate_count_1": 0, "other_unexplained": 0}
reason_by_session = {}
for sid in missing_ids:
    hlen = hist_len_by_session.get(sid, 0)
    if hlen == 0:
        reasons["no_query_bearing_history"] += 1
        reason_by_session[sid] = "no_query_bearing_history"
        continue
    ncand = int(sessions.loc[sid, "n_candidates"])
    if ncand < 2:
        reasons["candidate_count_1"] += 1
        reason_by_session[sid] = "candidate_count_1"
        continue
    reasons["other_unexplained"] += 1
    reason_by_session[sid] = "other_unexplained"

out = {"n_missing_total": len(missing_ids), "reasons": reasons}
reason_df = pd.DataFrame({"session_id": list(reason_by_session.keys()), "missing_reason": list(reason_by_session.values())})
cx = classes.merge(reason_df, on="session_id", how="inner")
out["by_class"] = {cls: cx[cx["target_class"] == cls]["missing_reason"].value_counts().to_dict() for cls in cx["target_class"].unique()}
out["trap_breakdown"] = cx[cx["trap"]]["missing_reason"].value_counts().to_dict()

json.dump(out, open("/data/out/missing_breakdown.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))

# (1) restricted classes.parquet: only the sessions the model scored.
scored_ids = set(classes["session_id"]) - missing_ids
classes_restricted = classes[classes["session_id"].isin(scored_ids)].reset_index(drop=True)
classes_restricted.to_parquet("/data/classes_restricted.parquet")
print("classes_restricted rows:", len(classes_restricted))

# (2) sensitivity ranks parquet over the full 171,728.
rank_by_session = ranks.set_index("session_id")["rank"].to_dict()
ncand_by_session = sessions["n_candidates"].to_dict()

def sens_rank(sid):
    if sid not in missing_ids:
        return float(rank_by_session[sid])
    reason = reason_by_session[sid]
    if reason == "candidate_count_1":
        return 1.0
    return float(ncand_by_session[sid])

sens_df = classes[["session_id", "user_key"]].copy()
sens_df["rank"] = sens_df["session_id"].map(sens_rank)
sens_df.to_parquet("/data/sensitivity_ranks.parquet")
print("sensitivity_ranks rows:", len(sens_df), "nulls:", sens_df["rank"].isna().sum())
