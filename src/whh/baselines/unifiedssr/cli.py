"""Entrypoint: load JDsearch build/v1, build UnifiedSSR / UnifiedSSR+
sequence records, train once, evaluate under Protocol A (the paper's
own "1 positive + `test_num_neg` sampled negatives" eval, HR@k/NDCG@k,
`--test_neg on/off/both`) and/or Protocol B (JDsearch's own official
<=200-candidate MRR@200/P@1/NDCG@10 eval, same convention as
`baselines/prodsearch`).

--smoke runs on a tiny synthetic fixture (generated on the fly) for a
handful of epochs, to prove the code path works and to produce a
wall-clock number to extrapolate GPU-hour estimates from. It never
reports a real metric -- see `fixtures/make_fixture.py`.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

from .data import build_examples, load_tables, user_split_groups
from .harness import (
    VocabSizes,
    aggregate_b,
    build_args,
    evaluate_protocol_a,
    evaluate_protocol_b,
    train_model,
)
from .sequence import (
    build_pretrain_records,
    build_pretrain_records_plus,
    build_query_vocab,
    build_search_records,
    build_search_records_plus,
    product_vocab_size,
    remap_item_ids,
    remap_term_ids,
    remap_user_ids,
    term_vocab_size,
    user_vocab_size,
)
from .vendor_loader import load_vendor

# Published / benchmark reference rows, for the report only -- never
# overwritten by a real run. See ARMS.md section 6.
REFERENCE_ROWS = {
    "unifiedssr_published_ndcg10": {
        "value": 0.9057, "metric": "ndcg10",
        "source": "UnifiedSSR's own paper, arXiv:2310.13921v1 Table 2, JDsearch search",
        "note": "leading hypothesis: this is test_neg=True (rank against the sampled "
                "candidate set only), UnifiedSSR's own default -- see ARMS.md section 3",
    },
    "unifiedssr_as_baseline_in_plus_paper_ndcg10": {
        "value": 0.1694, "metric": "ndcg10",
        "source": "UnifiedSSR+ paper (TIST 2026)'s own comparison table -- UnifiedSSR re-evaluated "
                  "as a BASELINE there, not UnifiedSSR+'s own result",
        "note": "leading hypothesis: this is test_neg=False (rank against the full product "
                "catalog), UnifiedSSR+'s own default, applied uniformly to every row of that "
                "table including the re-run UnifiedSSR baseline -- see ARMS.md section 3",
    },
    "unifiedssr_plus_published_hr10": {
        "value": 0.3796, "metric": "hr10",
        "source": "UnifiedSSR+ paper (TIST 2026), UnifiedSSR+'s own result, JDsearch search",
    },
    "unifiedssr_plus_published_ndcg10": {
        "value": 0.2811, "metric": "ndcg10",
        "source": "UnifiedSSR+ paper (TIST 2026), UnifiedSSR+'s own result, JDsearch search",
        "note": "leading hypothesis: this is test_neg=False (rank against the full "
                "product catalog), same table/protocol as the 0.1694 UnifiedSSR-baseline "
                "row above -- see ARMS.md section 3",
    },
    "benchmark_out_of_user_popularity": {"value": 0.3351, "metric": "mrr200", "source": "benchmark (reproduced)"},
    "benchmark_in_user_memory_tiebreak_popularity": {"value": 0.3942, "metric": "mrr200", "source": "benchmark (reproduced)"},
    "benchmark_memory_drop_24h_before_test": {"value": 0.3524, "metric": "mrr200", "source": "benchmark (reproduced)"},
    "benchmark_memory_only_dedup_same_day": {"value": 0.1470, "metric": "mrr200", "source": "benchmark (reproduced)"},
    "mai_published": {"value": 0.2672, "metric": "mrr200", "source": "published (MAI/JDsearch paper)"},
    "tem_published": {"value": 0.2229, "metric": "mrr200", "source": "published (MAI/JDsearch paper)"},
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["ussr", "ussr_plus"], required=True)
    p.add_argument("--data_dir", type=Path, default=None, help="JDsearch build/v1 directory")
    p.add_argument("--smoke", action="store_true", help="run on a synthetic fixture, few epochs only")
    p.add_argument("--protocol", choices=["a", "b", "both"], default="both")
    p.add_argument("--test_neg", choices=["on", "off", "both"], default="both",
                   help="Protocol A: rank vs. sampled negatives only (on) or the full catalog (off)")
    p.add_argument("--eval_mode", choices=["full", "out_of_user", "both"], default="full")
    p.add_argument("--history_limit", type=int, default=50)
    p.add_argument("--num_epoch", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--test_batch_size", type=int, default=32)
    p.add_argument("--corr_factor", type=float, default=0.0,
                   help="0 (this harness's default) skips the sub-sequence correlation loss; "
                        "0.1 matches both vendored repos' own paper default (Protocol A only -- "
                        "Protocol B's custom scorer does not support corr_factor>0, see harness.py)")
    p.add_argument("--verify_sha256", action="store_true", default=True)
    p.add_argument("--no_verify_sha256", dest="verify_sha256", action="store_false")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--print_every", type=int, default=200,
                   help="log it/s + loss + ETA every N training steps (passed to the vendored run_epoch)")
    p.add_argument("--rank_output", type=Path, default=None,
                   help="if set (requires --protocol b or both, --eval_mode full or both), write "
                        "Protocol B's per-query rank parquet (session_id, user_key, rank, missing) "
                        "to this local path -- one row per session, including sessions this run "
                        "could not score at all (missing=True, rank=null). With --checkpoint_dir set, "
                        "this is overwritten after every epoch instead of once at the very end.")
    p.add_argument("--metrics_output", type=Path, default=None,
                   help="requires --checkpoint_dir. Overwritten after every epoch with that epoch's "
                        "eval metrics (protocol_a/protocol_b summaries, epoch number) as JSON.")
    p.add_argument("--checkpoint_dir", type=Path, default=None,
                   help="if set, save a checkpoint (model + optimizer + NoamOpt step) to "
                        "<checkpoint_dir>/epoch_<N>.pt after every epoch, and re-run eval + refresh "
                        "--rank_output/--metrics_output with that epoch's results, instead of waiting "
                        "for the full --num_epoch run to finish")
    p.add_argument("--resume_from", type=Path, default=None,
                   help="resume training from a specific checkpoint .pt file written by a previous "
                        "--checkpoint_dir run; continues at checkpoint_epoch + 1 through --num_epoch "
                        "with the NoamOpt step counter carried over, so the warmup/decay schedule "
                        "stays continuous instead of restarting at step 0")
    return p.parse_args(argv)


def _build_records(model: str, examples):
    """Builds TRAINING records -- strictly history-prefix next-item
    prediction (`build_pretrain_records*`), never touching
    sessions.parquet's `candidates`/`candidate_labels`/current
    `query_terms` (see that function's docstring for the leak this
    replaced, confirmed 2026-12-22). Eval records, which DO need the
    session's own held-out candidate, are built separately in
    `_run_regime` via `build_search_records*`, unchanged.
    """
    if model == "ussr":
        return build_pretrain_records(examples), None
    vocab = build_query_vocab(examples)
    return build_pretrain_records_plus(examples, vocab), vocab


def _write_rank_output(path: Path, rank_rows: list[dict], user_id_map_inverse: dict, tables, seed: int) -> int:
    """Writes Protocol B's per-query rank parquet (see --rank_output's
    help) to `path`: one row per `rank_rows` entry (already-scored
    sessions) plus one `missing=True` row per session in `tables.sessions`
    that isn't in `rank_rows` at all (filtered out upstream -- no query,
    no query-bearing history, no positive candidate, or <2 candidates).
    Returns the row count written, for the caller's own log line.
    """
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    scored_ids = {r["session_id"] for r in rank_rows}
    rows = [
        {
            "session_id": int(r["session_id"]),
            "user_key": user_id_map_inverse.get(r["user_key"], r["user_key"]),
            "rank": int(r["rank"]),
            "missing": False,
        }
        for r in rank_rows
    ]
    # Reconcile against every session build.py assigned an id to (its session_id IS the
    # 0-based row index of the original behavior file, carried straight through into
    # sessions.parquet -- no translation needed here), so a session this run couldn't
    # score still gets exactly one row, flagged missing instead of silently vanishing.
    for sid, ukey in zip(tables.sessions["session_id"], tables.sessions["user_key"]):
        if sid not in scored_ids:
            rows.append({"session_id": int(sid), "user_key": ukey, "rank": None, "missing": True})

    df = pd.DataFrame(rows, columns=["session_id", "user_key", "rank", "missing"])
    df["session_id"] = df["session_id"].astype("int64")
    df["rank"] = df["rank"].astype("Int64")  # nullable int: missing rows have no rank

    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    table = table.replace_schema_metadata(
        {
            b"tie_break_rule": (
                f"rank is 1-indexed and is the best (lowest) rank among a session's "
                f"label>0 candidates; ties broken by a uniform jitter in [-1e-6, 1e-6) "
                f"from numpy.random.default_rng(seed={seed} + i) (i = that session's "
                f"0-based index in Protocol B's eval iteration order), added to the raw "
                f"score before the descending sort that assigns rank."
            ).encode(),
            b"missing_denominator_note": (
                b"missing=True rows have rank=null and were never scored (filtered "
                b"upstream: no query, no query-bearing history, no positive candidate, "
                b"or <2 candidates) -- exclude them from any rank-based metric's "
                b"denominator."
            ),
        }
    )
    pq.write_table(table, path)
    return len(df)


def _run_regime(
    vm, model: str, train_examples, eval_examples, vocab: VocabSizes, args,
    regime_name: str = "full", rank_sink: list | None = None,
    user_id_map_inverse: dict | None = None, tables=None,
) -> dict:
    train_records, qvocab_train = _build_records(model, train_examples)
    eval_records, _ = (
        (build_search_records(eval_examples), None)
        if model == "ussr"
        else (build_search_records_plus(eval_examples, qvocab_train), qvocab_train)
    )
    train_by_session = {r["session_id"]: r for r in train_records}
    eval_by_session = {r["session_id"]: r for r in eval_records}
    pairs = [
        (ex, eval_by_session[ex.session_id])
        for ex in eval_examples
        if ex.session_id in eval_by_session
    ]

    model_args = build_args(
        model, vocab, overrides={"corr_factor": args.corr_factor, "print_every": args.print_every}
    )

    def run_eval(trained_model, epoch_idx: int | None) -> dict:
        """One eval pass (both protocols, as configured) against
        `trained_model`'s CURRENT weights. Called once after the full
        --num_epoch run normally, or after every epoch when
        --checkpoint_dir is set (via on_epoch_end below).
        """
        epoch_report: dict = {}
        if args.protocol in ("a", "both"):
            protocol_a = {}
            test_neg_values = {"on": [True], "off": [False], "both": [True, False]}[args.test_neg]
            for test_neg in test_neg_values:
                protocol_a[str(test_neg)] = evaluate_protocol_a(
                    vm, trained_model, eval_records, model_args, test_neg=test_neg,
                    batch_size=args.test_batch_size, device=args.device,
                )
            epoch_report["protocol_a"] = protocol_a

        if args.protocol in ("b", "both"):
            eval_start = time.time()
            epoch_rank_rows: list = []
            metrics = evaluate_protocol_b(
                vm, trained_model, pairs, model_args, device=args.device, tie_break_seed=args.seed,
                rank_sink=epoch_rank_rows,
            )
            epoch_report["protocol_b"] = {
                "eval_sec": time.time() - eval_start,
                **aggregate_b(metrics),
                "_metrics": metrics,  # kept for cross-regime paired bootstrap; stripped before printing
            }
            if rank_sink is not None:
                for row in epoch_rank_rows:
                    row["regime"] = regime_name
                rank_sink.extend(epoch_rank_rows)
            if args.rank_output is not None and args.checkpoint_dir is not None:
                n = _write_rank_output(args.rank_output, epoch_rank_rows, user_id_map_inverse, tables, args.seed)
                print(f"[rank_output] epoch={epoch_idx} wrote {n} rows to {args.rank_output}", file=sys.stderr, flush=True)

        if epoch_idx is not None:
            epoch_report["epoch"] = epoch_idx
            if args.metrics_output is not None:
                metrics_only = dict(epoch_report)
                pb = metrics_only.get("protocol_b")
                if pb is not None:
                    metrics_only["protocol_b"] = {k: v for k, v in pb.items() if k != "_metrics"}
                args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
                args.metrics_output.write_text(json.dumps({"regime": regime_name, **metrics_only}, indent=2, default=str))
            pb = epoch_report.get("protocol_b")
            summary = f"mrr={pb['mrr']:.4f} p1={pb['p1']:.4f} ndcg10={pb['ndcg10']:.4f}" if pb else "(protocol_b not run)"
            print(f"[epoch_checkpoint] regime={regime_name} epoch={epoch_idx} {summary}", flush=True)

        return epoch_report

    last_epoch_report: dict = {}

    def on_epoch_end(trained_model, epoch_idx: int) -> None:
        nonlocal last_epoch_report
        last_epoch_report = run_eval(trained_model, epoch_idx)

    train_result = train_model(
        vm, train_records, model_args, num_epoch=args.num_epoch, batch_size=args.batch_size,
        device=args.device, seed=args.seed,
        checkpoint_dir=args.checkpoint_dir, resume_from=args.resume_from,
        on_epoch_end=on_epoch_end if args.checkpoint_dir is not None else None,
    )
    trained_model = train_result["model"]

    regime_report: dict = {
        "train_n_records": len(train_records),
        "train_epochs": train_result["epochs"],
        "train_start_epoch": train_result["start_epoch"],
        "train_steps": train_result["steps"],
        "train_sec_per_step": train_result["sec_per_step"],
    }

    # With --checkpoint_dir, on_epoch_end already ran eval (incl. the final epoch) and
    # wrote rank_output/metrics_output per epoch -- reuse its last result rather than
    # evaluating the same final model a second time.
    regime_report.update(last_epoch_report if args.checkpoint_dir is not None else run_eval(trained_model, None))

    return regime_report


def main(argv=None, rank_sink: list | None = None) -> dict:
    """`rank_sink`, if given, is appended in place with one row per
    scored session under Protocol B -- `{session_id, user_key, rank,
    regime}`, `rank` 1-indexed and equal to the best rank among that
    session's label>0 candidates -- for callers that want the raw
    per-query ranking (e.g. the `--rank_output` parquet export). It is
    never part of the returned/printed report.
    """
    args = parse_args(argv)
    from .progress_log import install_progress_logging
    install_progress_logging(args.num_epoch, args.print_every)
    vm = load_vendor(args.model)

    if args.rank_output is not None and rank_sink is None:
        rank_sink = []

    if args.smoke:
        args.num_epoch = min(args.num_epoch, 2)
        tmp = tempfile.mkdtemp(prefix="unifiedssr_smoke_")
        from whh.baselines.unifiedssr.fixtures.make_fixture import make as make_fixture

        make_fixture(Path(tmp), seed=args.seed)
        args.data_dir = Path(tmp)
        args.verify_sha256 = False
        print(f"[smoke] synthetic fixture written to {tmp} -- not real data", file=sys.stderr)

    if args.data_dir is None:
        raise SystemExit("--data_dir is required unless --smoke is set")

    tables = load_tables(args.data_dir, verify=args.verify_sha256)
    examples = build_examples(tables, history_limit=args.history_limit)
    examples, user_id_map = remap_user_ids(examples)
    user_id_map_inverse = {v: k for k, v in user_id_map.items()}
    # Dense-remap item/term ids too: both are raw sparse ids on real data (schema.py), and
    # the old max(id)+1 vocab-size convention sized p_embed/q_t_embed by the raw id range
    # instead of the actual distinct count, which OOM'd the GPU during model.to(device).
    examples, item_id_map = remap_item_ids(examples)
    examples, _term_id_map = remap_term_ids(examples)

    vocab = VocabSizes(
        user_vocab=user_vocab_size(examples),
        product_vocab=product_vocab_size(examples),
        term_vocab=term_vocab_size(examples),
        query_vocab=0,  # filled in per-regime once the query vocab for that regime's training set is built
    )
    # UnifiedSSR+'s q_embed vocab is sized from ALL examples up front (train+eval share one
    # vocabulary; an eval-only query that never appeared in training gets a fresh id, same as
    # any out-of-vocabulary handling the vendored model.py itself has none of -- ARMS.md note).
    vocab.query_vocab = build_query_vocab(examples).size

    report: dict = {"model": args.model, "smoke": args.smoke, "protocol": args.protocol, "regimes": {}}

    if args.eval_mode in ("full", "both"):
        report["regimes"]["full"] = _run_regime(
            vm, args.model, examples, examples, vocab, args, regime_name="full", rank_sink=rank_sink,
            user_id_map_inverse=user_id_map_inverse, tables=tables,
        )

    if args.eval_mode in ("out_of_user", "both"):
        groups = user_split_groups(tables.sessions, seed=args.seed)
        # user_split_groups keys by the *original* user_key (string); remap through user_id_map.
        train_ids = {user_id_map[u] for u in groups["train"] if u in user_id_map}
        held_ids = {user_id_map[u] for u in (groups["dev"] | groups["test"]) if u in user_id_map}
        train_examples = [ex for ex in examples if ex.user_key in train_ids]
        eval_examples = [ex for ex in examples if ex.user_key in held_ids]
        # Hard anti-leakage assertion (2026-12-22 PI direction, after the
        # build_search_records/sessions.parquet leak): fail loudly, don't
        # silently run, if a session ever ends up on both sides of the split.
        train_session_ids = {ex.session_id for ex in train_examples}
        eval_session_ids = {ex.session_id for ex in eval_examples}
        overlap = train_session_ids & eval_session_ids
        assert not overlap, (
            f"out_of_user split leaked {len(overlap)} session(s) into both train and "
            f"eval (train_sessions ∩ eval_sessions must be empty): {sorted(overlap)[:10]}"
        )
        report["regimes"]["out_of_user"] = _run_regime(
            vm, args.model, train_examples, eval_examples, vocab, args,
            regime_name="out_of_user", rank_sink=rank_sink,
            user_id_map_inverse=user_id_map_inverse, tables=tables,
        )

    # cross-regime paired bootstrap only makes sense if both regimes ran with protocol b
    for regime in report["regimes"].values():
        pb = regime.get("protocol_b")
        if pb is not None:
            pb.pop("_metrics")  # drop the raw per-session list from the printed report

    report["reference_rows"] = REFERENCE_ROWS
    if args.smoke:
        report["note"] = "SMOKE RUN on synthetic fixture data -- not a real result"

    # With --checkpoint_dir, _run_regime's on_epoch_end already wrote --rank_output fresh
    # after the last epoch (and every epoch before it) -- writing it again here from the
    # same rank_sink would just be a redundant, stale-by-construction (same data) rewrite.
    if args.rank_output is not None and args.checkpoint_dir is None:
        if "full" not in report["regimes"]:
            raise SystemExit("--rank_output requires --eval_mode full or both (only the 'full' regime is exported)")
        scored_rows = [r for r in (rank_sink or []) if r["regime"] == "full"]
        n = _write_rank_output(args.rank_output, scored_rows, user_id_map_inverse, tables, args.seed)
        print(f"[rank_output] wrote {n} rows to {args.rank_output}", file=sys.stderr)

    print(json.dumps(report, indent=2, default=str))
    return report


if __name__ == "__main__":
    main()
