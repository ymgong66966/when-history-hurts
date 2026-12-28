"""Strict `first_positive_rank` GPU DCN-v2 (WWW 2021) & CatBoost YetiRank trainers and locked scorers for Instacart."""
from __future__ import annotations

import math
import os
import random
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from whh.baselines.tabular.catboost_yetirank import CATBOOST_GPU_MAX_GROUP_SIZE
from whh.baselines.tabular.dcn_v2 import DCNv2Ranker
from whh.baselines.tabular.instacart.features import CompactInstacartSplit
from whh.baselines.tabular.instacart.metrics import (
    compute_session_ranks_and_analytic_matrices,
    evaluate_instacart_scores,
)


def read_cgroup_memory_gib() -> dict[str, float | int | None]:
    """Read container cgroup v2 memory usage (NEVER `/proc/meminfo`, per `cluster-job-protocol` §1)."""
    out: dict[str, float | int | None] = {"current_gib": None, "max_gib": None, "oom_max_events": None}
    try:
        if os.path.exists("/sys/fs/cgroup/memory.current"):
            cur = int(open("/sys/fs/cgroup/memory.current", "r", encoding="utf-8").read().strip())
            out["current_gib"] = round(cur / (1024.0**3), 3)
        if os.path.exists("/sys/fs/cgroup/memory.max"):
            raw_m = open("/sys/fs/cgroup/memory.max", "r", encoding="utf-8").read().strip()
            if raw_m.isdigit():
                out["max_gib"] = round(int(raw_m) / (1024.0**3), 3)
        if os.path.exists("/sys/fs/cgroup/memory.events"):
            for ln in open("/sys/fs/cgroup/memory.events", "r", encoding="utf-8"):
                parts = ln.strip().split()
                if len(parts) == 2 and parts[0] == "max":
                    out["oom_max_events"] = int(parts[1])
    except Exception:
        pass
    return out


class DenseInstacartTensorSplit:
    """Contiguous `(N, K, 37)` standardized tensor pack with single `first_gold_idx` target per session."""

    def __init__(
        self,
        split: CompactInstacartSplit,
        mean_37: np.ndarray,
        std_37: np.ndarray,
        device: str | torch.device = "cpu",
    ) -> None:
        self.n_sessions = split.n_sessions
        self.n_cands = split.n_cands
        self.device = torch.device(device)

        n, k, d = split.x37.shape
        x_std_np = np.empty((n, k, d), dtype=np.float32)
        m_b = mean_37.reshape(1, 1, 37).astype(np.float32)
        s_b = std_37.reshape(1, 1, 37).astype(np.float32)
        chunk = 16384
        for st in range(0, n, chunk):
            en = min(n, st + chunk)
            x_std_np[st:en] = (split.x37[st:en] - m_b) / s_b

        self.x_std = torch.from_numpy(x_std_np).to(self.device)
        self.bp = torch.from_numpy(split.base_prior.astype(np.float32, copy=False)).to(self.device)
        self.first_gold_idx = torch.from_numpy(split.first_gold_idx.astype(np.int64, copy=False)).to(self.device)


def first_positive_listwise_ce_loss(
    logits: torch.Tensor,
    delta: torch.Tensor,
    first_gold_idx: torch.Tensor,
    hn_weight: float = 0.0,
    hn_margin: float = 0.4,
    l2_delta_weight: float = 1e-4,
) -> torch.Tensor:
    """Listwise Cross-Entropy against `first_gold_idx` (+ optional Top-3 Hard-Negative Margin & delta L2).

    Bit-for-bit identical to `masked_listwise_ce_loss` in `baselines/tabular_v2/dcn_v2.py`.
    """
    ce_loss = F.cross_entropy(logits, first_gold_idx, reduction="mean")
    total_loss = ce_loss

    bsz, k_cands = logits.shape
    if hn_weight > 0.0 and k_cands > 1:
        gold_logit = logits.gather(1, first_gold_idx.unsqueeze(1))
        neg_logits = logits.clone()
        neg_logits.scatter_(1, first_gold_idx.unsqueeze(1), -1e9)
        k_max = min(3, k_cands - 1)
        topk_neg = torch.topk(neg_logits, k=k_max, dim=-1).values
        margins = F.softplus(hn_margin - (gold_logit - topk_neg)).mean(dim=-1)
        total_loss = total_loss + hn_weight * margins.mean()

    if l2_delta_weight > 0.0:
        total_loss = total_loss + l2_delta_weight * delta.square().mean(dim=-1).mean()

    return total_loss


@torch.inference_mode()
def predict_dcn_v2_instacart(
    model: DCNv2Ranker,
    tensor_split: DenseInstacartTensorSplit,
    chunk_sessions: int = 4096,
) -> np.ndarray:
    """Predict `(N, K)` float32 candidate score matrix across an entire split."""
    was_training = model.training
    model.eval()
    n, k = tensor_split.n_sessions, tensor_split.n_cands
    preds = np.empty((n, k), dtype=np.float32)
    for st in range(0, n, chunk_sessions):
        en = min(n, st + chunk_sessions)
        b_x = tensor_split.x_std[st:en].reshape(-1, 37)
        b_bp = tensor_split.bp[st:en].reshape(-1)
        lg, _ = model(b_x, b_bp)
        preds[st:en] = lg.reshape(en - st, k).detach().float().cpu().numpy()
    if was_training:
        model.train()
    return preds


def train_and_select_dcn_v2_instacart(
    packed_train: DenseInstacartTensorSplit,
    packed_dev: DenseInstacartTensorSplit,
    dev_split: CompactInstacartSplit,
    seed: int,
    variant: str = "proj128_dual_cross",
    epochs: int = 18,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    hn_weight: float = 0.0,
    l2_delta_weight: float = 1e-4,
    max_steps: int | None = None,
    dev_ref_mats: dict[str, np.ndarray] | None = None,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Train DCN-v2 with AdamW + cosine LR, selecting best epoch strictly on `dev5000` `first_positive_rank` MRR."""
    base_seed = 8700 + int(seed)
    torch.manual_seed(base_seed)
    np.random.seed(base_seed)
    random.seed(base_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(base_seed)

    device = packed_train.device
    model = DCNv2Ranker(in_features=37, variant=variant).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    n_train = packed_train.n_sessions
    k_cands = packed_train.n_cands
    steps_per_epoch = math.ceil(n_train / batch_size)
    planned_total_steps = max(1, steps_per_epoch * epochs)
    total_steps = min(planned_total_steps, max_steps) if max_steps is not None else planned_total_steps

    if dev_ref_mats is None:
        dev_ref_mats = {
            "pop": compute_session_ranks_and_analytic_matrices(dev_split, dev_split.pop_scores)["analytic_mat"],
            "bm25": compute_session_ranks_and_analytic_matrices(dev_split, dev_split.bm25_scores)["analytic_mat"],
            "mem_pop": compute_session_ranks_and_analytic_matrices(dev_split, dev_split.mem_pop_scores)["analytic_mat"],
            "mem_cnt_pop": compute_session_ranks_and_analytic_matrices(dev_split, dev_split.mem_cnt_pop_scores)["analytic_mat"],
        }

    best_dev_mrr = -1.0
    best_epoch = 1
    best_state: dict[str, torch.Tensor] | None = None
    best_dev_summary: dict[str, Any] | None = None
    epoch_history: list[dict[str, Any]] = []

    t0 = time.time()
    step = 0
    step1_ms: float | None = None
    steady_step_times: list[float] = []
    stop_early = False

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        order = list(range(n_train))
        random.Random(base_seed * 31 + ep).shuffle(order)
        order_t = torch.tensor(order, dtype=torch.long, device=device)

        running_loss = 0.0
        n_batches = 0
        for b_start in range(0, n_train, batch_size):
            if max_steps is not None and step >= max_steps:
                stop_early = True
                break
            t_step = time.perf_counter()
            b_idx = order_t[b_start : min(n_train, b_start + batch_size)]
            bsz = int(b_idx.shape[0])
            x_flat = packed_train.x_std[b_idx].reshape(bsz * k_cands, 37)
            bp_flat = packed_train.bp[b_idx].reshape(bsz * k_cands)
            golds = packed_train.first_gold_idx[b_idx]

            optimizer.zero_grad(set_to_none=True)
            lg_flat, dl_flat = model(x_flat, bp_flat)
            logits = lg_flat.reshape(bsz, k_cands)
            delta = dl_flat.reshape(bsz, k_cands)

            loss = first_positive_listwise_ce_loss(
                logits=logits,
                delta=delta,
                first_gold_idx=golds,
                hn_weight=hn_weight,
                l2_delta_weight=l2_delta_weight,
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            prog = step / float(total_steps)
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            optimizer.step()
            if device.type == "cuda" and step < 20:
                torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t_step) * 1000.0

            step += 1
            if step == 1:
                step1_ms = round(dt_ms, 2)
            elif step <= 20:
                steady_step_times.append(dt_ms)

            running_loss += float(loss.item())
            n_batches += 1

            if step == 20 and steady_step_times:
                mean_steady_ms = float(np.mean(steady_step_times))
                gpu_mb = (
                    round(torch.cuda.max_memory_allocated(device) / (1024.0**2), 1)
                    if device.type == "cuda"
                    else 0.0
                )
                log_fn(
                    f"  [DCN-v2 {variant} s{seed} throughput] step1_cold={step1_ms:.2f}ms | "
                    f"steps2..20_steady={mean_steady_ms:.2f}ms/step ({batch_size * 1000.0 / max(1e-3, mean_steady_ms):,.0f} sess/s) | "
                    f"gpu_max_alloc={gpu_mb}MB"
                )

            if step % 200 == 0 or step == total_steps:
                elapsed = max(1e-3, time.time() - t0)
                sess_per_s = (step * batch_size) / elapsed
                eta = (total_steps - step) * (elapsed / float(step))
                log_fn(
                    f"  [DCN-v2 {variant} hn={hn_weight} s{seed}] step {step}/{total_steps} | "
                    f"loss={running_loss / max(1, n_batches):.4f} | {sess_per_s:,.0f} sess/s | "
                    f"elapsed={elapsed:.1f}s | eta={eta:.1f}s"
                )

        if n_batches == 0:
            break

        dev_scores = predict_dcn_v2_instacart(model, packed_dev)
        dev_ev = evaluate_instacart_scores(dev_split, dev_scores, compute_ci=False, reference_mats=dev_ref_mats)
        dev_sum = dev_ev["summary"]
        dev_mrr = float(dev_sum["ALL"]["mrr"])
        ep_rec = dict(
            epoch=ep,
            steps_completed=step,
            train_loss=round(running_loss / max(1, n_batches), 5),
            dev5000_all_mrr=dev_mrr,
            dev5000_all_ndcg10=float(dev_sum["ALL"]["ndcg10"]),
            dev5000_trap_mrr=float(dev_sum["TRAP"]["mrr"]) if not dev_sum["TRAP"].get("empty_slice") else 0.0,
            dev5000_ties=int(dev_ev["n_ties"]),
            sec=round(time.time() - t_ep, 2),
        )
        epoch_history.append(ep_rec)
        if dev_mrr > best_dev_mrr:
            best_dev_mrr = dev_mrr
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_dev_summary = dev_sum

        log_fn(
            f"  [DCN-v2 {variant} hn={hn_weight} s{seed}] ep={ep:02d}/{epochs} "
            f"loss={ep_rec['train_loss']:.4f} dev5000_ALL(first_pos)={dev_mrr:.4f} "
            f"NDCG10={ep_rec['dev5000_all_ndcg10']:.4f} TRAP={ep_rec['dev5000_trap_mrr']:.4f} "
            f"best_ep={best_epoch} ({ep_rec['sec']:.1f}s)"
        )
        if stop_early or (max_steps is not None and step >= max_steps):
            break

    assert best_state is not None and best_dev_summary is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    final_dev_scores = predict_dcn_v2_instacart(model, packed_dev)
    return dict(
        model=model,
        best_state=best_state,
        best_epoch=best_epoch,
        best_dev5000_mrr=best_dev_mrr,
        best_dev5000_summary=best_dev_summary,
        dev_scores=final_dev_scores,
        epoch_history=epoch_history,
        n_params=n_params,
        step1_cold_ms=step1_ms,
        steps2_20_steady_ms=round(float(np.mean(steady_step_times)), 2) if steady_step_times else step1_ms,
        train_wall_sec=round(time.time() - t0, 2),
        random_seed_used=base_seed,
    )


def build_catboost_pool_arrays_instacart(
    split: CompactInstacartSplit,
    max_group_size: int = CATBOOST_GPU_MAX_GROUP_SIZE,
) -> dict[str, Any]:
    """Build deterministic `session_id`-sorted CatBoost matrices using `first_gold_idx` exclusively."""
    n_sess, k_cands, d = split.x37.shape
    if n_sess <= 0:
        raise ValueError("split must be non-empty")
    if k_cands > max_group_size:
        raise ValueError(
            f"Instacart candidate pool K={k_cands} exceeds CatBoost GPU limit {max_group_size}"
        )
    if len(set(int(x) for x in split.sids)) != n_sess:
        raise ValueError("Duplicate session_id detected; CatBoost group_id requires unique session_id per session")

    perm = sorted(range(n_sess), key=lambda idx: int(split.sids[idx]))
    perm_arr = np.asarray(perm, dtype=np.int64)
    sorted_sids = split.sids[perm_arr]
    if n_sess > 1 and not bool(np.all(np.diff(sorted_sids) > 0)):
        raise AssertionError("sorted_sids is not strictly increasing!")

    x_sorted = split.x37[perm_arr].reshape(n_sess * k_cands, d).astype(np.float32, copy=False)
    y_mat = np.zeros((n_sess, k_cands), dtype=np.float32)
    sorted_golds = split.first_gold_idx[perm_arr]
    y_mat[np.arange(n_sess), sorted_golds] = 1.0
    y_sorted = y_mat.reshape(n_sess * k_cands)
    gid_sorted = np.repeat(sorted_sids.astype(np.int64), k_cands)

    if gid_sorted.size > 1 and not bool(np.all(np.diff(gid_sorted) >= 0)):
        raise AssertionError("group_id array is not monotonically non-decreasing!")

    return dict(
        X=x_sorted,
        y=y_sorted,
        group_id=gid_sorted,
        perm=perm,
        n_sessions=n_sess,
        n_cands=k_cands,
        max_group_size_used=k_cands,
    )


def restore_catboost_scores_instacart(
    flat_preds_sorted: np.ndarray,
    n_sessions: int,
    n_cands: int,
    perm: list[int],
) -> np.ndarray:
    """Restore `(n_sessions, n_cands)` float32 score matrix in exact original session ordering."""
    preds = np.asarray(flat_preds_sorted, dtype=np.float32)
    if preds.shape[0] != n_sessions * n_cands:
        raise ValueError(f"Flat predictions length {preds.shape[0]} != {n_sessions * n_cands}")
    sorted_mat = preds.reshape(n_sessions, n_cands)
    restored = np.empty_like(sorted_mat)
    for sorted_pos, orig_idx in enumerate(perm):
        restored[orig_idx] = sorted_mat[sorted_pos]
    return restored


def train_and_select_catboost_yetirank_instacart(
    train_split: CompactInstacartSplit,
    dev_split: CompactInstacartSplit,
    seed: int,
    out_dir: str,
    depths: tuple[int, ...] = (6, 8),
    iterations: int = 2500,
    eval_checkpoints: tuple[int, ...] = (500, 1000, 1500, 2000, 2500),
    learning_rate: float = 0.05,
    task_type: str = "GPU",
    dev_ref_mats: dict[str, np.ndarray] | None = None,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Train CatBoost YetiRank across `depths`, selecting `ntree_end` strictly on `dev5000` `first_positive_rank`."""
    from catboost import CatBoostRanker, Pool

    os.makedirs(out_dir, exist_ok=True)
    random_seed = 8600 + int(seed)
    t_prep = time.time()
    tr_mat = build_catboost_pool_arrays_instacart(train_split)
    dv_mat = build_catboost_pool_arrays_instacart(dev_split)
    log_fn(
        f"[CatBoost s{seed}] Pools prepared in {time.time() - t_prep:.1f}s | "
        f"train={tr_mat['X'].shape}, dev5000={dv_mat['X'].shape}, K={tr_mat['max_group_size_used']} (<= {CATBOOST_GPU_MAX_GROUP_SIZE})"
    )

    if dev_ref_mats is None:
        dev_ref_mats = {
            "pop": compute_session_ranks_and_analytic_matrices(dev_split, dev_split.pop_scores)["analytic_mat"],
            "bm25": compute_session_ranks_and_analytic_matrices(dev_split, dev_split.bm25_scores)["analytic_mat"],
            "mem_pop": compute_session_ranks_and_analytic_matrices(dev_split, dev_split.mem_pop_scores)["analytic_mat"],
            "mem_cnt_pop": compute_session_ranks_and_analytic_matrices(dev_split, dev_split.mem_cnt_pop_scores)["analytic_mat"],
        }

    train_pool = Pool(data=tr_mat["X"], label=tr_mat["y"], group_id=tr_mat["group_id"])
    dev_X_pool = Pool(data=dv_mat["X"])

    valid_ckpts = tuple(sorted({min(iterations, int(c)) for c in eval_checkpoints if int(c) > 0} | {int(iterations)}))
    results_by_depth: dict[int, dict[str, Any]] = {}

    for depth in depths:
        t0 = time.time()
        loss_fn = "YetiRank:hints=skip_train~true" if task_type == "GPU" else "YetiRank"
        verbose_step = max(1, min(200, iterations))
        cb_params: dict[str, Any] = dict(
            loss_function=loss_fn,
            iterations=int(iterations),
            learning_rate=learning_rate,
            depth=int(depth),
            random_seed=random_seed,
            task_type=task_type,
            use_best_model=False,
            verbose=verbose_step,
        )
        if task_type == "GPU":
            cb_params["metric_period"] = verbose_step

        log_fn(f"  [CatBoost YetiRank depth={depth} s{seed}] fitting {iterations} trees on {task_type}...")
        ranker = CatBoostRanker(**cb_params)
        ranker.fit(train_pool)
        fit_sec = round(time.time() - t0, 2)

        cbm_path = os.path.join(out_dir, f"catboost_d{int(depth)}_s{seed}.cbm")
        ranker.save_model(cbm_path)

        ckpt_curve: list[dict[str, Any]] = []
        best_ntree = valid_ckpts[-1]
        best_dev_mrr = -1.0
        best_dev_summary: dict[str, Any] | None = None
        best_dev_scores: np.ndarray | None = None

        for nt in valid_ckpts:
            raw_dv = ranker.predict(dev_X_pool, ntree_end=int(nt))
            dv_scores = restore_catboost_scores_instacart(
                raw_dv, dv_mat["n_sessions"], dv_mat["n_cands"], dv_mat["perm"]
            )
            dv_ev = evaluate_instacart_scores(dev_split, dv_scores, compute_ci=False, reference_mats=dev_ref_mats)
            dv_sum = dv_ev["summary"]
            mrr_v = float(dv_sum["ALL"]["mrr"])
            trap_v = float(dv_sum["TRAP"]["mrr"]) if not dv_sum["TRAP"].get("empty_slice") else 0.0
            ckpt_curve.append(
                dict(
                    ntree_end=int(nt),
                    dev5000_all_mrr=mrr_v,
                    dev5000_all_ndcg10=float(dv_sum["ALL"]["ndcg10"]),
                    dev5000_trap_mrr=trap_v,
                    dev5000_ties=int(dv_ev["n_ties"]),
                )
            )
            log_fn(
                f"  [CatBoost YetiRank depth={depth} s{seed}] ntree={nt:4d}: "
                f"dev5000_ALL(first_pos)={mrr_v:.4f} NDCG10={dv_sum['ALL']['ndcg10']:.4f} "
                f"TRAP={trap_v:.4f} ties={dv_ev['n_ties']}"
            )
            if mrr_v > best_dev_mrr:
                best_dev_mrr = mrr_v
                best_ntree = int(nt)
                best_dev_summary = dv_sum
                best_dev_scores = dv_scores

        assert best_dev_scores is not None and best_dev_summary is not None
        try:
            feat_imp = [round(float(v), 5) for v in ranker.get_feature_importance(type="PredictionValuesChange")]
        except Exception:
            feat_imp = []

        results_by_depth[int(depth)] = dict(
            depth=int(depth),
            cbm_path=cbm_path,
            random_seed_used=random_seed,
            iterations_trained=int(iterations),
            learning_rate=learning_rate,
            best_ntree_on_dev5000=best_ntree,
            best_dev5000_mrr=best_dev_mrr,
            best_dev5000_summary=best_dev_summary,
            checkpoint_curve=ckpt_curve,
            dev_scores=best_dev_scores,
            feature_importance=feat_imp,
            fit_wall_sec=fit_sec,
        )
        del ranker

    audit = dict(
        catboost_gpu_limit=CATBOOST_GPU_MAX_GROUP_SIZE,
        train_group_size=tr_mat["max_group_size_used"],
        train_truncated_sessions=0,
        dev5000_group_size=dv_mat["max_group_size_used"],
    )
    del train_pool, dev_X_pool, tr_mat, dv_mat
    return dict(
        seed=int(seed),
        random_seed_used=random_seed,
        group_size_audit=audit,
        by_depth=results_by_depth,
    )


def score_locked_catboost_model(
    cbm_path: str,
    split: CompactInstacartSplit,
    best_ntree: int,
) -> np.ndarray:
    """Single-shot scoring of a locked `.cbm` model at frozen `ntree_end = best_ntree`."""
    from catboost import CatBoostRanker, Pool

    mat = build_catboost_pool_arrays_instacart(split)
    pool = Pool(data=mat["X"])
    ranker = CatBoostRanker()
    ranker.load_model(cbm_path)
    raw = ranker.predict(pool, ntree_end=int(best_ntree))
    return restore_catboost_scores_instacart(raw, mat["n_sessions"], mat["n_cands"], mat["perm"])


def score_locked_dcn_v2_checkpoint(
    state_dict: dict[str, torch.Tensor],
    variant: str,
    split: CompactInstacartSplit,
    mean_37: np.ndarray,
    std_37: np.ndarray,
    device: str = "cpu",
) -> np.ndarray:
    """Single-shot scoring of a locked DCN-v2 `state_dict` checkpoint."""
    tensor_split = DenseInstacartTensorSplit(split, mean_37, std_37, device=device)
    model = DCNv2Ranker(in_features=37, variant=variant).to(device)
    model.load_state_dict({k: v.to(device) for k, v in state_dict.items()})
    model.eval()
    return predict_dcn_v2_instacart(model, tensor_split)
