# english_bench/build/v2 four-arm training (no-hist / Single-List / Separate-Simplex MoE /
# Logit-Space MoE). Single-candidate independent encoding (bge-reranker-v2-m3 AutoModel, cls-token
# pooling), K=50 fixed candidate pool (no subsampling needed -- this dataset's pool is small).
# STRICTLY locked dev5000 (5,000 sessions) ONLY. NEVER touch dev_holdout (20,384) or test (24,873).
import argparse, datetime, gc, json, math, os, random, subprocess, time
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from whh.models.moe_ablations.instacart_bge.common import (
    EBLogitSpaceMoEHead, EBSeparateSimplexMoEHead,
    cgroup_mem_gb, compute_rerank_loss, summarize_dev5000, zero_history_cols,
)
from whh import config as whh_config

ap = argparse.ArgumentParser()
ap.add_argument('--arm', required=True, choices=['no_hist', 'single_list', 'separate_moe', 'logit_moe'])
ap.add_argument('--seed', required=True, type=int)
ap.add_argument('--cache-dir', default='/tmp/eb_cache')
ap.add_argument('--model-dir', required=True)
ap.add_argument('--out-dir', required=True)
ap.add_argument('--artifact-uri', required=True)
ap.add_argument('--max-ex', type=int, default=0)  # 0 = full 202,167; smoke-test uses a small number
ap.add_argument('--max-dev-eval', type=int, default=0)  # 0 = full locked 5000; smoke-test only, never for real runs
args = ap.parse_args()

DEVICE = torch.device('cuda:0')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

T0 = time.time()
os.makedirs(args.out_dir, exist_ok=True)
LOG_PATH = f'{args.out_dir}/progress.log'


def artifact_push(lp, rn):
    whh_config.publish_artifact(lp, f'{args.artifact_uri}/{rn}', check=True)


def log(msg, push=False):
    ts = datetime.datetime.now(datetime.timezone.utc).strftime('%H:%M:%S UTC')
    line = f'[{ts} | +{round(time.time()-T0, 1)}s] {msg}'
    print(line, flush=True)
    with open(LOG_PATH, 'a') as fh:
        fh.write(line + '\n')
    if push:
        whh_config.publish_artifact(LOG_PATH, f'{args.artifact_uri}/progress.log', check=False)


open(LOG_PATH, 'w').close()

MAX_LEN = 96

cfg = dict(
    track='english_bench_v2', arm=args.arm, seed=args.seed, max_ex=args.max_ex,
    features='18d strictly LOUO causal (Instacart): see common_eb.py header for layout',
    head=('EBSeparateSimplexMoEHead (negative-control ablation)' if args.arm == 'separate_moe' else
          f'EBLogitSpaceMoEHead(force_single_list={args.arm in ("no_hist", "single_list")})'),
    no_hist_cols_zeroed=(args.arm == 'no_hist'),
    backbone=args.model_dir,
    eval_split='STRICTLY locked dev5000 (5,000 sessions) ONLY; dev_holdout (20,384) & test (24,873) UNTOUCHED',
    started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
)
json.dump(cfg, open(f'{args.out_dir}/config.json', 'w'), indent=2)
artifact_push(f'{args.out_dir}/config.json', 'config.json')
log(f'=== Starting english_bench_v2 [arm={args.arm} seed={args.seed}] on {torch.cuda.get_device_name(0)} (cgroup={cgroup_mem_gb()}GB) ===', push=True)

train_cache = torch.load(f'{args.cache_dir}/train_202k_cache.pt', weights_only=False)
dev_cache = torch.load(f'{args.cache_dir}/dev5000_cache.pt', weights_only=False)
N_TRAIN_FULL = len(train_cache['sids'])
N_DEV_FULL = len(dev_cache['sids'])
assert N_DEV_FULL == 5000, f'FATAL: dev5000 cache has {N_DEV_FULL} sessions, expected 5000'
N_DEV = args.max_dev_eval if args.max_dev_eval > 0 else N_DEV_FULL
if args.max_dev_eval > 0:
    log(f'SMOKE TEST: throttling dev5000 eval to {N_DEV}/{N_DEV_FULL} rows (--max-dev-eval); never use this for real runs.', push=True)
log(f'Loaded train={N_TRAIN_FULL} dev5000={N_DEV_FULL} (evaluating {N_DEV}), cgroup={cgroup_mem_gb()}GB', push=True)

# Text lookups: titles (item_key -> title) and queries (session_id -> query). Strictly whitelisted
# columns only (NEVER product_key; NEVER cls/trap/n_positives_in_memory).
EB_DIR = str(whh_config.data_path('english_bench', 'build', 'v2'))
for fn in ('items.parquet', 'sessions.parquet'):
    lp = f'{args.cache_dir}/{fn}'
    if not os.path.exists(lp):
        whh_config.publish_artifact(f'{EB_DIR}/{fn}', lp, check=True)

ITEM_TITLE = {}
for b in pq.ParquetFile(f'{args.cache_dir}/items.parquet').iter_batches(columns=['item_key', 'title'], batch_size=50000):
    for k, t in zip(b.column('item_key').to_pylist(), b.column('title').to_pylist()):
        ITEM_TITLE[k] = t or ''
SESS_QUERY = {}
for b in pq.ParquetFile(f'{args.cache_dir}/sessions.parquet').iter_batches(columns=['session_id', 'query'], batch_size=100000):
    for sid, q in zip(b.column('session_id').to_pylist(), b.column('query').to_pylist()):
        SESS_QUERY[sid] = q or ''
log(f'Loaded {len(ITEM_TITLE)} item titles and {len(SESS_QUERY)} session queries.', push=True)

tok = AutoTokenizer.from_pretrained(args.model_dir)

SEED_BASE = 30000 + args.seed * 151
torch.manual_seed(SEED_BASE)
np.random.seed(SEED_BASE)
random.seed(SEED_BASE)


class EBReranker(nn.Module):
    def __init__(self, model_dir, arm, device):
        super().__init__()
        self.arm = arm
        # AutoModelForSequenceClassification keeps bge-reranker-v2-m3's native pretrained relevance
        # head (its classification logit), instead of discarding it for a cold zero-init linear probe
        # (fixed 2026-12-23, System RSI). native_rel below IS this pretrained logit, not a fresh one.
        self.backbone = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
        enc_dim = self.backbone.config.hidden_size
        self.backbone_trainable = list(self.backbone.parameters())
        if arm == 'separate_moe':
            self.head = EBSeparateSimplexMoEHead(enc_dim=enc_dim, feat_dim=18).to(device)
        else:
            force_sl = arm in ('no_hist', 'single_list')
            self.head = EBLogitSpaceMoEHead(enc_dim=enc_dim, feat_dim=18, force_single_list=force_sl).to(device)

    def encode(self, qs, cts):
        enc = tok(qs, cts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors='pt')
        enc = {k: v.to(DEVICE, non_blocking=True) for k, v in enc.items()}
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            out = self.backbone(**enc, output_hidden_states=True)
        cls_h = out.hidden_states[-1][:, 0, :]
        native_rel = out.logits.squeeze(-1)  # bge-reranker-v2-m3's own pretrained relevance logit
        return cls_h, native_rel

    def forward_one(self, q, cand_item_keys, feats, bp, trap, gold_idx):
        cts = [ITEM_TITLE.get(int(c), '') for c in cand_item_keys]
        qs = [q] * len(cts)
        cls_h, rel_all = self.encode(qs, cts)
        cls_h, rel_all = cls_h.float(), rel_all.float()
        if self.arm == 'no_hist':
            feats = zero_history_cols(feats)
        if trap:
            is_old0 = bool((feats[gold_idx, 0] > 0.5).item())
            assert not is_old0, f'FATAL: TRAP gold_idx routed into is_old partition (feats[:,0] bug regression)'
        logits, gl, exp_delta = self.head(cls_h, rel_all, feats, bp)
        return logits, gl, exp_delta


raw_model = EBReranker(args.model_dir, args.arm, DEVICE)
backbone_params = raw_model.backbone_trainable
head_params = list(raw_model.head.parameters())
all_trainable = backbone_params + head_params
log(f'Model initialized: trainable_backbone={sum(p.numel() for p in backbone_params)/1e6:.2f}M, head={sum(p.numel() for p in head_params)/1e6:.2f}M, vram={torch.cuda.memory_allocated(DEVICE)/1e9:.2f}GB', push=True)


@torch.inference_mode()
def evaluate_dev5000(tag, compute_ci=True, save_ranks_name=None):
    raw_model.eval()
    t_ev = time.time()
    offs = dev_cache['offsets']
    per = []
    for i in range(N_DEV):
        sid = int(dev_cache['sids'][i])
        s, e = int(offs[i]), int(offs[i + 1])
        cand_keys = dev_cache['itemkey_flat'][s:e]
        feats = torch.as_tensor(dev_cache['feats_flat'][s:e].astype(np.float32), device=DEVICE)
        bp = torch.as_tensor(dev_cache['bp_flat'][s:e], device=DEVICE)
        gold_idx = int(dev_cache['gold_local'][i])
        q = SESS_QUERY.get(sid, '')
        logits, gl, _ = raw_model.forward_one(q, cand_keys, feats, bp, bool(dev_cache['trap'][i]), gold_idx)
        lg_np = logits.float().cpu().numpy()
        rk = int(1 + np.sum(lg_np > lg_np[gold_idx]))
        # mem+pop / mem_cnt+pop reference ranks: old-items-first (by recency for mem+pop, by personal
        # count for mem_cnt+pop) then pop-sorted rest -- matches the canonical baseline definitions.
        is_old_np = (feats[:, 0] > 0.5).cpu().numpy()
        pop_np = feats[:, 7].cpu().numpy()
        recency_np = feats[:, 14].cpu().numpy()
        freq_np = feats[:, 2].cpu().numpy()
        mp_score = np.where(is_old_np, 100.0 + recency_np, pop_np)
        mcp_score = np.where(is_old_np, 100.0 + freq_np, pop_np)
        mp_rk = int(1 + np.sum(mp_score > mp_score[gold_idx]))
        mcp_rk = int(1 + np.sum(mcp_score > mcp_score[gold_idx]))
        per.append(dict(
            sid=sid, user=dev_cache['users'][i], cls=dev_cache['cls'][i], trap=bool(dev_cache['trap'][i]),
            rk=rk, rr=1.0 / rk, mp_rk=mp_rk, mp_rr=1.0 / mp_rk, mcp_rk=mcp_rk, mcp_rr=1.0 / mcp_rk,
            gate_prob=(round(1.0 / (1.0 + math.exp(-float(gl.item()))), 4) if gl is not None else None),
        ))
        if (i + 1) % 1000 == 0:
            log(f'  eval progress {i+1}/{N_DEV}', push=False)
    raw_model.train()
    raw_model.backbone.eval()
    if save_ranks_name:
        lp = f'{args.out_dir}/{save_ranks_name}'
        with open(lp, 'w') as fh:
            for p in per:
                fh.write(json.dumps(p) + '\n')
        artifact_push(lp, save_ranks_name)
    slices_sum = summarize_dev5000(per, compute_ci=compute_ci)
    return dict(tag=tag, eval_sec=round(time.time() - t_ev, 1), slices=slices_sum), per


opt = torch.optim.AdamW([
    {'params': backbone_params, 'lr': 2.0e-5, 'peak': 2.0e-5},
    {'params': head_params, 'lr': 6e-4, 'peak': 6e-4},
], weight_decay=0.01)

N_TRAIN = args.max_ex if args.max_ex > 0 else N_TRAIN_FULL
order = list(range(N_TRAIN_FULL))
random.Random(SEED_BASE).shuffle(order)
order = order[:N_TRAIN]
TOTAL_STEPS = N_TRAIN
WARMUP_STEPS = min(120, max(1, TOTAL_STEPS // 10))


def lr_mult(step):
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    prog = (step - WARMUP_STEPS) / max(1, TOTAL_STEPS - WARMUP_STEPS)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


EVAL_AT = sorted(set(x for x in (min(2000, N_TRAIN), min(15000, N_TRAIN), min(45000, N_TRAIN), N_TRAIN) if x > 0))

offsets = train_cache['offsets']
sids_arr = train_cache['sids']
feats_flat = train_cache['feats_flat']
bp_flat = train_cache['bp_flat']
itemkey_flat = train_cache['itemkey_flat']
gold_local = train_cache['gold_local']
trap_arr = train_cache['trap']

raw_model.train()
raw_model.backbone.eval()
opt.zero_grad(set_to_none=True)

eval_hist = []
best_mrr, best_ex = -1.0, 0
r_ce, r_gl, r_cnt, r_gcnt = 0.0, 0.0, 0, 0
t_tr = time.time()
t_after_step1, ex_after_step1 = None, 0
LOG_EVERY = max(1, min(500, N_TRAIN // 50))

for step, idx in enumerate(order, start=1):
    sid = int(sids_arr[idx])
    s, e = int(offsets[idx]), int(offsets[idx + 1])
    cand_keys = itemkey_flat[s:e]
    feats = torch.as_tensor(feats_flat[s:e].astype(np.float32), device=DEVICE)
    bp = torch.as_tensor(bp_flat[s:e], device=DEVICE)
    gold_idx = int(gold_local[idx])
    is_trap = bool(trap_arr[idx])
    q = SESS_QUERY.get(sid, '')

    logits, gl, exp_delta = raw_model.forward_one(q, cand_keys, feats, bp, is_trap, gold_idx)
    loss, ce_v, gl_v = compute_rerank_loss(
        logits, gl, exp_delta, gold_idx, is_trap, logits_are_logprobs=(args.arm == 'separate_moe')
    )
    loss.backward()
    r_ce += ce_v; r_cnt += 1
    if gl_v is not None:
        r_gl += gl_v; r_gcnt += 1

    if step == 1:
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in head_params), 'Non-finite or missing grad at step 1!'

    nn.utils.clip_grad_norm_(all_trainable, 1.0)
    for pg in opt.param_groups:
        pg['lr'] = pg['peak'] * lr_mult(step - 1)
    opt.step()
    opt.zero_grad(set_to_none=True)

    if step == 20:
        t_after_step1 = time.time()
        ex_after_step1 = step
        log(f'step20_steady [eb_{args.arm} s{args.seed}]: elapsed={t_after_step1 - t_tr:.2f}s vram={torch.cuda.max_memory_allocated(DEVICE)/1e9:.1f}GB', push=False)

    if step == 20 or step % LOG_EVERY == 0:
        steady_el = (time.time() - t_after_step1) if (t_after_step1 is not None and step > ex_after_step1) else (time.time() - t_tr)
        steady_ex = (step - ex_after_step1) if (t_after_step1 is not None and step > ex_after_step1) else step
        rate = steady_ex / max(1e-6, steady_el)
        rem = max(0, N_TRAIN - step) / max(1e-6, rate)
        eta_cst = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=rem) - datetime.timedelta(hours=6)
        vram = torch.cuda.max_memory_allocated(DEVICE) / 1e9
        log(f'train [eb_{args.arm} s{args.seed}] ex={step}/{N_TRAIN} ce={r_ce/r_cnt:.4f} gate_bce={r_gl/max(1,r_gcnt):.4f} steady_rate={rate:.1f}ex/s vram={vram:.1f}GB cgroup={cgroup_mem_gb()}GB ETA={eta_cst.strftime("%H:%M")} CST', push=True)
        r_ce, r_gl, r_cnt, r_gcnt = 0.0, 0.0, 0, 0

    if step in EVAL_AT:
        gc.collect()
        rk_file = 'dev5000_ex45000_ranks.jsonl' if step == 45000 else None
        ev, per = evaluate_dev5000(tag=f'ex_{step}', compute_ci=True, save_ranks_name=rk_file)
        ev['ex'] = step
        eval_hist.append(ev)
        sl = ev['slices']
        a = sl['ALL']
        tr_s = sl.get('TRAP', {'mrr': float('nan')})
        log(f'DEV5000 [eb_{args.arm} s{args.seed} ex={step} ({ev["eval_sec"]}s)]: ALL={a["mrr"]:.4f} (vs_mp={a["vs_mem_pop"]:+.4f} vs_mcp={a["vs_mem_cnt_pop"]:+.4f}) NDCG10={a["ndcg10"]:.4f} R1={a["r1"]:.4f} | TRAP={tr_s["mrr"]:.4f}', push=True)

        if a['mrr'] > best_mrr:
            best_mrr, best_ex = a['mrr'], step
            with open(f'{args.out_dir}/dev5000_best_ranks.jsonl', 'w') as fh:
                for p in per:
                    fh.write(json.dumps(p) + '\n')
            artifact_push(f'{args.out_dir}/dev5000_best_ranks.jsonl', 'dev5000_best_ranks.jsonl')
            torch.save({'backbone': raw_model.backbone.state_dict(),
                        'head': raw_model.head.state_dict(), 'ex': step, 'dev5000': sl},
                       f'{args.out_dir}/best.pt')
            artifact_push(f'{args.out_dir}/best.pt', 'best.pt')

        part_p = f'{args.out_dir}/metrics_partial.json'
        json.dump({'arm': args.arm, 'seed': args.seed, 'best_ex': best_ex, 'best_dev5000_mrr': best_mrr, 'history': eval_hist}, open(part_p, 'w'), indent=2)
        artifact_push(part_p, 'metrics_partial.json')

best_ev = [e for e in eval_hist if e['ex'] == best_ex][0]
final_summary = dict(
    track='english_bench_v2', arm=args.arm, seed=args.seed, best_ex=best_ex, best_dev5000_mrr=best_mrr,
    dev5000_best=best_ev['slices'], history=eval_hist,
    finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    total_elapsed_sec=round(time.time() - T0, 1),
)
json.dump(final_summary, open(f'{args.out_dir}/dev_summary.json', 'w'), indent=2)
artifact_push(f'{args.out_dir}/dev_summary.json', 'dev_summary.json')
log(f'DONE english_bench_v2 [eb_{args.arm} s{args.seed}]: best_ex={best_ex} best_ALL_MRR={best_mrr:.4f} TRAP={best_ev["slices"].get("TRAP",{}).get("mrr")}', push=True)
