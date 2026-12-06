"""Train the wake-word head on the extracted features and export ONNX.

    python scripts/05_train.py --name gru_v1
    python scripts/05_train.py --name dnn_v1 --head dnn

Output: work/runs/<name>/akylai.onnx (+ akylai.json with the suggested threshold and settings)
Model selection: best recall on val positives while false alarms on val negatives stay <= target_fp_rate.
(The openww-AkylAi log showed that just changing the negative weight only slides along the same
 recall/false-alarm curve, so we select on the curve instead of hand-tuning weights.)
"""
import _common  # noqa: F401
import argparse
import json
import time

import numpy as np
import torch
from torch import nn

from akylai import model as M
from akylai.cfg import load_config
from akylai.config import FEATURES_DIR, RUNS_DIR

GROUPS = ["positive", "confusable", "negative", "background"]


def load(split):
    out = {}
    for g in GROUPS:
        p = FEATURES_DIR / f"{split}_{g}.npy"
        if p.exists():
            a = np.load(p, mmap_mode="r")
            if len(a):
                out[g] = torch.from_numpy(np.asarray(a))
    return out


def recall_at_fp(pos: np.ndarray, neg: np.ndarray, fp_rate: float):
    thr = float(np.quantile(neg, 1 - fp_rate)) if len(neg) else 0.5
    thr = min(max(thr, 1e-4), 0.9999)
    return float((pos > thr).mean()), thr


@torch.no_grad()
def predict(model, x, device, bs=4096):
    model.eval()
    out = [torch.sigmoid(model(x[i:i + bs].to(device).float())).squeeze(-1).cpu() for i in range(0, len(x), bs)]
    model.train()
    return torch.cat(out).numpy() if out else np.zeros(0)


def evaluate(model, val, device, fp_rate):
    s = {g: predict(model, x, device) for g, x in val.items()}
    neg = np.concatenate([s[g] for g in GROUPS[1:] if g in s]) if len(s) > 1 else np.zeros(0)
    rec, thr = recall_at_fp(s.get("positive", np.zeros(1)), neg, fp_rate)
    rep = {"recall@fp": rec, "thr@fp": thr, "recall@0.5": float((s.get("positive", np.zeros(1)) > 0.5).mean())}
    for g in GROUPS[1:]:
        if g in s:
            rep[f"fa@0.5_{g}"] = float((s[g] > 0.5).mean())
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--name", default=time.strftime("run_%m%d_%H%M"))
    ap.add_argument("--head", help="override train.head")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", help="fine-tune: start from this head.pt instead of random weights")
    ap.add_argument("--lr", type=float, help="override train.lr (use ~5x lower for fine-tuning)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tc = cfg["train"]
    if args.head:
        tc["head"] = args.head
    if args.steps:
        tc["steps"] = args.steps
    if args.lr:
        tc["lr"] = args.lr
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train, val = load("train"), load("val")
    assert "positive" in train, "no train positives - run 04_extract_features.py"
    print("train:", {g: len(x) for g, x in train.items()}, "| val:", {g: len(x) for g, x in val.items()})
    mix = {g: w for g, w in tc["batch_mix"].items() if g in train}
    tot = sum(mix.values())
    counts = {g: max(1, int(round(tc["batch_size"] * w / tot))) for g, w in mix.items()}

    model = M.build(tc["head"], layer_size=tc["layer_size"], n_blocks=tc["n_blocks"], dropout=tc["dropout"]).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device))
        print(f"fine-tuning from {args.init}")
    print(f"head={tc['head']} params={sum(p.numel() for p in model.parameters()):,} device={device}")
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc["lr"], total_steps=tc["steps"], pct_start=0.1)
    lossf = nn.BCEWithLogitsLoss()
    ls = tc["label_smoothing"]

    run_dir = RUNS_DIR / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    best, best_state, history = -1.0, None, []
    t0 = time.time()
    for step in range(1, tc["steps"] + 1):
        xs, ys = [], []
        for g, n in counts.items():
            idx = torch.from_numpy(rng.integers(0, len(train[g]), n))
            x = train[g][idx].float()
            if g == "positive":
                x = x + 0.02 * torch.randn_like(x)                 # small feature noise
            xs.append(x)
            ys.append(torch.full((n,), 1.0 - ls if g == "positive" else ls))
        x, y = torch.cat(xs).to(device), torch.cat(ys).to(device)
        loss = lossf(model(x).squeeze(-1), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()

        if step % tc["eval_every"] == 0 or step == tc["steps"]:
            rep = evaluate(model, val if val else train, device, tc["target_fp_rate"])
            rep.update(step=step, loss=round(loss.item(), 4), min=round((time.time() - t0) / 60, 1))
            history.append(rep)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep.items()}))
            if rep["recall@fp"] > best:
                best = rep["recall@fp"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_rep = rep

    model.load_state_dict(best_state)
    meta = dict(name=args.name, head=tc["head"], layer_size=tc["layer_size"], n_blocks=tc["n_blocks"],
                normalize_volume=cfg["features"]["normalize_volume"], window_samples=32000,
                suggested_threshold=round(float(best_rep.get("thr@fp", 0.5)), 4), val=best_rep, train_cfg=tc)
    M.export_onnx(model, run_dir / "akylai.onnx", meta)
    torch.save(best_state, run_dir / "head.pt")
    (run_dir / "history.json").write_text(json.dumps(history, indent=1))
    print(f"best val recall@fp={best:.4f} thr={meta['suggested_threshold']} -> {run_dir / 'akylai.onnx'}")


if __name__ == "__main__":
    main()
