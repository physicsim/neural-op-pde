"""실험 기록 공통 부분: 설정 저장, 학습, 기록·곡선·모델 저장."""
import argparse
import json
import os
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from nop.models.fno import count_params
from nop.train import evaluate, train


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return ""


def run_experiment(name, model, data, args, extra_config=None, baseline=None, extra_loss=None):
    """data: dict(x_train, y_train, x_test, y_test). args: argparse 결과 (epochs, batch, lr, step, gamma, seed, log_every).
    baseline: (이름, 시험 상대 오차 평균) 을 곡선에 점선으로 그릴 때."""
    out = os.path.join("results", name)
    os.makedirs(out, exist_ok=True)
    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    config = dict(vars(args), device=device, params=count_params(model), torch=torch.__version__,
                  git_commit=git_commit(), started=time.strftime("%Y-%m-%d %H:%M:%S"), **(extra_config or {}))
    with open(f"{out}/config.json", "w") as f:
        json.dump(config, f, indent=1, ensure_ascii=False, default=str)
    print(f"{name}: 파라미터 {config['params']:,}개, 장치 {device}")
    hist = train(model, data["x_train"], data["y_train"], data["x_test"], data["y_test"],
                 epochs=args.epochs, batch_size=args.batch, lr=args.lr, step_size=args.step,
                 gamma=args.gamma, device=device, log_every=args.log_every, seed=args.seed,
                 loss_eps=args.loss_eps, val_frac=args.val_frac, keep_best=args.keep_best, extra_loss=extra_loss)
    torch.save(model.state_dict(), f"{out}/model.pt")
    errs = evaluate(model, data["x_test"], data["y_test"], device)
    summary = {"test_rel_l2_mean": float(errs.mean()), "test_rel_l2_median": float(np.median(errs)),
               "test_rel_l2_max": float(errs.max()), "train_time_s": hist["time_s"][-1]}
    if baseline:
        summary[f"baseline_{baseline[0]}_rel_l2"] = float(baseline[1])
    hist["summary"] = summary
    with open(f"{out}/history.json", "w") as f:
        json.dump(hist, f, indent=1)
    plt.figure(figsize=(5.5, 4))
    plt.semilogy(hist["epoch"], hist["train_rel_l2"], "o-", ms=3, label="train")
    plt.semilogy(hist["epoch"], hist["test_rel_l2"], "s-", ms=3, label="test")
    if baseline:
        plt.axhline(baseline[1], color="gray", ls=":", label=f"{baseline[0]} baseline")
    if "best_epoch" in hist:
        plt.axvline(hist["best_epoch"], color="green", ls="--", lw=1, label=f"chosen epoch {hist['best_epoch']}")
    plt.xlabel("epoch"); plt.ylabel("relative L2 error"); plt.grid(alpha=0.3, which="both"); plt.legend()
    plt.title(name); plt.tight_layout(); plt.savefig(f"{out}/curve.png", dpi=110); plt.close()
    print(f"\n시험 상대 L2 오차: 평균 {summary['test_rel_l2_mean']:.3e}, 중앙값 {summary['test_rel_l2_median']:.3e}, "
          f"최대 {summary['test_rel_l2_max']:.3e}  /  학습 시간 {summary['train_time_s']} s")
    return out, errs, device


def add_train_args(p, epochs=500, batch=20, lr=1e-3, step=100):
    p.add_argument("--epochs", type=int, default=epochs)
    p.add_argument("--batch", type=int, default=batch)
    p.add_argument("--lr", type=float, default=lr)
    p.add_argument("--step", type=int, default=step)
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--val-frac", type=float, default=0.1, help="검증 비율 (기본 0.1)")
    p.add_argument("--keep-best", action=argparse.BooleanOptionalAction, default=True,
                   help="검증 오차가 가장 낮았던 epoch 으로 끝냄 (기본 켜짐)")
    p.add_argument("--loss-eps", type=float, default=0.0, help="손실 분모 바닥값 (기본 0)")
    p.add_argument("--name", default=None)
