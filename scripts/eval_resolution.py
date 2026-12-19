"""학습한 FNO 를 다른 해상도에서 평가 (12/23).

입력을 만드는 방법 두 가지를 비교해요.
  subsample : 1024 점 데이터를 그냥 솎아 냄 (실제로 성긴 측정을 받은 상황, 높은 모드가 둔갑해 섞임)
  fourier   : 1024 점 데이터를 푸리에 공간에서 낮은 모드만 남기고 줄임 (에일리어싱 없는 입력)
정답 출력은 두 경우 모두 솎아 낸 값이에요 (출력은 매끈해서 차이가 없어요).

사용법:  python scripts/eval_resolution.py results/nu0.01_s128
결과:    results/<run>/resolution.json, resolution.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nop.data.burgers_data import load_burgers  # noqa: E402
from nop.models.fno import FNO1d  # noqa: E402
from nop.train import evaluate, pick_device  # noqa: E402


def fourier_resample(u, n):
    """마지막 축을 n 점으로: 낮은 모드 n/2 개만 남겨 역변환 (에일리어싱 없음)."""
    N = u.shape[-1]
    uh = np.fft.rfft(u, axis=-1)[..., : n // 2 + 1].copy()
    uh[..., -1] = 0                                 # 나이퀴스트 모드는 버림
    return (np.fft.irfft(uh, n, axis=-1) * n / N).astype(np.float32)


def load_run(run, device):
    c = json.load(open(os.path.join(run, "config.json")))
    model = FNO1d(modes=c["modes"], width=c["width"], n_layers=c["layers"], use_grid=not c.get("no_grid", False))
    model.load_state_dict(torch.load(os.path.join(run, "model.pt"), map_location=device))
    return model.to(device), c


if __name__ == "__main__":
    run = sys.argv[1].rstrip("/")
    subs = [int(s) for s in sys.argv[2:]] or [1, 2, 4, 8, 16]
    device = pick_device()
    model, c = load_run(run, device)
    full = load_burgers(c["data"], sub=1)
    Xt, Yt = full["x_test"], full["y_test"]
    N_full = Xt.shape[-1]

    res = {"train_resolution": c["resolution"], "rows": []}
    print(f"{run}: 학습 해상도 {c['resolution']}, modes {c['modes']}")
    print(f"{'해상도':>6s} {'솎아냄':>10s} {'푸리에':>10s}")
    for s in subs:
        n = N_full // s
        if n < 2 * c["modes"]:
            print(f"{n:6d}  (모드 {c['modes']} 개를 담기엔 너무 성김, 건너뜀)")
            continue
        y = Yt[:, ::s]
        e_sub = float(evaluate(model, Xt[:, ::s], y, device).mean())
        e_fou = float(evaluate(model, fourier_resample(Xt, n), y, device).mean())
        res["rows"].append({"n": n, "subsample": e_sub, "fourier": e_fou})
        mark = "  ← 학습 해상도" if n == c["resolution"] else ""
        print(f"{n:6d} {e_sub:10.3e} {e_fou:10.3e}{mark}")

    with open(os.path.join(run, "resolution.json"), "w") as f:
        json.dump(res, f, indent=1)
    ns = [r["n"] for r in res["rows"]]
    plt.figure(figsize=(5.5, 4))
    plt.semilogx(ns, [r["subsample"] for r in res["rows"]], "o-", base=2, label="input subsampled")
    plt.semilogx(ns, [r["fourier"] for r in res["rows"]], "s--", base=2, label="input Fourier-resampled")
    plt.axvline(c["resolution"], color="gray", ls=":", label="train resolution")
    plt.yscale("log"); plt.xlabel("evaluation resolution N"); plt.ylabel("test relative L2")
    plt.grid(alpha=0.3, which="both"); plt.legend(fontsize=8); plt.title(os.path.basename(run))
    plt.tight_layout(); plt.savefig(os.path.join(run, "resolution.png"), dpi=110); plt.close()
    print(f"저장: {run}/resolution.json, resolution.png")
