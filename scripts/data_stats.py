"""데이터셋 통계와 예시 그림 (12/19 주간 점검용).

사용법:  python scripts/data_stats.py data/burgers_nu0.1.npz [data/burgers_nu0.01.npz ...]
결과:    results/day03/<이름>_examples.png, _spectrum.png, stats.json
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nop.data.burgers_data import load_burgers  # noqa: E402
from nop.data.grf import mode_variance  # noqa: E402
from nop.solvers.spectral1d import heat  # noqa: E402

OUT = "results/day03"
os.makedirs(OUT, exist_ok=True)
K_MAX = 16          # FNO 가 남길 모드 수 (논문 1D 설정)


def rel_l2(pred, true):
    return np.linalg.norm(pred - true, axis=-1) / np.linalg.norm(true, axis=-1)


all_stats = {}
for path in sys.argv[1:]:
    name = os.path.splitext(os.path.basename(path))[0]
    d = load_burgers(path)
    m = d["meta"]
    x, X, Y, Xt, Yt = d["grid"], d["x_train"], d["y_train"], d["x_test"], d["y_test"]
    n = X.shape[-1]

    # 예시 4개
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    for i in range(4):
        ax[0].plot(x, X[i], lw=1.2)
        ax[1].plot(x, Y[i], lw=1.2)
    ax[0].set_title("input u0(x)"); ax[1].set_title(f"output u(x, t={m['t_end']})  (nu={m['nu']})")
    for a in ax:
        a.set_xlabel("x"); a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(f"{OUT}/{name}_examples.png", dpi=110); plt.close()

    # 평균 파워 스펙트럼
    P0 = (np.abs(np.fft.rfft(X.astype(float), axis=-1) / n) ** 2).mean(0)
    P1 = (np.abs(np.fft.rfft(Y.astype(float), axis=-1) / n) ** 2).mean(0)
    mm = np.arange(P0.size)
    g = m["grf"]
    plt.figure(figsize=(6, 4))
    plt.loglog(mm[1:], P0[1:], label="input (data)")
    plt.loglog(mm[1:], mode_variance(mm[1:], g["alpha"], g["tau"], g["sigma"]), "k--", lw=1, label="input (GRF theory)")
    plt.loglog(mm[1:], P1[1:], label="output (data)")
    plt.axvline(K_MAX, color="gray", ls=":", label=f"FNO modes kept = {K_MAX}")
    plt.ylim(1e-30, 1); plt.xlabel("mode m"); plt.ylabel("mean |c_m|^2"); plt.legend(fontsize=8); plt.grid(alpha=0.3)
    plt.title(f"{name}: power spectrum"); plt.tight_layout(); plt.savefig(f"{OUT}/{name}_spectrum.png", dpi=110); plt.close()

    # 숫자 통계
    frac_out = P1[:K_MAX + 1].sum() / P1.sum()
    frac_in = P0[:K_MAX + 1].sum() / P0.sum()
    heat_pred = heat(Xt.astype(float), m["nu"], m["t_end"])        # 비선형 항을 뺀 "선형 근사" 예측
    s = {
        "n_train": len(X), "n_test": len(Xt), "resolution": n,
        "input_std": float(X.std()), "output_std": float(Y.std()),
        "output_over_input_norm": float(np.mean(np.linalg.norm(Y, axis=-1) / np.linalg.norm(X, axis=-1))),
        "input_max_abs": float(np.abs(X).max()), "output_max_abs": float(np.abs(Y).max()),
        f"energy_frac_input_modes<={K_MAX}": float(frac_in),
        f"energy_frac_output_modes<={K_MAX}": float(frac_out),
        "baseline_zero_rel_l2": 1.0,
        "baseline_heat_rel_l2": float(rel_l2(heat_pred, Yt).mean()),
        "train_test_mean_std_diff": float(abs(X.std() - Xt.std())),
    }
    all_stats[name] = s
    print(f"== {name} ==")
    for k, v in s.items():
        print(f"  {k:36s} {v:.4g}" if isinstance(v, float) else f"  {k:36s} {v}")

with open(f"{OUT}/stats.json", "w") as f:
    json.dump(all_stats, f, indent=1)
print(f"그림과 통계: {OUT}/")
