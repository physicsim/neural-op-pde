"""분포 밖(out-of-distribution) 시험 세트로 학습한 FNO/DeepONet 평가 (12/25).

학습 분포의 GRF 매개변수(α, τ, σ) 하나씩을 바꾼 시험 세트를 만들어 오차를 봐요.
  τ ↓ : 상관 길이가 길어짐 (더 완만한 입력)     τ ↑ : 짧아짐 (더 자글자글)
  σ ↑ : 진폭이 커짐 → 비선형이 세지고 충격파가 가팔라짐
  α ↓ : 더 거친 입력 (높은 모드에 에너지)       α ↑ : 더 매끈
  (τ, α 를 바꾼 세트는 점별 표준편차를 학습 분포와 같게 맞춰서 진폭 효과를 뺐어요)

사용법:  python scripts/ood_burgers.py results/nu0.01_s128 [results/don_nu0.01_s128 ...]
결과:    data/ood_<데이터 이름>.npz (처음 한 번 생성, 1–3분), results/<run>/ood.json, results/ood_compare.png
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
from nop.data.burgers_data import solve_in_chunks  # noqa: E402
from nop.data.grf import grf_1d, pointwise_variance  # noqa: E402
from nop.models.deeponet import DeepONet1d  # noqa: E402
from nop.models.fno import FNO1d  # noqa: E402
from nop.train import evaluate, pick_device  # noqa: E402

N_PER = 100
K_MAX = 16


def variants(base, n=1024):
    """τ, α 를 바꿀 때는 σ 를 다시 맞춰 점별 표준편차를 학습 분포와 같게 둬요.
    그래야 '모양(상관 길이, 매끈함)'의 변화와 '진폭'의 변화를 따로 볼 수 있어요."""
    a, t, s = base["alpha"], base["tau"], base["sigma"]
    v0 = pointwise_variance(n, a, t, s)

    def matched(al, ta):
        return al, ta, s * np.sqrt(v0 / pointwise_variance(n, al, ta, s))

    return [("학습 분포", a, t, s),
            ("tau x0.5", *matched(a, t / 2)), ("tau x2", *matched(a, t * 2)), ("tau x4", *matched(a, t * 4)),
            ("sigma x0.5", a, t, s / 2), ("sigma x2", a, t, s * 2),
            ("alpha 1.5", *matched(1.5, t)), ("alpha 3", *matched(3.0, t))]


def make_ood(meta, path):
    print(f"분포 밖 시험 세트 생성 → {path}")
    out = {}
    for i, (name, al, ta, si) in enumerate(variants(meta["grf"], meta["n_solve"])):
        u0 = grf_1d(meta["n_solve"], N_PER, al, ta, si, rng=1000 + i)
        u1, _ = solve_in_chunks(u0, meta["nu"], meta["t_end"], meta["cfl"], log=None)
        out[f"x_{i}"], out[f"y_{i}"] = u0.astype(np.float32), u1.astype(np.float32)
        print(f"  {name:10s} 완료")
    np.savez_compressed(path, names=json.dumps([v[0] for v in variants(meta["grf"], meta["n_solve"])]), **out)


def load_model(run, device):
    c = json.load(open(os.path.join(run, "config.json")))
    if c.get("model") == "DeepONet1d":
        m = DeepONet1d(c["resolution"], p=c["p"], width=c["width"], depth=c["depth"], periodic_features=c["periodic_features"])
    else:
        m = FNO1d(modes=c["modes"], width=c["width"], n_layers=c["layers"], use_grid=not c.get("no_grid", False))
    m.load_state_dict(torch.load(os.path.join(run, "model.pt"), map_location=device))
    return m.to(device), c


device = pick_device()
runs = [r.rstrip("/") for r in sys.argv[1:]]
all_res = {}
for run in runs:
    model, c = load_model(run, device)
    meta = c["data_meta"]
    path = f"data/ood_{os.path.splitext(os.path.basename(c['data']))[0]}.npz"
    if not os.path.exists(path):
        make_ood(meta, path)
    f = np.load(path)
    names = json.loads(str(f["names"]))
    sub = meta["n_solve"] // c["resolution"]
    rows = []
    print(f"\n== {run} ({c.get('model', 'FNO1d')}, 학습 해상도 {c['resolution']}) ==")
    print(f"{'시험 세트':12s} {'입력 표준편차':>12s} {'입력 고주파 비율':>14s} {'오차 평균':>10s} {'오차 최대':>10s}")
    for i, nm in enumerate(names):
        X, Y = f[f"x_{i}"], f[f"y_{i}"]
        P = np.abs(np.fft.rfft(X.astype(float), axis=-1)) ** 2
        frac_hi = float(P[:, K_MAX + 1:].sum() / P.sum())
        e = evaluate(model, X[:, ::sub], Y[:, ::sub], device)
        rows.append({"set": nm, "input_std": float(X.std()), "input_energy_above_m16": frac_hi,
                     "err_mean": float(e.mean()), "err_max": float(e.max())})
        print(f"{nm:12s} {X.std():12.3f} {frac_hi:14.2e} {e.mean():10.3e} {e.max():10.3e}")
    with open(os.path.join(run, "ood.json"), "w") as fo:
        json.dump(rows, fo, indent=1, ensure_ascii=False)
    all_res[os.path.basename(run)] = rows

labels = ["train dist", "tau x0.5", "tau x2", "tau x4", "sigma x0.5", "sigma x2", "alpha 1.5", "alpha 3"]
plt.figure(figsize=(8, 4))
w = 0.8 / max(1, len(all_res))
for j, (name, rows) in enumerate(all_res.items()):
    plt.bar(np.arange(len(rows)) + j * w, [r["err_mean"] for r in rows], w, label=name)
plt.yscale("log"); plt.xticks(np.arange(len(labels)) + w * (len(all_res) - 1) / 2, labels, rotation=20)
plt.ylabel("test relative L2 (mean)"); plt.grid(alpha=0.3, axis="y"); plt.legend(fontsize=8)
plt.title("out-of-distribution test sets"); plt.tight_layout(); plt.savefig("results/ood_compare.png", dpi=110); plt.close()
print("\n그림: results/ood_compare.png")
