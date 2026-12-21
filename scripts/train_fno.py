"""FNO 1D 학습 (Burgers).  CPU 에서 작게, Kaggle GPU 에서 크게 같은 스크립트로 돌려요.

예시
  # 오늘 (CPU, 몇 분): 128 점, 50 epoch
  python scripts/train_fno.py --data data/burgers_nu0.01.npz --sub 8 --epochs 50 --name cpu_test
  # 12/22 (GPU): 논문 설정
  python scripts/train_fno.py --data data/burgers_nu0.1.npz --sub 8 --epochs 500 --name nu0.1_s128

기본값 (12/21 안정화 실험 결과 반영): 학습 세트의 10 % 를 검증으로 떼고, 검증 오차가 가장 낮았던 epoch 의
가중치로 끝내요. 12/22 이전과 같은 조건으로 돌리려면  --val-frac 0 --no-keep-best

결과: results/<name>/ 에 config.json, history.json, model.pt, curve.png, examples.png
"""
import argparse
import json
import os
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nop.data.burgers_data import load_burgers  # noqa: E402
from nop.models.fno import FNO1d, count_params  # noqa: E402
from nop.solvers.spectral1d import heat  # noqa: E402
from nop.train import evaluate, pick_device, train  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--sub", type=int, default=8, help="솎아 내는 간격 (1024/8 = 128 점)")
p.add_argument("--n-train", type=int, default=1000)
p.add_argument("--epochs", type=int, default=500)
p.add_argument("--batch", type=int, default=20)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--step", type=int, default=100, help="이 epoch 마다 lr 을 gamma 배")
p.add_argument("--gamma", type=float, default=0.5)
p.add_argument("--modes", type=int, default=16)
p.add_argument("--width", type=int, default=64)
p.add_argument("--layers", type=int, default=4)
p.add_argument("--no-grid", action="store_true", help="좌표 채널을 넣지 않음")
p.add_argument("--device", default="auto")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--log-every", type=int, default=10)
p.add_argument("--loss-eps", type=float, default=0.0, help="손실 분모 바닥값 (출력 크기 중앙값의 비율, 예: 0.1)")
p.add_argument("--val-frac", type=float, default=0.1, help="학습 세트에서 떼어 낼 검증 비율 (기본 0.1, 12/21 부터)")
p.add_argument("--keep-best", action=argparse.BooleanOptionalAction, default=True,
               help="검증 오차가 가장 낮았던 epoch 의 가중치로 끝냄 (기본 켜짐, 끄려면 --no-keep-best)")
p.add_argument("--name", default=None)
a = p.parse_args()

d = load_burgers(a.data, sub=a.sub)
X, Y = d["x_train"][:a.n_train], d["y_train"][:a.n_train]
Xt, Yt = d["x_test"], d["y_test"]
N = X.shape[-1]
name = a.name or f"{os.path.splitext(os.path.basename(a.data))[0]}_s{N}"
out = os.path.join("results", name)
os.makedirs(out, exist_ok=True)
device = pick_device(a.device)

torch.manual_seed(a.seed)
model = FNO1d(modes=a.modes, width=a.width, n_layers=a.layers, use_grid=not a.no_grid)
try:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
except Exception:
    commit = ""
config = dict(vars(a), resolution=N, n_test=len(Xt), device=device, params=count_params(model),
              torch=torch.__version__, git_commit=commit, data_meta=d["meta"],
              started=time.strftime("%Y-%m-%d %H:%M:%S"))
with open(f"{out}/config.json", "w") as f:
    json.dump(config, f, indent=1, ensure_ascii=False)

print(f"데이터 {a.data}: 학습 {len(X)}, 시험 {len(Xt)}, 해상도 {N}")
print(f"모델: modes {a.modes}, width {a.width}, 층 {a.layers}, 파라미터 {count_params(model):,}개, 장치 {device}")
hist = train(model, X, Y, Xt, Yt, epochs=a.epochs, batch_size=a.batch, lr=a.lr, step_size=a.step,
             gamma=a.gamma, device=device, log_every=a.log_every, seed=a.seed,
             loss_eps=a.loss_eps, val_frac=a.val_frac, keep_best=a.keep_best)

# ---- 저장과 요약 ----
torch.save(model.state_dict(), f"{out}/model.pt")
errs = evaluate(model, Xt, Yt, device)
heat_pred = heat(Xt.astype(float), d["meta"]["nu"], d["meta"]["t_end"])
heat_err = np.linalg.norm(heat_pred - Yt, axis=-1) / np.linalg.norm(Yt, axis=-1)
summary = {"test_rel_l2_mean": float(errs.mean()), "test_rel_l2_median": float(np.median(errs)),
           "test_rel_l2_max": float(errs.max()), "baseline_heat_rel_l2": float(heat_err.mean()),
           "train_time_s": hist["time_s"][-1]}
hist["summary"] = summary
with open(f"{out}/history.json", "w") as f:
    json.dump(hist, f, indent=1)

plt.figure(figsize=(5.5, 4))
plt.semilogy(hist["epoch"], hist["train_rel_l2"], "o-", ms=3, label="train")
plt.semilogy(hist["epoch"], hist["test_rel_l2"], "s-", ms=3, label="test")
plt.axhline(summary["baseline_heat_rel_l2"], color="gray", ls=":", label="heat-eq baseline")
if "best_epoch" in hist:
    plt.axvline(hist["best_epoch"], color="green", ls="--", lw=1, label=f"chosen epoch {hist['best_epoch']}")
plt.xlabel("epoch"); plt.ylabel("relative L2 error"); plt.grid(alpha=0.3, which="both"); plt.legend()
plt.title(f"{name}"); plt.tight_layout(); plt.savefig(f"{out}/curve.png", dpi=110); plt.close()

model.eval()
with torch.no_grad():
    pred = model(torch.as_tensor(Xt[:4], device=device)).cpu().numpy()
fig, ax = plt.subplots(1, 4, figsize=(14, 3))
for i in range(4):
    ax[i].plot(d["grid"], Yt[i], "k", lw=2, label="solver")
    ax[i].plot(d["grid"], pred[i], "r--", lw=1.5, label="FNO")
    ax[i].set_title(f"test {i}: rel err {errs[i]:.1e}"); ax[i].grid(alpha=0.3)
ax[0].legend()
plt.tight_layout(); plt.savefig(f"{out}/examples.png", dpi=110); plt.close()

print(f"\n시험 상대 L2 오차: 평균 {summary['test_rel_l2_mean']:.3e}, 중앙값 {summary['test_rel_l2_median']:.3e}, "
      f"최대 {summary['test_rel_l2_max']:.3e}")
print(f"비교: 열방정식 기준선 {summary['baseline_heat_rel_l2']:.3e}  /  학습 시간 {summary['train_time_s']} s")
print(f"결과: {out}/")
