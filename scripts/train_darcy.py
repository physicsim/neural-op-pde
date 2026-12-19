"""FNO 2D 로 Darcy 학습 (12/26, Kaggle GPU 권장).

예시
  python scripts/train_darcy.py --sub 4 --epochs 5 --name darcy_cpu_test     # CPU 시험 (41x41)
  python scripts/train_darcy.py --sub 4 --epochs 500 --name darcy_s41        # GPU 본 학습
  python scripts/train_darcy.py --sub 2 --epochs 500 --name darcy_s81        # GPU, 81x81
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nop.data.darcy_data import load_darcy  # noqa: E402
from nop.experiment import add_train_args, run_experiment  # noqa: E402
from nop.models.fno import FNO2d, Normalized  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/darcy.npz")
p.add_argument("--sub", type=int, default=4, help="161 → sub 2: 81, sub 4: 41")
p.add_argument("--n-train", type=int, default=1000)
p.add_argument("--modes", type=int, default=12)
p.add_argument("--width", type=int, default=32)
p.add_argument("--layers", type=int, default=4)
p.add_argument("--padding", type=int, default=8)
add_train_args(p)
a = p.parse_args()

d = load_darcy(a.data, sub=a.sub)
data = {"x_train": d["x_train"][:a.n_train], "y_train": d["y_train"][:a.n_train],
        "x_test": d["x_test"], "y_test": d["y_test"]}
n = data["x_train"].shape[-1]
torch.manual_seed(a.seed)
x_mean, x_std = float(data["x_train"].mean()), float(data["x_train"].std())
y_std = float(data["y_train"].std())
model = Normalized(FNO2d(modes=a.modes, width=a.width, n_layers=a.layers, padding=a.padding), x_mean, x_std, y_std)
name = a.name or f"darcy_s{n}"
print(f"Darcy {n}x{n}: 학습 {len(data['x_train'])}, 시험 {len(data['x_test'])}")
out, errs, device = run_experiment(name, model, data, a,
                                   extra_config=dict(model="FNO2d", resolution=n, data_meta=d["meta"]))

model.eval()
with torch.no_grad():
    pred = model(torch.as_tensor(data["x_test"][:3], device=device)).cpu().numpy()
fig, ax = plt.subplots(3, 4, figsize=(13, 9))
for i in range(3):
    t = data["y_test"][i]
    for j, (img, title, cmap) in enumerate([(data["x_test"][i], "a", "coolwarm"), (t, "solver u", "viridis"),
                                            (pred[i], "FNO u", "viridis"), (pred[i] - t, "FNO - solver", "RdBu_r")]):
        im = ax[i, j].imshow(img.T, origin="lower", extent=[0, 1, 0, 1], cmap=cmap)
        ax[i, j].set_title(f"#{i} {title}" + (f" (rel err {errs[i]:.1e})" if j == 3 else ""), fontsize=9)
        plt.colorbar(im, ax=ax[i, j], fraction=0.046)
plt.tight_layout(); plt.savefig(f"{out}/examples.png", dpi=100); plt.close()
print(f"결과: {out}/")
