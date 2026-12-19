"""DeepONet 으로 Burgers 학습 → 같은 데이터의 FNO 와 비교 (12/26).

예시
  python scripts/train_deeponet.py --data data/burgers_nu0.01.npz --sub 8 --epochs 500 --name don_nu0.01_s128
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nop.data.burgers_data import load_burgers  # noqa: E402
from nop.experiment import add_train_args, run_experiment  # noqa: E402
from nop.models.deeponet import DeepONet1d  # noqa: E402
from nop.solvers.spectral1d import heat  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--sub", type=int, default=8)
p.add_argument("--n-train", type=int, default=1000)
p.add_argument("--p", type=int, default=128, help="기저 함수 개수")
p.add_argument("--width", type=int, default=256)
p.add_argument("--depth", type=int, default=3)
p.add_argument("--periodic-features", type=int, default=4)
add_train_args(p)
a = p.parse_args()

d = load_burgers(a.data, sub=a.sub)
data = {"x_train": d["x_train"][:a.n_train], "y_train": d["y_train"][:a.n_train],
        "x_test": d["x_test"], "y_test": d["y_test"]}
n = data["x_train"].shape[-1]
torch.manual_seed(a.seed)
model = DeepONet1d(n_sensors=n, p=a.p, width=a.width, depth=a.depth, periodic_features=a.periodic_features)
heat_err = np.mean(np.linalg.norm(heat(d["x_test"].astype(float), d["meta"]["nu"], d["meta"]["t_end"]) - d["y_test"], axis=-1)
                   / np.linalg.norm(d["y_test"], axis=-1))
name = a.name or f"don_{os.path.splitext(os.path.basename(a.data))[0]}_s{n}"
run_experiment(name, model, data, a, baseline=("heat", heat_err),
               extra_config=dict(model="DeepONet1d", resolution=n, data_meta=d["meta"]))
