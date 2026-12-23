"""1/1–1/6 평가 스크립트들이 같이 쓰는 도구: 모델 불러오기, 예측, 평가 데이터 모으기."""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nop.data.device_data import load_device  # noqa: E402
from train_device import build_model  # noqa: E402


def load_runs(runs, device="cpu"):
    models, cfgs = [], []
    for r in runs:
        c = json.load(open(os.path.join(r, "config.json")))
        m = build_model(c)
        m.load_state_dict(torch.load(os.path.join(r, "model.pt"), map_location=device))
        models.append(m.to(device).eval())
        cfgs.append(c)
    return models, cfgs


def predict(model, X, device="cpu", batch=50):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(torch.as_tensor(X[i:i + batch], device=device)).cpu().numpy())
    return np.concatenate(out)


def rms_mv(P, Y):
    return 1e3 * np.sqrt(((P - Y) ** 2).mean(axis=(1, 2)))


def rel_l2(P, Y):
    return np.linalg.norm((P - Y).reshape(len(Y), -1), axis=1) / np.linalg.norm(Y.reshape(len(Y), -1), axis=1)


def eval_sets(data_path, ood_path, channels):
    """[(세트 이름, X, Y, params)] : 시험 세트 + 분포 밖 세트들."""
    sets = []
    d = load_device(data_path, channels=channels)
    sets.append(("시험 (학습 분포)", d["x_test"], d["y_test"], d["params_test"]))
    if ood_path and os.path.exists(ood_path):
        f = np.load(ood_path)
        names = json.loads(str(f["names"]))
        for i, nm in enumerate(names):
            if i == 0:
                continue                                    # '학습 분포' 세트는 시험 세트와 같은 분포라 생략
            sets.append((nm, f[f"x_{i}"][..., channels], f[f"y_{i}"], f[f"params_{i}"]))
    return sets
