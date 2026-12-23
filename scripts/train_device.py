"""12/31: 도핑·게이트 → 전위 FNO 2D 학습.

예시
  python scripts/train_device.py --epochs 3 --log-every 1 --name device_cpu_test      # CPU 시험
  python scripts/train_device.py --epochs 500 --name device_all                        # GPU 본 학습
  python scripts/train_device.py --channels 0 1 --epochs 500 --name device_no_gate     # 게이트 위치 채널 빼기
  python scripts/train_device.py --pino 0.1 --epochs 500 --name device_pino0.1          # 1/2 물리 잔차 손실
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
from nop.data.device_data import load_device, physics_arrays  # noqa: E402
from nop.physics import DeviceResidual, bc_mv, residual_mv  # noqa: E402
from nop.experiment import add_train_args, run_experiment  # noqa: E402
from nop.models.fno import FNO2d, ChannelNormalized  # noqa: E402
from nop.train import pick_device  # noqa: E402


def build_model(cfg, x_mean=None, x_std=None, y_mean=0.0, y_std=1.0):
    C = len(cfg["channels"])
    net = FNO2d(modes=cfg["modes"], width=cfg["width"], n_layers=cfg["layers"], in_channels=C, padding=cfg["padding"])
    return ChannelNormalized(net, np.zeros(C) if x_mean is None else x_mean, np.ones(C) if x_std is None else x_std, y_mean, y_std)


def mv_errors(model, X, Y, device, batch=50):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(torch.as_tensor(X[i:i + batch], device=device)).cpu().numpy())
    P = np.concatenate(out)
    err = P - Y
    return P, 1e3 * np.sqrt((err ** 2).mean(axis=(1, 2))), 1e3 * np.abs(err).max(axis=(1, 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/device.npz")
    p.add_argument("--channels", type=int, nargs="+", default=[0, 1, 2], help="0 도핑, 1 게이트 전압, 2 게이트 위치")
    p.add_argument("--n-train", type=int, default=1000)
    p.add_argument("--modes", type=int, default=12)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--padding", type=int, default=8)
    p.add_argument("--pino", type=float, default=0.0, help="물리 잔차 손실 가중치 λ (0 이면 끔)")
    p.add_argument("--pino-bc", type=float, default=1.0, help="경계 오차 항의 상대 가중치 (λ 에 곱함)")
    add_train_args(p)
    a = p.parse_args()

    d = load_device(a.data, channels=a.channels)
    data = {"x_train": d["x_train"][:a.n_train], "y_train": d["y_train"][:a.n_train], "x_test": d["x_test"], "y_test": d["y_test"]}
    X = data["x_train"]
    torch.manual_seed(a.seed)
    cfg = dict(channels=a.channels, modes=a.modes, width=a.width, layers=a.layers, padding=a.padding)
    model = build_model(cfg, X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6,
                        data["y_train"].mean(), data["y_train"].std())
    name = a.name or "device"
    print(f"소자 데이터 {X.shape[1]}x{X.shape[2]}, 채널 {a.channels}: 학습 {len(X)}, 시험 {len(data['x_test'])}")
    from nop.train import pick_device
    dev = pick_device(a.device)
    resmod = DeviceResidual().to(dev)
    extra = None
    if a.pino > 0:
        n_val = int(round(len(X) * a.val_frac))
        pa = physics_arrays(d["params_train"][:a.n_train][:len(X) - n_val])
        Nt = torch.tensor(pa["N"], dtype=torch.float32, device=dev)
        Ut = torch.tensor(pa["unk"], device=dev)
        Bt = torch.tensor(pa["bc"], dtype=torch.float32, device=dev)

        def extra(pred, idx):
            # 잔차와 경계 오차를 V_T 단위 제곱 평균으로 (데이터 손실은 상대 L2 로 0.01 크기)
            r = resmod(pred, Nt[idx], Ut[idx])
            res = (r ** 2).sum() / Ut[idx].sum()
            bc = ((pred / 0.025852 - Bt[idx]) ** 2 * (~Ut[idx])).sum() / (~Ut[idx]).sum()
            return a.pino * (res + a.pino_bc * bc)
        print(f"물리 잔차 손실 켬: λ = {a.pino}, 경계 가중 {a.pino_bc}")
    out, errs, device = run_experiment(name, model, data, a, extra_config=dict(model="FNO2d-device", data_meta=d["meta"]),
                                       extra_loss=extra)

    P, rms, mx = mv_errors(model, data["x_test"], data["y_test"], device)
    import json
    h = json.load(open(f"{out}/history.json"))
    pt = physics_arrays(d["params_test"])
    with torch.no_grad():
        Pt = torch.tensor(P, dtype=torch.float32, device=device)
        Nt2 = torch.tensor(pt["N"], dtype=torch.float32, device=device); Ut2 = torch.tensor(pt["unk"], device=device)
        res = residual_mv(resmod.to(device), Pt, Nt2, Ut2).cpu().numpy()
        bce = bc_mv(Pt, torch.tensor(pt["bc"], dtype=torch.float32, device=device), Ut2).cpu().numpy()
        res_true = residual_mv(resmod, torch.tensor(data["y_test"], device=device), Nt2, Ut2).cpu().numpy()
    h["summary"].update(test_rms_mV_mean=float(rms.mean()), test_rms_mV_max=float(rms.max()), test_maxabs_mV_mean=float(mx.mean()),
                        test_residual_mV_mean=float(res.mean()), test_bc_mV_mean=float(bce.mean()),
                        truth_residual_mV_mean=float(res_true.mean()))
    print(f"물리 잔차 (야코비 환산): 예측 {res.mean():.2f} mV, 정답 자체 {res_true.mean():.2f} mV (h=0.5 로 푼 정답을 1 nm 격자에서 잰 바닥), "
          f"경계 오차 {bce.mean():.2f} mV")
    json.dump(h, open(f"{out}/history.json", "w"), indent=1)
    print(f"전위 오차: RMS 평균 {rms.mean():.2f} mV (최악 표본 {rms.max():.1f} mV), 점별 최대 오차 평균 {mx.mean():.1f} mV")

    g_ext = [0, 96, 48, -3]
    fig, ax = plt.subplots(3, 3, figsize=(14, 8))
    for i in range(3):
        t = data["y_test"][i]
        for j, (img, title, cmap) in enumerate([(t, "solver phi (V)", "viridis"), (P[i], "FNO phi (V)", "viridis"),
                                                (1e3 * (P[i] - t), f"FNO - solver (mV), RMS {rms[i]:.1f}", "RdBu_r")]):
            kw = dict(vmin=-np.abs(img).max(), vmax=np.abs(img).max()) if j == 2 else {}
            im = ax[i, j].imshow(img, extent=g_ext, cmap=cmap, aspect="auto", **kw)
            ax[i, j].set_title(f"#{i} {title}", fontsize=9)
            plt.colorbar(im, ax=ax[i, j], fraction=0.046)
    plt.tight_layout(); plt.savefig(f"{out}/examples.png", dpi=100); plt.close()
    print(f"결과: {out}/")
