"""학습 루프 (CPU/GPU 공통).

손실: 상대 L2 오차  ||u_pred - u|| / ||u||  를 표본마다 구해 평균 (논문과 같은 지표).
최적화: Adam + StepLR (논문: lr 1e-3, 100 epoch 마다 0.5 배; 여기선 step 을 인자로 받음)
"""
import time

import numpy as np
import torch


def rel_l2(pred, true):
    """표본별 상대 L2 오차 (B,). 마지막 축이 격자."""
    diff = (pred - true).flatten(1).norm(dim=1)
    return diff / true.flatten(1).norm(dim=1)


def pick_device(device="auto"):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


@torch.no_grad()
def evaluate(model, x, y, device, batch_size=100):
    """전체 표본의 상대 L2 오차 배열 (numpy)."""
    model.eval()
    errs = []
    for i in range(0, len(x), batch_size):
        xb = torch.as_tensor(x[i:i + batch_size], device=device)
        yb = torch.as_tensor(y[i:i + batch_size], device=device)
        errs.append(rel_l2(model(xb), yb).cpu())
    return torch.cat(errs).numpy()


def train(model, x_train, y_train, x_test, y_test, epochs=500, batch_size=20, lr=1e-3,
          weight_decay=1e-4, step_size=100, gamma=0.5, device="auto", log_every=10, seed=0, log=print):
    """반환: history dict (epoch 별 학습 손실, 시험 오차, 시간)."""
    device = pick_device(device)
    torch.manual_seed(seed)
    model.to(device)
    xt = torch.as_tensor(x_train, device=device)
    yt = torch.as_tensor(y_train, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=step_size, gamma=gamma)
    g = torch.Generator(device="cpu").manual_seed(seed)

    hist = {"epoch": [], "train_rel_l2": [], "test_rel_l2": [], "lr": [], "time_s": []}
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(xt), generator=g).to(device)
        total = 0.0
        for i in range(0, len(xt), batch_size):
            idx = perm[i:i + batch_size]
            loss = rel_l2(model(xt[idx]), yt[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        if ep % log_every == 0 or ep == 1 or ep == epochs:
            test_err = float(np.mean(evaluate(model, x_test, y_test, device)))
            hist["epoch"].append(ep)
            hist["train_rel_l2"].append(total / len(xt))
            hist["test_rel_l2"].append(test_err)
            hist["lr"].append(opt.param_groups[0]["lr"])
            hist["time_s"].append(round(time.perf_counter() - t0, 1))
            if log:
                log(f"epoch {ep:4d}  학습 {total / len(xt):.4e}  시험 {test_err:.4e}  "
                    f"lr {opt.param_groups[0]['lr']:.1e}  {time.perf_counter() - t0:6.0f} s")
    return hist
