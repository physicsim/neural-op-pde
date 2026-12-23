"""학습 루프 (CPU/GPU 공통).

손실: 상대 L2 오차  ||u_pred - u|| / ||u||  를 표본마다 구해 평균 (논문과 같은 지표).
최적화: Adam + StepLR (논문: lr 1e-3, 100 epoch 마다 0.5 배; 여기선 step 을 인자로 받음)

안정화 옵션 (12/23 추가, ν=0.1 학습 불안정 대응)
  loss_eps : 손실 분모에 바닥값  ||e|| / (||u|| + eps * median||u||).  출력이 거의 0 인 표본이
             손실과 기울기를 지배하지 않게 해요. 보고하는 오차는 여전히 바닥값 없는 상대 L2 예요.
  val_frac : 학습 세트 끝부분을 검증 세트로 떼어 둬요 (시험 세트는 고르는 데 쓰지 않음).
  keep_best: 매 epoch 검증 오차를 재서 가장 좋았던 시점의 가중치로 끝내요.
"""
import copy
import time

import numpy as np
import torch


def rel_l2(pred, true, floor=0.0):
    """표본별 상대 L2 오차 (B,). 마지막 축이 격자. floor > 0 이면 분모에 더해요."""
    diff = (pred - true).flatten(1).norm(dim=1)
    return diff / (true.flatten(1).norm(dim=1) + floor)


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
          weight_decay=1e-4, step_size=100, gamma=0.5, device="auto", log_every=10, seed=0, log=print,
          loss_eps=0.0, val_frac=0.0, keep_best=False, extra_loss=None):
    """반환: history dict (epoch 별 학습 손실, 검증·시험 오차, 시간).
    extra_loss(pred, idx) → 스칼라 텐서: 배치 손실에 더할 항 (1/2 물리 잔차). idx 는 학습 부분(검증 제외)에서의 표본 번호.
    가장 좋은 시점은 검증 세트의 '데이터 오차'로만 골라요."""
    device = pick_device(device)
    torch.manual_seed(seed)
    model.to(device)
    n_val = int(round(len(x_train) * val_frac))
    if keep_best and n_val == 0:
        raise ValueError("keep_best 는 val_frac > 0 이 필요해요")
    x_val, y_val = x_train[len(x_train) - n_val:], y_train[len(y_train) - n_val:]
    xt = torch.as_tensor(x_train[:len(x_train) - n_val], device=device)
    yt = torch.as_tensor(y_train[:len(y_train) - n_val], device=device)
    floor = float(loss_eps * yt.flatten(1).norm(dim=1).median()) if loss_eps > 0 else 0.0
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=step_size, gamma=gamma)
    g = torch.Generator(device="cpu").manual_seed(seed)

    hist = {"epoch": [], "train_rel_l2": [], "val_rel_l2": [], "test_rel_l2": [], "lr": [], "time_s": [],
            "n_train_used": len(xt), "n_val": n_val, "loss_floor": floor}
    best = (float("inf"), 0, None)
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(xt), generator=g).to(device)
        total = 0.0
        for i in range(0, len(xt), batch_size):
            idx = perm[i:i + batch_size]
            pred = model(xt[idx])
            loss = rel_l2(pred, yt[idx], floor).mean()
            if extra_loss is not None:
                loss = loss + extra_loss(pred, idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        val_err = float(np.mean(evaluate(model, x_val, y_val, device))) if n_val else float("nan")
        if keep_best and val_err < best[0]:
            best = (val_err, ep, copy.deepcopy(model.state_dict()))
        if ep % log_every == 0 or ep == 1 or ep == epochs:
            test_err = float(np.mean(evaluate(model, x_test, y_test, device)))
            hist["epoch"].append(ep)
            hist["train_rel_l2"].append(total / len(xt))
            hist["val_rel_l2"].append(val_err)
            hist["test_rel_l2"].append(test_err)
            hist["lr"].append(opt.param_groups[0]["lr"])
            hist["time_s"].append(round(time.perf_counter() - t0, 1))
            if log:
                v = f"  검증 {val_err:.4e}" if n_val else ""
                log(f"epoch {ep:4d}  학습 {total / len(xt):.4e}{v}  시험 {test_err:.4e}  "
                    f"lr {opt.param_groups[0]['lr']:.1e}  {time.perf_counter() - t0:6.0f} s")
    if keep_best:
        model.load_state_dict(best[2])
        hist["best_epoch"], hist["best_val_rel_l2"] = best[1], best[0]
        if log:
            log(f"검증 오차가 가장 낮았던 epoch {best[1]} 의 가중치로 되돌림 (검증 {best[0]:.4e})")
    return hist
