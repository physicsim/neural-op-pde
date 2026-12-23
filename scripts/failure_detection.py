"""1/4 + 1/6: 정답 없이 실패를 감지하기, 앙상블 불확실성 보정.

감지기 세 가지 (모두 정답 없이 계산):
  1. 야코비 잔차  : 노드마다 방정식 위반을 그 노드의 '뻣뻣함'으로 나눈 값 (nop.physics.DeviceResidual)
  2. 뉴턴 한 걸음 : J δ = −F 를 풀어 얻은 보정량 δ 의 크기 (nop.physics.newton_correction_mv)
  3. 앙상블 분산  : 시드만 다른 모델 여러 개의 예측이 서로 얼마나 다른가

평가: 진짜 오차와의 순위 상관(Spearman), 실패(진짜 오차 > 학습 분포 중앙값의 3 배) 감지 AUROC,
      그리고 앙상블 표준편차가 실제 오차의 크기를 맞히는지(보정, calibration).

사용법:  python scripts/failure_detection.py results/device_ens_s0 results/device_ens_s1 ... (2 개 이상)
결과:    results/failure_detection.md, .json, failure_detection.png
"""
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from device_tools import eval_sets, load_runs, predict, rms_mv  # noqa: E402
from nop.data.device_data import physics_arrays  # noqa: E402
from nop.physics import DeviceResidual, newton_correction_mv, residual_mv  # noqa: E402


def auroc(score, label):
    """실패(label=1)를 score 가 높은 쪽으로 가르는 능력. 0.5 = 동전 던지기, 1 = 완벽 (Mann-Whitney U)."""
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


runs = [r.rstrip("/") for r in sys.argv[1:]]
assert len(runs) >= 2, "앙상블 비교를 위해 모델이 2 개 이상 필요해요"
models, cfgs = load_runs(runs)
sets = eval_sets(cfgs[0]["data"], "data/device_ood.npz", cfgs[0]["channels"])
R = DeviceResidual()
recs = []
t_newton = []
for si, (name, X, Y, P) in enumerate(sets):
    n = min(len(X), 100)
    X, Y, P = X[:n], Y[:n], P[:n]
    preds = np.stack([predict(m, X) for m in models])          # (M, n, ny, nx)
    p0, pm = preds[0], preds.mean(0)
    pa = physics_arrays(P)
    with torch.no_grad():
        jac = residual_mv(R, torch.tensor(p0), torch.tensor(pa["N"], dtype=torch.float32), torch.tensor(pa["unk"])).numpy()
    newt = []
    for i in range(n):
        t0 = time.perf_counter()
        newt.append(newton_correction_mv(p0[i], P[i])[0])
        t_newton.append(time.perf_counter() - t0)
    spread = 1e3 * np.sqrt(preds.var(0, ddof=1).mean(axis=(1, 2)))
    for i in range(n):
        recs.append(dict(set=name, ood=si > 0, err=float(rms_mv(p0[i:i + 1], Y[i:i + 1])[0]),
                         err_ens=float(rms_mv(pm[i:i + 1], Y[i:i + 1])[0]), jac=float(jac[i]), newton=float(newt[i]),
                         spread=float(spread[i])))
    print(f"  {name:28s} {n} 개 처리", flush=True)

err = np.array([r["err"] for r in recs]); err_ens = np.array([r["err_ens"] for r in recs])
ood = np.array([r["ood"] for r in recs])
thr = 3 * np.median(err[~ood])
fail = err > thr
summary = dict(n=len(recs), failure_threshold_mV=float(thr), n_fail=int(fail.sum()),
               newton_ms_per_sample=float(1e3 * np.mean(t_newton)))
lines = [f"실패 기준: 단일 모델 RMS 오차 > {thr:.1f} mV (학습 분포 중앙값의 3 배), 실패 {fail.sum()} / {len(recs)} 개", "",
         "| 감지기 | 진짜 오차와 순위 상관 | 실패 감지 AUROC | 비고 |", "|---|---|---|---|"]
for key, label, note in [("jac", "야코비 잔차", "노드 하나만 봄"),
                         ("newton", "뉴턴 한 걸음 보정량", f"희소 선형계 1 번, 표본당 {summary['newton_ms_per_sample']:.0f} ms"),
                         ("spread", "앙상블 표준편차", f"모델 {len(models)} 개 예측")]:
    s = np.array([r[key] for r in recs])
    rho, a = float(spearmanr(err, s)[0]), auroc(s, fail)
    summary[f"{key}_spearman"], summary[f"{key}_auroc"] = rho, a
    lines.append(f"| {label} | {rho:.2f} | {a:.2f} | {note} |")

# 보정: 앙상블 표준편차 vs 앙상블 평균의 실제 오차, 뉴턴 추정 vs 단일 모델 실제 오차
spread = np.array([r["spread"] for r in recs]); newt = np.array([r["newton"] for r in recs])
q = np.quantile(spread, np.linspace(0, 1, 6))
lines += ["", "**보정 (앙상블 표준편차 구간별 실제 오차)**", "", "| 표준편차 구간 (mV) | 평균 표준편차 | 앙상블 실제 오차 | 비율 (오차/표준편차) |", "|---|---|---|---|"]
calib = []
for lo, hi in zip(q[:-1], q[1:]):
    m = (spread >= lo) & (spread <= hi)
    calib.append((float(spread[m].mean()), float(err_ens[m].mean())))
    lines.append(f"| {lo:.1f} – {hi:.1f} | {spread[m].mean():.2f} | {err_ens[m].mean():.2f} | {err_ens[m].mean() / spread[m].mean():.1f} |")
summary["calibration_bins"] = calib
summary["newton_over_err_median"] = float(np.median(newt / err))
summary["ens_vs_single_in_dist"] = dict(single=float(err[~ood].mean()), ensemble=float(err_ens[~ood].mean()))
lines += ["", f"뉴턴 추정 / 실제 오차 (중앙값): {summary['newton_over_err_median']:.2f}  (1 에 가까울수록 정확한 오차 추정)",
          f"학습 분포 RMS 오차: 단일 {err[~ood].mean():.2f} mV → 앙상블 평균 {err_ens[~ood].mean():.2f} mV",
          f"분포 밖 RMS 오차: 단일 {err[ood].mean():.2f} mV → 앙상블 평균 {err_ens[ood].mean():.2f} mV"]
text = "\n".join(lines)
print("\n" + text)
open("results/failure_detection.md", "w").write(text + "\n")
json.dump(dict(summary=summary, records=recs), open("results/failure_detection.json", "w"), indent=1, ensure_ascii=False)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
for a_, key, lab in zip(ax, ["jac", "newton", "spread"], ["Jacobi residual (mV)", "Newton one-step correction (mV)", "ensemble std (mV)"]):
    s = np.array([r[key] for r in recs])
    a_.loglog(s[~ood], err[~ood], "o", ms=3, alpha=0.6, label="in distribution")
    a_.loglog(s[ood], err[ood], "^", ms=3, alpha=0.6, label="out of distribution")
    a_.axhline(thr, color="red", ls="--", lw=1, label="failure threshold")
    if key == "newton":
        lim = [min(s.min(), err.min()), max(s.max(), err.max())]
        a_.plot(lim, lim, "k:", lw=1, label="estimate = true")
    a_.set_xlabel(lab); a_.set_ylabel("true RMS error (mV)"); a_.grid(alpha=0.3, which="both"); a_.legend(fontsize=7)
    a_.set_title(f"Spearman {summary[key + '_spearman']:.2f}, AUROC {summary[key + '_auroc']:.2f}", fontsize=10)
plt.tight_layout(); plt.savefig("results/failure_detection.png", dpi=110); plt.close()
print("저장: results/failure_detection.md, .json, failure_detection.png")
