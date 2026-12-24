"""1/8: 보고서·README 용 대표 그림을 results/ 의 기록에서 한 번에 다시 그려요 (모델·데이터 없이, CPU 몇 초).

사용법:  python scripts/make_report_figures.py
결과:    results/figures/*.png  (기록이 없는 그림은 건너뛰고 이유를 출력해요)
"""
import glob
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "results/figures"
os.makedirs(OUT, exist_ok=True)
made, skipped = [], []
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def hist(run):
    p = f"results/{run}/history.json"
    return json.load(open(p)) if os.path.exists(p) else None


def config(run):
    p = f"results/{run}/config.json"
    return json.load(open(p)) if os.path.exists(p) else None


def figure(name):
    def deco(fn):
        try:
            fn()
            made.append(name)
        except Exception as e:                      # 기록이 없으면 건너뜀
            skipped.append(f"{name}: {type(e).__name__} {e}")
            plt.close("all")
        return fn
    return deco


@figure("1_burgers_resolution.png")
def _():
    r = json.load(open("results/nu0.01_s128/resolution.json"))
    n = [x["n"] for x in r["rows"]]
    plt.figure(figsize=(5.5, 3.8))
    plt.semilogx(n, [100 * x["subsample"] for x in r["rows"]], "o-", base=2, label="input subsampled (aliased)")
    plt.semilogx(n, [100 * x["fourier"] for x in r["rows"]], "s--", base=2, label="input Fourier-resampled")
    plt.axvline(r["train_resolution"], color="gray", ls=":", label="training resolution")
    plt.xlabel("evaluation grid points N"); plt.ylabel("test relative L2 (%)"); plt.legend(fontsize=8)
    plt.title("Burgers FNO: zero-shot resolution transfer")
    plt.tight_layout(); plt.savefig(f"{OUT}/1_burgers_resolution.png", dpi=130); plt.close()


@figure("2_data_vs_model_size.png")
def _():
    base = "nu0.01_s128"
    ntr = [(n, hist(f"{base}_ntr{n}")) for n in [100, 300]] + [(1000, hist(base))]
    size = [(f"w{w}", f"{base}_w{w}") for w in [16, 32]] + [(f"m{m}", f"{base}_m{m}") for m in [4, 8]] + [("base", base), ("m32", f"{base}_m32")]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    pts = [(n, h["summary"]["test_rel_l2_mean"]) for n, h in ntr if h]
    ax[0].loglog([p[0] for p in pts], [100 * p[1] for p in pts], "o-")
    ax[0].set_xlabel("training samples"); ax[0].set_ylabel("test relative L2 (%)"); ax[0].set_title("more data")
    for lab, run in size:
        h, c = hist(run), config(run)
        if h and c:
            ax[1].semilogx(c["params"], 100 * h["summary"]["test_rel_l2_mean"], "o", color="C1")
            ax[1].annotate(lab, (c["params"], 100 * h["summary"]["test_rel_l2_mean"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax[1].set_xlabel("parameters"); ax[1].set_title("bigger model (1000 samples)")
    fig.suptitle("Burgers nu=0.01: data, not model size, is the bottleneck")
    plt.tight_layout(); plt.savefig(f"{OUT}/2_data_vs_model_size.png", dpi=130); plt.close()


@figure("3_stability.png")
def _():
    groups = [("nu0.1 base", "stab_nu0.1_base"), ("nu0.1 loss floor", "stab_nu0.1_eps"), ("nu0.1 keep-best", "stab_nu0.1_best"),
              ("nu0.1 both", "stab_nu0.1_both"), ("nu0.01 base", "stab_nu0.01_base"), ("nu0.01 both", "stab_nu0.01_both")]
    plt.figure(figsize=(8, 3.8))
    for i, (lab, pre) in enumerate(groups):
        vals = [100 * hist(os.path.basename(r))["summary"]["test_rel_l2_mean"] for r in sorted(glob.glob(f"results/{pre}_seed*"))]
        if not vals:
            raise FileNotFoundError(pre)
        plt.scatter([i] * len(vals), vals, color="gray", zorder=3)
        plt.errorbar(i, np.mean(vals), yerr=np.std(vals, ddof=1), fmt="o", color="C0", capsize=6, ms=8, zorder=4)
    plt.xticks(range(len(groups)), [g[0] for g in groups], rotation=15); plt.yscale("log")
    plt.ylabel("test relative L2 (%)"); plt.title("training instability at nu=0.1 and its fix (3 seeds each)")
    plt.tight_layout(); plt.savefig(f"{OUT}/3_stability.png", dpi=130); plt.close()


@figure("4_speed_vs_accuracy.png")
def _():
    b = json.load(open("results/benchmark.json"))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a_, key, err_key, scale, ylab in [(ax[0], "burgers", "rel_l2", 100, "relative L2 error (%)"),
                                          (ax[1], "device", "rms_mV", 1, "potential RMS error (mV)")]:
        ref_t = None
        for r in b[key]:
            fno = "FNO" in r["method"]
            if fno and r["batch"] == 1:
                continue                                       # 표본당 처리량(큰 배치)만
            if not fno and key == "burgers" and r["batch"] == 1:
                continue
            label = r["method"].replace(" (정답)", "")
            if ("N=1024" in label) or ("h=0.5" in label):     # 정답 솔버: 오차 0 이라 세로선으로
                ref_t = r["ms_per_sample"]
                continue
            e = r[err_key] * scale
            a_.loglog(r["ms_per_sample"], e, "s" if fno else "o", color="C3" if fno else "C0", ms=8)
            a_.annotate(f"{label} ({r['hw']})", (r["ms_per_sample"], e), fontsize=7, xytext=(5, -11) if fno else (5, 3), textcoords="offset points")
        if ref_t:
            a_.axvline(ref_t, color="gray", ls="--", lw=1)
            a_.text(ref_t, a_.get_ylim()[0] * 1.5, " reference solver", rotation=90, fontsize=7, color="gray", va="bottom")
        a_.set_xlabel("time per sample (ms, batched)"); a_.set_ylabel(ylab)
    ax[0].set_title("1D Burgers: cheap spectral solver, little to gain")
    ax[1].set_title("2D device: expensive Newton solver, FNO pays off")
    plt.tight_layout(); plt.savefig(f"{OUT}/4_speed_vs_accuracy.png", dpi=130); plt.close()


@figure("5_device_ood.png")
def _():
    d = json.load(open("results/device_ood.json"))
    rows = d["sets"]
    lab = [r["set"] for r in rows]
    y = np.arange(len(rows))[::-1]
    plt.figure(figsize=(7.5, 4.2))
    plt.barh(y, [r["rms_mV"] for r in rows], color=["C2"] + ["C0"] * (len(rows) - 1), alpha=0.8, label="single model")
    if "ens_rms_mV" in rows[0]:
        plt.plot([r["ens_rms_mV"] for r in rows], y, "k|", ms=14, mew=2, label="ensemble mean (5)")
    plt.yticks(y, lab, fontsize=8); plt.xscale("log"); plt.xlabel("potential RMS error (mV)")
    plt.title("device FNO outside the training distribution (one parameter at a time)")
    plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(f"{OUT}/5_device_ood.png", dpi=130); plt.close()


@figure("6_failure_detection.png")
def _():
    f = json.load(open("results/failure_detection.json"))
    rec = f["records"]
    err = np.array([r["err"] for r in rec]); ood = np.array([r["ood"] for r in rec])
    newt = np.array([r["newton"] for r in rec]); spr = np.array([r["spread"] for r in rec])
    ratio = np.median(np.array([r["err_ens"] for r in rec]) / np.maximum(spr, 1e-9))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a_, s, lab in [(ax[0], newt, "Newton one-step correction (mV)"), (ax[1], spr * ratio, f"ensemble std x {ratio:.1f} (mV)")]:
        a_.loglog(s[~ood], err[~ood], "o", ms=3, alpha=0.6, label="in distribution")
        a_.loglog(s[ood], err[ood], "^", ms=3, alpha=0.6, label="out of distribution")
        lim = [max(min(s.min(), err.min()), 1e-2), max(s.max(), err.max())]
        a_.plot(lim, lim, "k:", lw=1, label="estimate = true")
        a_.set_xlabel(lab); a_.set_ylabel("true RMS error (mV)"); a_.legend(fontsize=7)
    sm = f["summary"]
    ax[0].set_title(f"physics-based: Spearman {sm['newton_spearman']:.2f}, AUROC {sm['newton_auroc']:.2f}")
    ax[1].set_title(f"ensemble: Spearman {sm['spread_spearman']:.2f}, AUROC {sm['spread_auroc']:.2f}")
    plt.tight_layout(); plt.savefig(f"{OUT}/6_failure_detection.png", dpi=130); plt.close()


@figure("7_newton_warmstart.png")
def _():
    s = json.load(open("results/newton_warmstart.json"))["summary"]
    name = list(s)[0]
    m = s[name]
    labels = ["Newton 0.5 nm\n(reference)", "Newton 0.5 nm\nFNO init", "FNO only", "FNO + 1 Newton\nstep (1 nm)", "Newton 1 nm"]
    t = [m["t_A"], m["t_B"], m["t_C"], m["t_D"], m["t_E"]]
    e = ["0 (ref)", "same as ref", f"{m['err_C']:.2f} mV", f"{m['err_D']:.2f} mV", f"{m['err_E']:.2f} mV"]
    plt.figure(figsize=(8, 3.8))
    bars = plt.bar(range(5), [1e3 * x for x in t], color=["gray", "C2", "C3", "C1", "C0"])
    for b_, txt in zip(bars, e):
        plt.text(b_.get_x() + b_.get_width() / 2, b_.get_height() * 1.08, txt, ha="center", fontsize=8)
    plt.yscale("log"); plt.xticks(range(5), labels, fontsize=8); plt.ylabel("time per sample (ms, CPU 1 core)")
    plt.title(f"FNO as a Newton initial guess (in distribution): iterations {m['iters_A']:.0f} -> {m['iters_B']:.0f}")
    plt.tight_layout(); plt.savefig(f"{OUT}/7_newton_warmstart.png", dpi=130); plt.close()


@figure("8_pino.png")
def _():
    rows = json.load(open("results/pino_summary.json"))
    plt.figure(figsize=(5.5, 3.8))
    for n in sorted({r["n_train"] for r in rows}):
        rs = sorted([r for r in rows if r["n_train"] == n], key=lambda r: r["lam"])
        x = [max(r["lam"], 0.01) for r in rs]
        plt.errorbar(x, [r["rms"] for r in rs], yerr=[r["rms_std"] for r in rs], fmt="o-", capsize=4, label=f"{n} training samples")
    plt.xscale("log"); plt.yscale("log"); plt.xlabel("physics loss weight lambda (0 plotted at 0.01)")
    plt.ylabel("potential RMS error (mV)"); plt.legend(fontsize=8); plt.title("physics-informed loss vs data size")
    plt.tight_layout(); plt.savefig(f"{OUT}/8_pino.png", dpi=130); plt.close()


@figure("9_device_example.png")
def _():
    src = next(p for p in ["results/device_ens_s0/examples.png", "results/device_all/examples.png"] if os.path.exists(p))
    shutil.copy(src, f"{OUT}/9_device_example.png")


print("만든 그림:", ", ".join(made) if made else "없음")
for s in skipped:
    print("  건너뜀 —", s)
print(f"위치: {OUT}/")
