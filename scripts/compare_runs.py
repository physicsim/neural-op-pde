"""results/*/ 의 학습 기록을 한 표로 모아요.

사용법:  python scripts/compare_runs.py              # 전부
         python scripts/compare_runs.py nu0.1        # 이름에 'nu0.1' 이 들어간 것만
결과:    화면 출력 + results/runs_table.md
"""
import glob
import json
import os
import sys

filt = sys.argv[1] if len(sys.argv) > 1 else ""
rows = []
for cfg_path in sorted(glob.glob("results/*/config.json")):
    run = os.path.dirname(cfg_path)
    name = os.path.basename(run)
    hist_path = os.path.join(run, "history.json")
    if filt not in name or not os.path.exists(hist_path):
        continue
    c = json.load(open(cfg_path))
    h = json.load(open(hist_path))
    s = h.get("summary", {})
    m = c.get("data_meta", {})
    rows.append({
        "이름": name,
        "모델": c.get("model", "FNO1d"),
        "nu": m.get("nu", ""),
        "해상도": c.get("resolution", ""),
        "학습 수": c.get("n_train", ""),
        "modes": c.get("modes", ""),
        "width": c.get("width", ""),
        "파라미터": f"{c.get('params', 0):,}",
        "epoch": c.get("epochs", ""),
        "시험 평균": f"{s.get('test_rel_l2_mean', float('nan')):.2e}",
        "시험 최대": f"{s.get('test_rel_l2_max', float('nan')):.2e}",
        "학습 마지막": f"{h['train_rel_l2'][-1]:.2e}",
        "기준선": f"{s.get('baseline_heat_rel_l2', float('nan')):.2e}" if "baseline_heat_rel_l2" in s else "",
        "시간(s)": s.get("train_time_s", ""),
        "장치": c.get("device", ""),
    })

if not rows:
    print("기록이 없어요. results/<이름>/config.json 과 history.json 이 있는지 확인하세요.")
    sys.exit()
keys = list(rows[0].keys())
lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
lines += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
table = "\n".join(lines)
print(table)
with open("results/runs_table.md", "w") as f:
    f.write(table + "\n")
print("\n저장: results/runs_table.md")
