"""학습 여러 개를 GPU 에 동시에 올려 돌려요 (12/24~).

작은 모델은 GPU 가 대부분 놀고 있어서, 동시에 여러 개를 돌려도 하나일 때와 시간이 비슷해요.
Kaggle 'GPU T4 x2' 면 GPU 2 개 × 동시 3 개 = 6 개가 한꺼번에 돌아요.

작업 파일 (한 줄에 하나, '#' 줄과 빈 줄은 무시):
    darcy_s41 | python scripts/train_darcy.py --sub 4 --epochs 500 --name darcy_s41
    don       | python scripts/train_deeponet.py --data data/burgers_nu0.01.npz --sub 8 --name don

사용법:  python scripts/run_parallel.py jobs.txt [--per-gpu 3] [--cpu-slots 1]
로그:    results/logs/<이름>.log  (실시간으로 보려면: tail -f results/logs/<이름>.log)
"""
import argparse
import os
import subprocess
import sys
import time


def gpu_count():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20).stdout
        return sum(1 for line in out.splitlines() if line.startswith("GPU "))
    except Exception:
        return 0


def read_jobs(path):
    jobs = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, cmd = (s.strip() for s in line.split("|", 1))
        jobs.append((name, cmd))
    return jobs


def last_result_line(log):
    try:
        lines = open(log, encoding="utf-8", errors="replace").read().splitlines()
    except OSError:
        return ""
    for line in reversed(lines):
        if "시험 상대 L2" in line or "Error" in line or "error" in line:
            return line.strip()
    return lines[-1].strip() if lines else ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("jobs")
    p.add_argument("--per-gpu", type=int, default=3, help="GPU 하나에 동시에 올릴 학습 수")
    p.add_argument("--cpu-slots", type=int, default=1, help="GPU 가 없을 때 동시에 돌릴 수")
    p.add_argument("--log-dir", default="results/logs")
    a = p.parse_args()

    jobs = read_jobs(a.jobs)
    n_gpu = gpu_count()
    slots = [(g, k) for g in range(n_gpu) for k in range(a.per_gpu)] if n_gpu else [(None, k) for k in range(a.cpu_slots)]
    os.makedirs(a.log_dir, exist_ok=True)
    print(f"작업 {len(jobs)} 개, GPU {n_gpu} 개, 동시 실행 {len(slots)} 개")

    queue = list(jobs)
    running = {}                     # slot → (name, Popen, 시작 시각, 로그 파일)
    results = []
    t0 = time.perf_counter()
    while queue or running:
        for slot in slots:
            if slot not in running and queue:
                name, cmd = queue.pop(0)
                env = dict(os.environ, PYTHONUNBUFFERED="1")
                if slot[0] is not None:
                    env["CUDA_VISIBLE_DEVICES"] = str(slot[0])
                log = os.path.join(a.log_dir, f"{name}.log")
                fh = open(log, "w", encoding="utf-8")
                proc = subprocess.Popen(cmd, shell=True, stdout=fh, stderr=subprocess.STDOUT, env=env)
                running[slot] = (name, proc, time.perf_counter(), log, fh)
                where = f"GPU {slot[0]}" if slot[0] is not None else "CPU"
                print(f"[{time.perf_counter() - t0:6.0f} s] 시작  {name:28s} ({where})", flush=True)
        time.sleep(2)
        for slot, (name, proc, ts, log, fh) in list(running.items()):
            if proc.poll() is not None:
                fh.close()
                dt = time.perf_counter() - ts
                ok = proc.returncode == 0
                results.append((name, ok, dt, last_result_line(log)))
                print(f"[{time.perf_counter() - t0:6.0f} s] {'완료' if ok else '실패'}  {name:28s} {dt:6.0f} s  {last_result_line(log)}", flush=True)
                del running[slot]

    total = time.perf_counter() - t0
    serial = sum(r[2] for r in results)
    print(f"\n전체 {total:.0f} s (하나씩 돌렸다면 약 {serial:.0f} s, {serial / max(total, 1):.1f} 배 빠름)")
    failed = [r[0] for r in results if not r[1]]
    if failed:
        print(f"[!] 실패한 작업: {', '.join(failed)}  → {a.log_dir}/<이름>.log 를 확인하세요")
        sys.exit(1)


if __name__ == "__main__":
    main()
