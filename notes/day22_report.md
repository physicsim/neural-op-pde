# 1/9 — 보고서, README, 테스트, 재현

## 오늘 만든 것
| 파일 | 내용 |
|---|---|
| `README.md` | 결과 먼저. 핵심 결과 표, 대표 그림 4 개, 한계, 재현 표. 맨 위에 영어 요약 한 단락 |
| `docs/report.md` | 기술 보고서: 문제 → 방법 → 결과 (3.1 ~ 3.9) → 논의 → 한계 |
| `.github/workflows/tests.yml` | push 할 때마다 GitHub 가 CPU 로 pytest 실행 |
| `LICENSE` | MIT |

## 할 일 (Codespace)
```bash
cd /workspaces/neural-op-pde
python -m pytest -q                       # 전부 통과 확인
python scripts/make_report_figures.py     # 그림 최신화
git add -A && git commit -m "report, README, CI" && git push
```
push 후 GitHub 저장소의 **Actions** 탭에서 초록 체크가 뜨는지 봐요 (3 ~ 5 분). 빨간 X 면 로그 마지막 줄을 복사해서 알려줘요.

## 1/7 결과가 들어오면 고칠 곳
- `docs/report.md` 3.9 절 표의 "100 / 300" 행 → `results/pino_summary.md` 숫자로.
- `README.md` 핵심 결과 표의 PINO 행 → 결론 한 줄로.
- 보고서 4 절 논의 2 번 → 결과에 맞게 (데이터가 적을 때 도움이 됐다면 그 조건을 적기).

## 재현 확인 (Kaggle, 선택)
새 노트북에서 `kaggle/04_device.ipynb` 를 처음부터 다시 돌려서 `results/device_*` 의 시험 RMS 가 ±0.2 mV 안에 들어오는지 봐요. 데이터는 시드로 똑같이 만들어지고, GPU 연산의 비결정성 때문에 학습 결과만 조금 달라요.

## README 를 읽는 사람 시점에서 점검
1. 첫 화면(스크롤 전)에 "무엇을, 얼마나 잘, 무엇이 새로운가" 가 다 보이나?
2. 숫자마다 출처(그림 번호 또는 results 파일)가 있나?
3. 한계가 결과만큼 잘 보이나?
4. 30 초 안에 "이 사람이 물리를 알고 ML 을 정직하게 한다" 는 인상을 주나?
