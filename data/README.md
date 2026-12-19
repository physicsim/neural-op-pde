# data/

데이터셋은 git 에 올리지 않아요. `scripts/` 의 생성 스크립트로 언제든 다시 만들 수 있어요 (같은 시드면 같은 데이터).

| 파일 | 만드는 명령 | 내용 |
|---|---|---|
| burgers_nu0.1.npz | `python scripts/make_burgers.py` | 1D Burgers ν=0.1 (논문 본문 설정): u0 → u(t=1), 학습 1000·시험 200, 해상도 1024 |
| burgers_nu0.01.npz | `python scripts/make_burgers.py --nu 0.01` | 같은 입력 분포, ν=0.01 (비선형이 강함) |
| darcy.npz | `python scripts/make_darcy.py` | 2D Darcy: 계수장 a(x,y) → 해 u(x,y), 학습 1000·시험 200, 161x161 (약 100 MB, 2분) |
| ood_burgers_nu0.01.npz | `scripts/ood_burgers.py` 가 처음 실행 때 자동 생성 | 분포 밖 시험 세트 7 종 × 100 |
| device_*.npz | 12/30 | 2D 소자 단면: 도핑·게이트 전압 → 전위 |

Kaggle 에서는 저장소를 clone 한 뒤 같은 명령으로 만들어요 (각각 CPU 로 2–3분).
