# neural-op-pde: 반도체 소자 전위의 신경 연산자 대리 모델과 그 한계

> **English summary.** Fourier Neural Operators (FNO) trained on solver data for 1D Burgers, 2D Darcy flow and the 2D nonlinear Poisson equation of a MOSFET-like cross-section (equilibrium, Boltzmann carriers). The device FNO predicts the potential with 2.2–2.7 mV RMS error (V_T = 25.9 mV) and is 140× faster than the Newton solver on the same CPU (3,800× on GPU). The most useful result is not the FNO alone but **FNO + Newton**: as an initial guess it gives the *exact* solver answer 4.7× faster (also out of distribution), and one Newton step both corrects it to the 1 nm-grid accuracy 8× faster than solving, and estimates its error without ground truth (failure-detection AUROC 0.99 vs 0.92 for a 5-model ensemble). Negative results are reported too: no speed-up over a cheap spectral solver at equal accuracy (Burgers), a physics-informed loss that hurt accuracy, more so the less data there was (2.1× worse with 100 training samples), and ensembles that do not fix systematic extrapolation errors.

**진행:** 2026-12-17 ~ 2026-12-24 · 결과 확정 · 공개 준비

---

## 핵심 결과

| 질문 | 답 | 근거 |
|---|---|---|
| 소자 전위를 얼마나 정확히? | 시험 RMS **2.65 mV** (상대 L2 0.72 %), 앙상블 평균 2.49 mV | 시드 5 개 평균 2.68 ± 0.14 mV |
| 얼마나 빠르게? | 뉴턴 솔버 대비 같은 CPU **140 배**, GPU 배치 **3,800 배** | 그림 4 |
| 언제 이득이 없나? | 1D Burgers: 같은 정확도의 성긴 스펙트럼 솔버와 속도가 같음 | 그림 4 왼쪽 |
| 가장 쓸모 있는 사용법은? | **FNO 를 뉴턴 초기값으로**: 같은 정답을 4.7 배 빠르게 (반복 24 → 5), 분포 밖에서도 정확도 손실 0 | 그림 7 |
| 정답 없이 틀렸는지 알 수 있나? | **뉴턴 한 걸음 보정량**이 오차를 0.96 배로 추정, 실패 감지 AUROC **0.99** (앙상블 0.92) | 그림 6 |
| 분포 밖에서는? | 기판 도핑을 범위 위로 올리면 9.3 배, 축적 영역(V_g 낮음)은 5.9 배 나빠짐. 앙상블은 이 체계적 오차를 못 줄임 | 그림 5 |
| 물리 잔차 손실(PINO)은? | **데이터가 적을수록 더 해로움**: λ = 0.1 에서 1000 개 1.16 배, 300 개 1.43 배, 100 개 2.11 배 나빠짐. 경계 오차만 줄어듦 | 그림 8 |

### 대표 그림
| | |
|---|---|
| ![](results/figures/4_speed_vs_accuracy.png) | ![](results/figures/7_newton_warmstart.png) |
| **그림 4** 속도-정확도. 대리 모델의 가치는 "FNO 가 빠르다" 가 아니라 "솔버가 비싸다" 에서 나온다 | **그림 7** FNO 를 초기값으로 쓰면 같은 정답을 4.7 배 빠르게 |
| ![](results/figures/6_failure_detection.png) | ![](results/figures/5_device_ood.png) |
| **그림 6** 정답 없는 오차 추정: 물리 기반(뉴턴 한 걸음) vs 앙상블 | **그림 5** 분포 밖 입력 (매개변수 하나씩) |

---

## 무엇을 했나

```
1D Burgers  ─┬─ 스펙트럼 솔버 (적분인자 RK4) → Cole-Hopf 정확해로 검증 (~10⁻¹¹)
             ├─ FNO 1D: 해상도 이전, 모드·폭·데이터 양, DeepONet 비교
             └─ ν = 0.1 학습 불안정 발견 → 진단 → 해결
2D Darcy    ─── 유한차분 솔버 (제조된 해로 2 차 정확도 검증) → FNO 2D
2D 소자     ─┬─ 비선형 포아송 + 뉴턴 (공핍 근사, MOS 가우스 법칙으로 검증)
             ├─ FNO 2D (도핑, V_g, 게이트 위치 3 채널)
             └─ 속도 비교, 분포 밖, 물리 잔차 손실, 실패 감지, 앙상블 보정, 뉴턴 초기값
```

### 1. 정답부터 독립적으로 검증
| 솔버 | 검증 | 결과 |
|---|---|---|
| Burgers (스펙트럼, IF-RK4) | Cole-Hopf 정확해 | 차이 ~10⁻¹¹, dt 절반에 오차 16 배 감소 (4 차) |
| Darcy (5 점 유한차분) | 제조된 해 | 격자 2 배에 오차 4.00 배 감소 |
| pn 접합 (1D 뉴턴) | 공핍 근사 | V_bi 정확히 일치, 최대 전기장 0.1 % (−2V_T 보정 포함) |
| 소자 단면 (2D 유한 부피 뉴턴) | MOS 커패시터 가우스 법칙 | 공핍에서 상대 차이 1.3 × 10⁻⁵ (0.5 nm), 2 차 수렴 |

검증 중에 고친 것 두 가지: 도핑 계단을 점에서 읽으면 1 차 정확도로 떨어짐 → 제어 부피 평균으로 2 차, 오차 400 배 감소. 산화막 경계를 노드 기반 조화평균으로 다루면 가우스 법칙이 11 % 틀림 → 칸 기반 유한 부피로 10⁻⁵ 수준.

### 2. Burgers: 기본기
- FNO 0.20 % (열방정식 기준선 105 %, DeepONet 2.71 %).
- **해상도 이전:** 128 점과 512 점 학습이 0.207 vs 0.205 % 로 같음. 32 점으로 솎으면 2.5 배 나빠지지만, 푸리에로 깨끗하게 줄인 입력은 그대로 → 저하의 원인은 FNO 가 아니라 입력 에일리어싱 (그림 1).
- **데이터 vs 모델 크기:** 표본 100 → 1000 에 오차 5.8 배 감소. 모델은 폭 16 이나 모드 4 로 줄여도 0.28 ~ 0.29 %, 모드 32 는 이득 없음 → 데이터가 병목 (그림 2).

### 3. 학습 불안정: 발견, 진단, 해결
ν = 0.1 에서 시드만 바꿔도 시험 오차가 0.16 ~ 0.54 % 로 흩어짐. 최악 표본 분석(출력 크기가 중앙값의 1/22), 끝난 모델의 학습·시험 오차 재측정, 시드 반복으로 원인을 "출력이 거의 0 인 표본이 상대 L2 손실의 기울기를 지배" 로 좁힘. 검증 세트로 가장 좋은 시점 선택 → **0.71 ± 0.22 % → 0.091 ± 0.017 %** (오차 7.8 배, 흩어짐 13 배 감소). 손실 분모 바닥값 단독으로도 3.7 배 개선돼 진단을 뒷받침 (그림 3). 이후 모든 학습의 기본값.

### 4. 소자 단면
- 문제: n+ 소스·드레인, p 기판, SiO₂ 3 nm, n+ 폴리 게이트. 드레인 전압 0 (평형), 볼츠만 캐리어. 0.5 nm 로 풀고 1 nm (52 × 97) 로 솎은 1200 쌍.
- 입력 채널 실험: V_g 를 빼면 24 배, 게이트 위치를 빼면 1.45 배 나빠짐 → 경계조건은 명시적으로 넣는 게 낫다.
- 오차는 게이트 양 끝 모서리(디리클레/노이만 경계가 만나는 특이점)와 n+/p 접합에 몰림. 솔버 자체도 가장 어려운 곳.

### 5. 대리 모델을 안전하게 쓰는 법
| 방법 | 표본당 (CPU 1 코어) | 정답 대비 RMS |
|---|---|---|
| 뉴턴 0.5 nm (정답) | 2256 ms | 0 |
| 뉴턴 0.5 nm, FNO 초기값 | **485 ms** | 정답과 같음 (10⁻¹² mV) |
| FNO 만 (벤치마크, 배치 1) | 16 ms | 2.24 mV |
| FNO + 1 nm 뉴턴 한 걸음 | **44 ms** | **1.32 mV** |
| 뉴턴 1 nm | 353 ms | 1.30 mV |

```
입력 → FNO (1 ms, GPU) → 뉴턴 한 걸음 (17 ms): 보정 + 오차 추정
                            ├─ 추정 작음 → 보정된 답 사용 (1 nm 솔버 정확도)
                            └─ 추정 큼   → FNO 초기값으로 뉴턴 (정답, 여전히 3 배 이상 빠름)
```

---

## 한계 (정직하게)
- **물리 모형:** 평형만 (드레인 전압 0, 전류 없음), 고전 볼츠만 (양자 구속 무시), 기판 접촉이 48 nm 깊이, 계면 전하 없음, 고정된 기하 구조 (단면 크기·산화막 두께 고정).
- **정답 오차 바닥:** 0.5 nm 격자 해 자체가 0.25 nm 대비 RMS 0.4 ~ 1 mV. FNO 오차가 이 근처라 더 줄이려면 정답부터 더 촘촘해야 함.
- **분포 밖:** 학습 범위를 벗어나면 3 ~ 9 배 나빠짐. 감지는 되지만(AUROC 0.99) 고치려면 솔버가 필요.
- **비교의 공정성:** DeepONet 은 하이퍼파라미터를 조정하지 않음. 시드는 대부분 3 개 (앙상블은 5 개).
- **비용:** 데이터 생성과 학습 시간을 포함하면 약 1,500 번 이상 풀어야 이득.
- **물리 잔차 손실:** 정답이 있는 같은 입력에서만 잔차를 재서 새 정보가 없었고, 잔차(1 nm 격자)와 정답(0.5 nm)의 목표가 어긋남. 정답 없는 추가 입력에서 재는 표준 PINO 방식은 시험하지 않음.

---

## 재현

| 단계 | 어디서 | 명령 / 노트북 | 시간 |
|---|---|---|---|
| 테스트 | Codespace (CPU) | `python -m pytest -q` | 약 10 초 |
| 솔버 검증 그림 | Codespace | `scripts/verify_solvers.py`, `verify_pn.py`, `make_darcy.py`, `make_device.py` | 각 수 초 ~ 12 분 |
| Burgers 학습 | Kaggle GPU | `kaggle/01_burgers.ipynb` | 약 30 분 |
| Darcy, DeepONet | Kaggle GPU | `kaggle/02_darcy_deeponet.ipynb` | 약 40 분 |
| 학습 안정화 | Kaggle GPU | `kaggle/03_stability.ipynb` | 약 30 분 |
| 소자 FNO, 속도 | Kaggle GPU | `kaggle/04_device.ipynb` | 약 1 시간 |
| 분포 밖, 감지, 앙상블, 뉴턴 | Kaggle GPU | `kaggle/05_device_reliability.ipynb` | 약 1 시간 20 분 |
| 적은 데이터 PINO | Kaggle GPU | `kaggle/06_lowdata_pino.ipynb` | 약 45 분 |
| 그림 | Codespace | `python scripts/make_report_figures.py` | 수 초 |

데이터는 git 에 없어요. 스크립트와 시드로 같은 데이터가 다시 만들어져요 (`data/README.md`). 모든 학습 설정은 `results/<실험>/config.json` 에 git 커밋과 함께 저장돼요.

## 구조
```
nop/solvers/   spectral1d (Burgers), darcy, poisson (1D pn, 뉴턴), device2d (소자 유한 부피)
nop/data/      grf, grf2d, burgers_data, darcy_data, device_data
nop/models/    fno (FNO1d, FNO2d, 정규화 래퍼), deeponet
nop/physics.py 물리 잔차 (torch), 뉴턴 한 걸음 오차 추정
nop/train.py   학습 루프 (검증 세트, 가장 좋은 시점, 손실 바닥값, 추가 손실 훅)
scripts/       데이터 생성, 학습, 평가, 속도 비교, 그림
kaggle/        GPU 노트북 (scripts/ 만 부름)
tests/         pytest (솔버 정확해 비교, 모델 해상도 불변성, 물리 잔차 일치)
notes/         날짜별 공부 노트와 실험 기록
docs/report.md 기술 보고서
```

## 참고 문헌
- Z. Li et al., *Fourier Neural Operator for Parametric Partial Differential Equations*, ICLR 2021.
- Z. Li et al., *Physics-Informed Neural Operator for Learning Partial Differential Equations*, arXiv:2111.03794.
- L. Lu et al., *Learning nonlinear operators via DeepONet*, Nature Machine Intelligence 3, 218 (2021).
- S. M. Sze, K. K. Ng, *Physics of Semiconductor Devices*, 3rd ed. (pn 접합, MOS).
