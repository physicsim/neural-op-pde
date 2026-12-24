# 1/11 — 공개, 포트폴리오, P2 회고, P3 준비

## 1. 공개 체크리스트
- [ ] `python -m pytest -q` 통과, GitHub Actions 초록 체크
- [ ] README 의 그림 4 개가 GitHub 에서 보이는가 (경로 `results/figures/...` 가 커밋됐는지)
- [ ] `results/` 에 큰 파일(.npy, .pt) 이 없는가: `git ls-files | xargs du -ch | tail -1` 이 50 MB 이하
- [ ] 1/7 PINO 결과가 보고서 3.9 절에 반영됐는가
- [ ] README 의 "진행" 줄을 "완료 (2026-12-17 ~ 2027-01-11)" 로
- [ ] 저장소 About: 설명 한 줄 + 주제 태그 `neural-operator`, `fno`, `semiconductor`, `tcad`, `pde`, `scientific-machine-learning`
- [ ] 저장소를 Public 으로 (Settings → Danger Zone → Change visibility)
- [ ] 개인 정보 검색: `git log --format='%an %ae' | sort -u` 로 커밋 이메일 확인

## 2. 포트폴리오 카드
**한국어 (3 줄)**
> 반도체 소자 단면의 비선형 포아송 방정식을 푸는 신경 연산자(FNO)를 직접 만든 솔버 데이터로 학습. 전위 오차 2.7 mV, 같은 CPU 에서 140 배 빠름. FNO 를 뉴턴 초기값으로 쓰면 정확한 해를 4.7 배 빠르게 얻고, 뉴턴 한 걸음으로 정답 없이 오차를 추정해 실패를 AUROC 0.99 로 감지 (앙상블 0.92). 물리 손실이 도움이 안 된 경우와 속도 이득이 없는 경우도 함께 보고.

**English (CV bullet)**
> Built solver-verified datasets and Fourier Neural Operator surrogates for the 2D nonlinear Poisson equation of a MOSFET cross-section (2.7 mV error, 140× faster on the same CPU); showed that using the surrogate as a Newton initial guess gives the exact solution 4.7× faster, and that one Newton step detects surrogate failures (AUROC 0.99 vs 0.92 for a deep ensemble).

**면접에서 물으면 (30 초)**
1. 왜 FNO 가 Burgers 에서는 이득이 없었나 → 스펙트럼 솔버가 이미 싸서. 대리 모델의 가치는 솔버 비용에서 나온다.
2. 왜 앙상블이 과신하나 → 구성원이 같은 데이터로 같은 체계적 오차를 배움. 분산은 모델 간 불일치만 재고 공통 편향은 못 잰다.
3. 뉴턴 한 걸음이 왜 오차 추정인가 → F(φ) ≈ J(φ − φ*) 이므로 J⁻¹F 가 1 차 오차. 해 근처에서 2 차 수렴이라 정확.

## 3. P2 회고 (직접 채우기)
| | |
|---|---|
| 가장 잘한 결정 | |
| 시간을 가장 많이 잃은 곳 | |
| 다시 한다면 처음부터 할 것 | (예: 시드 3 개를 기본으로, 솔버 검증을 데이터 생성 전에) |
| 새로 배운 물리 | |
| 새로 배운 ML | |
| P3 에 가져갈 도구 | `nop/solvers/poisson.py` 의 뉴턴, `device2d.py` 의 유한 부피, Kaggle 병렬 실행 |

## 4. P3 준비: NEGF (1/12 시작)
**읽기:** S. Datta, *Quantum Transport: Atom to Transistor* (2005) 1 장. 강의는 nanoHUB 의 Datta "Fundamentals of Nanoelectronics" (무료, 안드로이드에서 시청 가능).

1 장 핵심을 미리 보기:
- **두 접촉 사이의 한 준위 모형.** 준위 ε 하나가 왼쪽(페르미 함수 f₁), 오른쪽(f₂) 접촉과 결합 γ₁, γ₂ 로 연결.
- 전류 I = (q/ℏ) · γ₁γ₂/(γ₁+γ₂) · (f₁ − f₂). 결합이 세지면 전류가 무한히 커질까? → 아니다. 준위가 넓어지기 때문 (폭 γ = γ₁ + γ₂).
- 그 결과 **양자 전도도** G₀ = q²/h ≈ 38.7 μS (스핀 포함 2q²/h, 저항 12.9 kΩ). 채널이 아무리 짧아도 접촉 저항이 남는다.

**1/11 에 풀어볼 것 (종이)**
1. 한 준위 모형에서 f₁ = 1, f₂ = 0 일 때 I 를 γ₁, γ₂ 로 쓰고, γ₁ + γ₂ 를 고정하면 γ₁ = γ₂ 일 때 최대가 되는지 확인.
2. 준위가 로렌츠 분포 D(E) = (γ/2π) / ((E − ε)² + (γ/2)²) 로 넓어질 때 I = (q/h) ∫ T(E)(f₁ − f₂) dE 의 T(E) 를 구하고, T ≤ 1 임을 보이기.
3. 2 의 결과로 V → 0 에서 G = (q²/h) T(E_F) 를 유도.

**P2 → P3 연결:** NEGF 는 포아송 방정식과 자기일관 반복을 해요 (전위 → 그린 함수 → 전하 → 전위). P2 의 결론 "FNO 를 뉴턴 초기값으로" 를 바깥 반복의 초기 전위로 쓰면, 반복 한 번이 비싼 NEGF 에서 더 큰 이득이 날 것으로 예상해요. 이게 P3 후반의 확장 후보예요.
