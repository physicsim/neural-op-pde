# neural-op-pde

신경 연산자(FNO, DeepONet)로 PDE 풀이를 근사하는 대리 모델. 1D Burgers, 2D Darcy 에서 시작해 **반도체 소자의 비선형 포아송 방정식(도핑 → 전위)** 까지 확장해요.

> 진행 중 (2026-12-17 시작, 2027-01-11 공개 예정). 결과는 완성되는 대로 이 위에 채워요.

## 무엇을 보여 주나
1. 수치 솔버 대비 **오차와 속도** (같은 하드웨어, 공정한 측정)
2. **해상도 불변성**: 학습 해상도 밖에서도 맞는지, 어디서 깨지는지
3. **분포 밖 입력**에서의 실패와, 그것을 감지하는 방법 (물리 잔차, 앙상블)
4. **물리 법칙 위반 정도**: 예측 전위를 포아송 방정식에 다시 넣었을 때의 잔차
5. 자기일관 반복(뉴턴법)의 초기값으로 썼을 때의 가속 효과

## 구조
```
nop/            라이브러리 코드
  solvers/      수치 솔버 (스펙트럼 Burgers, 유한차분 Darcy, 비선형 포아송)
  data/         입력 함수 생성 (가우시안 랜덤 필드), 데이터셋 저장·불러오기
  models/       FNO 1D/2D, DeepONet
  train.py      학습 루프 (CPU/GPU 공통)
scripts/        데이터 생성, 학습, 평가를 실행하는 진입점
kaggle/         Kaggle GPU 에서 돌리는 노트북
tests/          pytest (솔버 해석해 비교, 모델 모양·해상도 불변 테스트)
notes/          날짜별 공부 노트와 기록
data/           데이터셋 (git 에 올리지 않음, 스크립트로 재생성)
results/        표와 그림
```

## 실행 환경
- **개발·작은 실험:** GitHub Codespaces (CPU 2코어). 저장소를 열면 `.devcontainer` 가 numpy, scipy, PyTorch(CPU)를 설치해요.
- **학습:** Kaggle 노트북 (GPU). `kaggle/` 의 노트북이 이 저장소를 받아서 실행해요.

```bash
python scripts/check_env.py   # 환경 점검
python -m pytest -q           # 테스트
```

## 참고 문헌
- Z. Li et al., Fourier Neural Operator for Parametric Partial Differential Equations, ICLR 2021. arXiv:2010.08895
- L. Lu et al., Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators, Nature Machine Intelligence 3, 218 (2021)
