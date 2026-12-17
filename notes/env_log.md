# 환경 기록

12/28 속도 비교 때 기준값으로 써요. `python scripts/check_env.py` 출력을 그대로 붙이세요.

## Codespaces (CPU)
날짜:26/12/17
```
== 기본 ==
python                 3.14.2
numpy                  2.5.5
scipy                  1.18.1
CPU 논리 코어              2
torch                  2.16.0+cpu
torch 스레드              1
CUDA 사용 가능             False

== FFT 일치 (numpy vs torch) ==
rfft 최대 차이 (cpu)       2.51e-14  (float64, 1e-12 이하면 정상)

== 행렬곱 속도 (float32, 2048x2048) ==
cpu                        90.1 GFLOP/s  (190.7 ms/회)
```

## Kaggle (GPU)
날짜:26/12/17  Accelerator: GPU T4 x2
```
== 기본 ==
python                 3.13.16
numpy                  2.1.3
scipy                  1.16.3
CPU 논리 코어              4
torch                  2.11.0+cu130
torch 스레드              2
CUDA 사용 가능             True
GPU 0                  Tesla T4, 메모리 14.6 GB
GPU 1                  Tesla T4, 메모리 14.6 GB

== FFT 일치 (numpy vs torch) ==
rfft 최대 차이 (cpu)       2.36e-14  (float64, 1e-12 이하면 정상)
rfft 최대 차이 (cuda)      3.28e-14  (float64, 1e-12 이하면 정상)

== 행렬곱 속도 (float32, 2048x2048) ==
cpu                       249.4 GFLOP/s  (68.9 ms/회)
cuda                     2844.1 GFLOP/s  (6.0 ms/회)
```

## 메모
- Kaggle 주간 GPU 할당량: 30시간
- 세션 최대 시간:
