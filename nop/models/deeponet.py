"""DeepONet (Lu et al., Nat. Mach. Intell. 2021).

  G(a)(x) ≈ Σ_k  b_k(a) · t_k(x)  +  b0
  - branch 망: 입력 함수를 고정된 센서 점 m 개에서 잰 값 (a(s_1), ..., a(s_m)) → 계수 b ∈ R^p
  - trunk 망 : 출력 위치 x → 기저 함수 값 t(x) ∈ R^p
보편 근사 정리(Chen & Chen 1995)를 신경망으로 옮긴 구조예요.

FNO 와의 차이
  - 입력 해상도가 센서 수 m 으로 고정 (branch 의 입력 차원). 다른 격자의 입력은 보간해야 해요.
  - 출력은 아무 x 에서나 물어볼 수 있어요 (trunk 가 연속 좌표를 받음).
"""
import math

import torch
import torch.nn as nn


def mlp(sizes, act=nn.GELU):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


class DeepONet1d(nn.Module):
    def __init__(self, n_sensors, p=128, width=256, depth=3, periodic_features=4):
        """periodic_features: trunk 입력을 x 대신 [sin 2πkx, cos 2πkx] (k=1..K) 로 → 출력이 자동으로 주기적.
        0 이면 x 그대로."""
        super().__init__()
        self.n_sensors, self.K = n_sensors, periodic_features
        trunk_in = 2 * periodic_features if periodic_features else 1
        self.branch = mlp([n_sensors] + [width] * depth + [p])
        self.trunk = mlp([trunk_in] + [width] * depth + [p])
        self.b0 = nn.Parameter(torch.zeros(1))

    def features(self, x):
        if not self.K:
            return x[:, None]
        k = torch.arange(1, self.K + 1, device=x.device, dtype=x.dtype)
        ang = 2 * math.pi * x[:, None] * k
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    def forward(self, a, x=None):
        """a: (B, n_sensors), x: (N,) 출력 위치 (없으면 센서와 같은 격자 j/n)."""
        if a.shape[-1] != self.n_sensors:
            raise ValueError(f"DeepONet 은 센서 {self.n_sensors} 개짜리 입력만 받아요 (받은 것: {a.shape[-1]})")
        if x is None:
            x = torch.arange(self.n_sensors, device=a.device, dtype=a.dtype) / self.n_sensors
        b = self.branch(a)                       # (B, p)
        t = self.trunk(self.features(x))         # (N, p)
        return b @ t.T + self.b0                 # (B, N)
