"""Fourier Neural Operator (1D).  Li et al., ICLR 2021 의 구조를 그대로 따라요.

텐서 모양 약속
- 모델 입력  a : (B, N) 또는 (B, N, C_in)      B = 배치, N = 격자점 수
- 내부 은닉  v : (B, W, N)                      W = 폭(width, 채널 수)
- 모델 출력  u : (B, N) 또는 (B, N, C_out)

구조
  a(x) ─리프팅 P─▶ v0 ─[푸리에 층 ×L]─▶ vL ─프로젝션 Q─▶ u(x)
  푸리에 층:  v ← σ( K v + W v )
      K v = irfft( R(k) · rfft(v) )   낮은 모드 k < modes 에서만, 모드마다 W×W 복소 행렬 R(k)
      W v = 점별 선형 (1x1 합성곱)    높은 모드·비주기 정보를 넘겨주는 길
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv1d(nn.Module):
    """푸리에 공간의 합성곱 K.  파라미터: (in, out, modes) 복소 텐서 하나."""

    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        self.in_channels, self.out_channels, self.modes = in_channels, out_channels, modes
        scale = 1.0 / (in_channels * out_channels)
        self.weight = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes, dtype=torch.cfloat))

    def forward(self, v):
        B, C, N = v.shape
        v_hat = torch.fft.rfft(v, dim=-1)                     # (B, C, N//2+1), 정규화 없음
        m = min(self.modes, v_hat.shape[-1])                  # 격자가 너무 성기면 있는 모드까지만
        out_hat = torch.zeros(B, self.out_channels, v_hat.shape[-1], dtype=torch.cfloat, device=v.device)
        # 모드 k 마다:  out[b, o, k] = sum_i v_hat[b, i, k] * R[i, o, k]
        out_hat[:, :, :m] = torch.einsum("bik,iok->bok", v_hat[:, :, :m], self.weight[:, :, :m])
        return torch.fft.irfft(out_hat, n=N, dim=-1)          # irfft 가 1/N 을 곱해서 해상도와 무관한 스케일


class FNO1d(nn.Module):
    def __init__(self, modes=16, width=64, n_layers=4, in_channels=1, out_channels=1,
                 use_grid=True, proj_width=128):
        super().__init__()
        self.use_grid = use_grid
        self.lift = nn.Linear(in_channels + (1 if use_grid else 0), width)          # P
        self.spectral = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(n_layers)])
        self.pointwise = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(n_layers)])
        self.proj1 = nn.Linear(width, proj_width)                                   # Q (2층)
        self.proj2 = nn.Linear(proj_width, out_channels)

    @staticmethod
    def grid(n, device):
        """주기 격자 x_j = j/n.  데이터 격자(nop.solvers.spectral1d.grid)와 같은 점이에요."""
        return torch.arange(n, device=device, dtype=torch.float32) / n

    def forward(self, a):
        squeeze = a.dim() == 2
        if squeeze:
            a = a.unsqueeze(-1)                                   # (B, N) → (B, N, 1)
        B, N, _ = a.shape
        if self.use_grid:
            x = self.grid(N, a.device).view(1, N, 1).expand(B, N, 1)
            a = torch.cat([a, x], dim=-1)                         # 좌표도 입력 채널로
        v = self.lift(a).permute(0, 2, 1)                         # (B, W, N)
        for i, (K, Wp) in enumerate(zip(self.spectral, self.pointwise)):
            v = K(v) + Wp(v)
            if i < len(self.spectral) - 1:                        # 마지막 층 뒤에는 활성화 없음 (논문과 같음)
                v = F.gelu(v)
        u = self.proj2(F.gelu(self.proj1(v.permute(0, 2, 1))))   # (B, N, C_out)
        return u.squeeze(-1) if (squeeze or u.shape[-1] == 1) else u   # 출력 채널이 하나면 마지막 축을 없앰


def count_params(model):
    """실수 파라미터 개수. 복소 파라미터는 실수 2개로 셉니다 (torch 의 numel 은 복소수를 1개로 세요)."""
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())


# ---------------------------------------------------------------- 2D (12/26)

class SpectralConv2d(nn.Module):
    """2D 스펙트럼 합성곱. rfft2 는 마지막 축만 절반(0..N/2)이고 첫 축은 양·음 주파수가 다 있어서,
    첫 축의 낮은 모드는 앞쪽 [:m1] (양수)과 뒤쪽 [-m1:] (음수) 두 덩어리예요. 덩어리마다 가중치를 따로 둬요."""

    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.out_channels, self.m1, self.m2 = out_channels, modes1, modes2
        scale = 1.0 / (in_channels * out_channels)
        self.w_pos = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat))
        self.w_neg = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat))

    def forward(self, v):
        B, C, N1, N2 = v.shape
        v_hat = torch.fft.rfft2(v)                                         # (B, C, N1, N2//2+1)
        m1, m2 = min(self.m1, N1 // 2), min(self.m2, v_hat.shape[-1])
        out = torch.zeros(B, self.out_channels, N1, v_hat.shape[-1], dtype=torch.cfloat, device=v.device)
        out[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", v_hat[:, :, :m1, :m2], self.w_pos[:, :, :m1, :m2])
        out[:, :, -m1:, :m2] = torch.einsum("bixy,ioxy->boxy", v_hat[:, :, -m1:, :m2], self.w_neg[:, :, :m1, :m2])
        return torch.fft.irfft2(out, s=(N1, N2))


class FNO2d(nn.Module):
    """입력 (B, N1, N2) 또는 (B, N1, N2, C_in) → 출력 (B, N1, N2).
    padding: 비주기 문제(Darcy: 경계에서 u=0)에서 FFT 의 주기성 가정이 경계를 서로 잇지 않도록
    오른쪽·위쪽에 0 을 덧대고 계산한 뒤 잘라내요."""

    def __init__(self, modes=12, width=32, n_layers=4, in_channels=1, out_channels=1, padding=8, proj_width=128):
        super().__init__()
        self.padding = padding
        self.lift = nn.Linear(in_channels + 2, width)
        self.spectral = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(n_layers)])
        self.pointwise = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(n_layers)])
        self.proj1 = nn.Linear(width, proj_width)
        self.proj2 = nn.Linear(proj_width, out_channels)

    def forward(self, a):
        squeeze = a.dim() == 3
        if squeeze:
            a = a.unsqueeze(-1)
        B, N1, N2, _ = a.shape
        gx = torch.linspace(0, 1, N1, device=a.device).view(1, N1, 1, 1).expand(B, N1, N2, 1)
        gy = torch.linspace(0, 1, N2, device=a.device).view(1, 1, N2, 1).expand(B, N1, N2, 1)
        v = self.lift(torch.cat([a, gx, gy], dim=-1)).permute(0, 3, 1, 2)      # (B, W, N1, N2)
        if self.padding:
            v = F.pad(v, [0, self.padding, 0, self.padding])
        for i, (K, Wp) in enumerate(zip(self.spectral, self.pointwise)):
            v = K(v) + Wp(v)
            if i < len(self.spectral) - 1:
                v = F.gelu(v)
        if self.padding:
            v = v[..., :N1, :N2]
        u = self.proj2(F.gelu(self.proj1(v.permute(0, 2, 3, 1))))
        return u.squeeze(-1) if (squeeze or u.shape[-1] == 1) else u   # 출력 채널이 하나면 마지막 축을 없앰


class Normalized(nn.Module):
    """입력을 (a - x_mean)/x_std 로, 출력을 y_std 배로. 정규화 상수를 버퍼로 저장해서
    model.pt 하나만 불러오면 원래 단위로 예측해요."""

    def __init__(self, model, x_mean, x_std, y_std):
        super().__init__()
        self.model = model
        self.register_buffer("x_mean", torch.tensor(float(x_mean)))
        self.register_buffer("x_std", torch.tensor(float(x_std)))
        self.register_buffer("y_std", torch.tensor(float(y_std)))

    def forward(self, a):
        return self.model((a - self.x_mean) / self.x_std) * self.y_std


class ChannelNormalized(nn.Module):
    """입력 채널마다 (a − 평균)/표준편차, 출력은 (u − 평균)/표준편차 단위로 학습하고 원래 단위로 되돌려요.
    소자 문제처럼 채널마다 크기가 다르고(도핑 로그 ±5, 전압 ±1, 마스크 0/1) 출력 평균이 0 이 아닐 때 써요."""

    def __init__(self, model, x_mean, x_std, y_mean, y_std):
        super().__init__()
        self.model = model
        self.register_buffer("x_mean", torch.as_tensor(x_mean, dtype=torch.float32))
        self.register_buffer("x_std", torch.as_tensor(x_std, dtype=torch.float32))
        self.register_buffer("y_mean", torch.tensor(float(y_mean)))
        self.register_buffer("y_std", torch.tensor(float(y_std)))

    def forward(self, a):
        return self.model((a - self.x_mean) / self.x_std) * self.y_std + self.y_mean
