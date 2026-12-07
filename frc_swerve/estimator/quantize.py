"""Reduced-precision versions of EstimatorGRU / UniversalEstimatorGRU for SystemCore / Raspberry Pi 5.

Supports:
  * Legacy `EstimatorGRU` (`forward(x, h)`)
  * `BoundUniversalEstimator` (`model.bind(p)` -> `forward(x, h)`, zero-overhead robot-specific deployment)
  * Full 3-input `UniversalEstimatorGRU` (`forward(x, h, p)`)
"""

from __future__ import annotations

import copy

import torch
from torch import nn


def fake_quant_weight(w: torch.Tensor) -> torch.Tensor:
    """Per-output-channel symmetric int8, dequantized."""
    s = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-12)
    return (w / s).round().clamp(-127, 127) * s


def fake_quant_weight_blocks(w: torch.Tensor, block: int = 32) -> torch.Tensor:
    """Symmetric int8 in blocks of `block` inputs per output channel (MatMulNBits layout), dequantized."""
    out_f, in_f = w.shape
    pad = (-in_f) % block
    wp = torch.nn.functional.pad(w, (0, pad)).reshape(out_f, -1, block)
    s = (wp.abs().amax(dim=2, keepdim=True) / 127.0).clamp_min(1e-12)
    return ((wp / s).round().clamp(-128, 127) * s).reshape(out_f, -1)[:, :in_f]


def _qw(w: torch.Tensor, mode: str) -> torch.Tensor:
    return {"fp32": lambda v: v, "int8": fake_quant_weight, "int8w": fake_quant_weight_blocks}[mode](w)


def fake_quant_act(x: torch.Tensor) -> torch.Tensor:
    """Per-row asymmetric uint8 with 0 in range (ONNX DynamicQuantizeLinear), dequantized."""
    rmin = x.amin(dim=-1, keepdim=True).clamp(max=0.0)
    rmax = x.amax(dim=-1, keepdim=True).clamp(min=0.0)
    scale = ((rmax - rmin) / 255.0).clamp_min(1e-12)
    zp = (-rmin / scale).round().clamp(0, 255)
    q = (x / scale).round().add(zp).clamp(0, 255)
    return (q - zp) * scale


class LinearMM(nn.Module):
    def __init__(self, lin: nn.Linear, mode: str):
        super().__init__()
        self.weight = nn.Parameter(_qw(lin.weight.detach().clone(), mode), requires_grad=False)
        self.bias = nn.Parameter(lin.bias.detach().clone(), requires_grad=False)
        self.int8 = mode == "int8"

    def forward(self, x):
        if self.int8:
            x = fake_quant_act(x)
        return torch.matmul(x, self.weight.t()) + self.bias


class GRUCellMM(nn.Module):
    """nn.GRUCell from explicit matmuls (gate order r, z, n as in PyTorch)."""

    def __init__(self, cell: nn.GRUCell, mode: str):
        super().__init__()
        self.weight_ih = nn.Parameter(_qw(cell.weight_ih.detach().clone(), mode), requires_grad=False)
        self.weight_hh = nn.Parameter(_qw(cell.weight_hh.detach().clone(), mode), requires_grad=False)
        self.bias_ih = nn.Parameter(cell.bias_ih.detach().clone(), requires_grad=False)
        self.bias_hh = nn.Parameter(cell.bias_hh.detach().clone(), requires_grad=False)
        self.int8 = mode == "int8"

    def forward(self, x, h):
        if self.int8:
            x, hq = fake_quant_act(x), fake_quant_act(h)
        else:
            hq = h
        gi = torch.matmul(x, self.weight_ih.t()) + self.bias_ih
        gh = torch.matmul(hq, self.weight_hh.t()) + self.bias_hh
        i_r, i_z, i_n = gi.chunk(3, dim=1)
        h_r, h_z, h_n = gh.chunk(3, dim=1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        return (1.0 - z) * n + z * h


def _replace_linear_seq(seq: nn.Sequential, mode: str):
    for i, layer in enumerate(seq):
        if isinstance(layer, nn.Linear):
            seq[i] = LinearMM(layer, mode)


def to_matmul(model: nn.Module, mode: str = "fp32") -> nn.Module:
    """Copy of an EstimatorGRU / BoundUniversalEstimator / UniversalEstimatorGRU with explicit matmuls."""
    m = copy.deepcopy(model).eval()
    m.gru = GRUCellMM(m.gru, mode)
    for i in range(len(m.gru_upper)):
        m.gru_upper[i] = GRUCellMM(m.gru_upper[i], mode)
    _replace_linear_seq(m.head, mode)
    if hasattr(m, "robot_encoder"):
        _replace_linear_seq(m.robot_encoder, mode)
        m.gru_cond_proj = LinearMM(m.gru_cond_proj, mode)
        m.film_proj = LinearMM(m.film_proj, mode)
    return m


class HalfWrapper(nn.Module):
    """fp16 2-input model behind fp32 inputs / outputs (same step(x, h) -> (y, h) interface)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.m = copy.deepcopy(model).eval().half()
        self.gru = self.m.gru
        self.register_buffer("state_dim_t", model.state_dim_t.clone())
        if hasattr(model, "in_dim_t"):
            self.register_buffer("in_dim_t", model.in_dim_t.clone())
        if hasattr(model, "universal_flag"):
            self.register_buffer("universal_flag", model.universal_flag.clone())

    def forward(self, x, h):
        y, h2 = self.m(x.half(), h.half())
        return y.float(), h2.float()


class HalfWrapperUniversal(nn.Module):
    """fp16 3-input UniversalEstimatorGRU behind fp32 inputs / outputs (step(x, h, p) -> (y, h))."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.m = copy.deepcopy(model).eval().half()
        self.gru = self.m.gru
        self.register_buffer("state_dim_t", model.state_dim_t.clone())
        self.register_buffer("param_dim_t", model.param_dim_t.clone())
        self.register_buffer("in_dim_t", model.in_dim_t.clone())
        self.register_buffer("universal_flag", model.universal_flag.clone())

    def forward(self, x, h, p):
        y, h2 = self.m(x.half(), h.half(), p.half())
        return y.float(), h2.float()
