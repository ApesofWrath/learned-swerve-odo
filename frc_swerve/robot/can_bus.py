"""CAN (FD) timing model: what the robot controller and the TalonFXs actually get to see, and when.

Feedback: every device transmits a status frame every 1/update_hz on its own free-running clock
(random phase per device). A frame reaches the reader `latency` later. At read time t, the
newest arrived sample was taken at
    t_sample = t - latency - ((t - latency - phase) mod period)
so its age is between `latency` and `latency + period`. Sensor values are kept in a ring buffer at
the physics rate (1 kHz) and gathered at that age, per env and per device.

Commands: a control frame sent at the end of the robot loop reaches each TalonFX after a
per-device latency; until then the motor keeps executing the previous request.
"""

from __future__ import annotations

import torch


class CanSignal:
    """Ring buffer of one signal (n_envs x n_devices x width) with per-device frame timing."""

    def __init__(self, num_envs: int, n_devices: int, width: int, update_hz: float, latency_ms, dt_ms: float,
                 history_ms: int, device):
        self.n, self.d, self.w = num_envs, n_devices, width
        self.nd = num_envs * n_devices
        self.dt_ms = dt_ms
        self.period = max(1, round(1000.0 / update_hz / dt_ms))          # in physics steps
        self.lat_range = (latency_ms[0] / dt_ms, latency_ms[1] / dt_ms)  # in physics steps
        self.H = int(history_ms / dt_ms) + self.period + int(self.lat_range[1]) + 2
        self.buf = torch.zeros(self.H, num_envs, n_devices, width, device=device)
        self.phase = torch.zeros(num_envs, n_devices, dtype=torch.long, device=device)
        self.latency = torch.zeros(num_envs, n_devices, dtype=torch.long, device=device)
        self._fill = torch.ones(num_envs, dtype=torch.bool, device=device)
        self._fill_pending = True  # python flag: avoids a GPU sync on every push
        self.device = device

    def reset(self, env_ids):
        k = len(env_ids)
        self.phase[env_ids] = torch.randint(0, self.period, (k, self.d), device=self.device)
        lo, hi = self.lat_range
        self.latency[env_ids] = torch.round(lo + (hi - lo) * torch.rand(k, self.d, device=self.device)).long()
        self._fill[env_ids] = True
        self._fill_pending = True

    def backfill(self, env_ids, value: torch.Tensor):
        """Back-fill the entire ring buffer for `env_ids` only, leaving running envs untouched."""
        k = len(env_ids)
        if k == 0:
            return
        v = value.reshape(k, self.d, self.w)
        self.buf[:, env_ids] = v.unsqueeze(0)
        self._fill[env_ids] = False
        if k == self.n:
            self._fill_pending = False

    def push(self, step: int, value: torch.Tensor):
        """Record the true value at physics step `step`. value: [n, d, w] (or [n, d])."""
        value = value.reshape(self.n, self.d, self.w)
        self.buf[step % self.H] = value
        if self._fill_pending:
            if self._fill.any():
                self.buf[:, self._fill] = value[self._fill].unsqueeze(0)
                self._fill[:] = False
            self._fill_pending = False

    def read(self, step: int, latency: torch.Tensor | None = None) -> torch.Tensor:
        """Newest value that has arrived by physics step `step`: [n, d, w].

        Uses a single dim-0 gather on a flattened view (zero per-call index tensor allocations).
        """
        lat = self.latency if latency is None else latency
        age = (lat + torch.remainder(step - lat - self.phase, self.period)).clamp(max=self.H - 1)
        idx = torch.remainder(step - age, self.H).reshape(1, self.nd, 1).expand(1, self.nd, self.w)
        return self.buf.view(self.H, self.nd, self.w).gather(0, idx).view(self.n, self.d, self.w)


class CommandLatency:
    """Per-device arrival delay of control frames (in physics steps since the robot loop sent them)."""

    def __init__(self, num_envs: int, n_devices: int, latency_ms, dt_ms: float, device):
        self.lat_range = (latency_ms[0] / dt_ms, latency_ms[1] / dt_ms)
        self.steps = torch.zeros(num_envs, n_devices, dtype=torch.long, device=device)
        self.device = device

    def reset(self, env_ids):
        lo, hi = self.lat_range
        k, d = len(env_ids), self.steps.shape[1]
        self.steps[env_ids] = torch.round(lo + (hi - lo) * torch.rand(k, d, device=self.device)).long()

    def arrived(self, substep: int) -> torch.Tensor:
        """[n, d] bool: has the newest control frame reached each device by this substep?"""
        return substep >= self.steps
