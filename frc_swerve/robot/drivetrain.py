"""Swerve drivetrain model: FRC motors, battery, geartrain and on-motor-controller loops.

Supports both homogeneous single-robot configurations and heterogeneous per-env RobotSpecs
(arbitrary drive/steer ratios, coupling ratios, motors, current limits, and stable mesh parameters
across parallel environments), with 4-quadrant dissipative gear-mesh efficiency and optional
torch.compile fusion of the 1 kHz rotor/mesh integration kernel.
"""

from __future__ import annotations

import copy
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

from .spec import DRIVE_MOTOR_POOL, STEER_MOTOR_POOL, RobotSpec

PKG = Path(__file__).resolve().parents[1]
REPO = PKG.parent
TWO_PI = 2.0 * math.pi


def load_yaml(name: str) -> dict:
    with open(PKG / "config" / name) as f:
        cfg = yaml.safe_load(f)
    if name == "robot.yaml" and os.environ.get("FRC_ROBOT_URDF"):
        cfg["robot"]["urdf"] = os.environ["FRC_ROBOT_URDF"]
    return cfg


def load_robot_meta(robot_cfg: dict) -> dict:
    path = (REPO / robot_cfg["robot"]["urdf"]).parent / "robot_meta.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing. Run scripts/import_onshape.py (or scripts/build_drivetrain.py)."
        )
    with open(path) as f:
        return yaml.safe_load(f)


@dataclass
class MotorSpec:
    stall_torque: float
    stall_current: float
    free_current: float
    free_speed: float  # rpm
    rotor_inertia: float
    nominal_voltage: float = 12.0

    @property
    def resistance(self) -> float:
        return self.nominal_voltage / self.stall_current

    @property
    def kt(self) -> float:
        return self.stall_torque / self.stall_current

    @property
    def kv(self) -> float:
        """[rad/s per V]"""
        return self.free_speed * TWO_PI / 60.0 / (self.nominal_voltage - self.resistance * self.free_current)

    @property
    def free_speed_rad_s(self) -> float:
        return self.free_speed * TWO_PI / 60.0

    @classmethod
    def get(cls, name: str) -> MotorSpec:
        motors = load_yaml("motors.yaml")
        if name not in motors:
            raise KeyError(f"unknown motor '{name}', known: {sorted(motors)}")
        return cls(**motors[name])


def reflected_armature(cfg: dict) -> tuple[float, float]:
    """Joint armature [kg m^2] for (steer, drive) downstream of the gear backlash."""
    return float(cfg["steer"].get("gear_inertia", 0.0)), float(cfg["drive"].get("gear_inertia", 0.0))


def wrap_to_pi(x: torch.Tensor) -> torch.Tensor:
    return torch.remainder(x + math.pi, TWO_PI) - math.pi


def _motor_compute(
    cmd: torch.Tensor,
    motor_vel: torch.Tensor,
    v_bus: torch.Tensor,
    R: torch.Tensor,
    kt: torch.Tensor,
    kv: torch.Tensor,
    i_free: torch.Tensor,
    stator_limit: torch.Tensor,
    supply_limit: torch.Tensor,
    current_mode: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    emf = motor_vel / kv
    if current_mode:
        current = torch.maximum(torch.minimum(cmd, (v_bus - emf) / R), (-v_bus - emf) / R)
    else:
        v = torch.maximum(torch.minimum(cmd, v_bus), -v_bus)
        current = (v - emf) / R
    current = torch.clamp(current, -stator_limit, stator_limit)
    supply = current * (current * R + emf) / v_bus
    over = supply > supply_limit
    s = torch.sign(current)
    i_lim = (-s * emf + torch.sqrt(emf * emf + 4.0 * R * supply_limit * v_bus)) / (2.0 * R)
    current = torch.where(over, s * i_lim, current)
    supply = torch.where(over, supply_limit, supply)
    torque = kt * (current - i_free * torch.tanh(motor_vel / 5.0))
    return torque, current, supply


def dead_zone(x: torch.Tensor, half_gap: torch.Tensor) -> torch.Tensor:
    """Gear-mesh lost motion: zero inside +-half_gap, linear outside."""
    return torch.sign(x) * torch.relu(x.abs() - half_gap)


def _drivetrain_substeps_impl(
    v_drive: torch.Tensor,
    v_steer: torch.Tensor,
    q_s: torch.Tensor,
    qd_s: torch.Tensor,
    q_w: torch.Tensor,
    qd_w: torch.Tensor,
    th_dm: torch.Tensor,
    w_dm: torch.Tensor,
    th_sm: torch.Tensor,
    w_sm: torch.Tensor,
    v_bus: torch.Tensor,
    in_brownout: torch.Tensor,
    Nd: torch.Tensor,
    Ns: torch.Tensor,
    c: torch.Tensor,
    eta_d: torch.Tensor,
    eta_s: torch.Tensor,
    j_dm: torch.Tensor,
    j_sm: torch.Tensor,
    k_d: torch.Tensor,
    c_d: torch.Tensor,
    k_s: torch.Tensor,
    c_s: torch.Tensor,
    lash_d: torch.Tensor,
    lash_s: torch.Tensor,
    d_R: torch.Tensor,
    d_kt: torch.Tensor,
    d_kv: torch.Tensor,
    d_ifree: torch.Tensor,
    d_stator: torch.Tensor,
    d_supply: torch.Tensor,
    s_R: torch.Tensor,
    s_kt: torch.Tensor,
    s_kv: torch.Tensor,
    s_ifree: torch.Tensor,
    s_stator: torch.Tensor,
    s_supply: torch.Tensor,
    dt: float,
    substeps: int,
    current_mode: bool,
):
    v_drive = torch.where(in_brownout, torch.zeros_like(v_drive), v_drive)
    v_steer = torch.where(in_brownout, torch.zeros_like(v_steer), v_steer)
    h = dt / substeps
    T_d_out_sum = torch.zeros_like(q_w)
    T_s_out_sum = torch.zeros_like(q_s)
    T_c_out_sum = torch.zeros_like(q_s)
    i_d_sum = torch.zeros_like(q_w)
    i_s_sum = torch.zeros_like(q_s)
    sup_sum = torch.zeros_like(v_bus)
    half_ld, half_ls = 0.5 * lash_d, 0.5 * lash_s

    for k in range(substeps):
        t = (k + 0.5) * h
        th_s, th_w = q_s + qd_s * t, q_w + qd_w * t
        tau_dm, i_d, s_d = _motor_compute(
            v_drive, w_dm, v_bus, d_R, d_kt, d_kv, d_ifree, d_stator, d_supply, current_mode
        )
        tau_sm, i_s, s_s = _motor_compute(
            v_steer, w_sm, v_bus, s_R, s_kt, s_kv, s_ifree, s_stator, s_supply, current_mode
        )
        dl_d = (th_dm - c * th_s) / Nd - th_w
        dld_d = (w_dm - c * qd_s) / Nd - qd_w
        T_d = k_d * dead_zone(dl_d, half_ld) + c_d * dld_d * (dl_d.abs() > half_ld)

        dl_s = th_sm / Ns - th_s
        dld_s = w_sm / Ns - qd_s
        T_s = k_s * dead_zone(dl_s, half_ls) + c_s * dld_s * (dl_s.abs() > half_ls)

        # 4-quadrant dissipative efficiency: smooth power-flow sign s_fwd in [0, 1].
        # Motoring (T * qd > 0): output gets eta * T, rotor reaction gets -T / N.
        # Backdriving / braking (T * qd < 0): output feels full T, rotor gets -eta * T / N.
        w_out_eff = qd_w + (c / Nd) * qd_s
        s_fwd_d = 0.5 * (1.0 + torch.tanh((T_d * w_out_eff) * 2.0))
        eta_d_out = 1.0 - (1.0 - eta_d) * s_fwd_d
        eta_d_rot = 1.0 - (1.0 - eta_d) * (1.0 - s_fwd_d)

        s_fwd_s = 0.5 * (1.0 + torch.tanh((T_s * qd_s) * 2.0))
        eta_s_out = 1.0 - (1.0 - eta_s) * s_fwd_s
        eta_s_rot = 1.0 - (1.0 - eta_s) * (1.0 - s_fwd_s)

        w_dm = w_dm + h * (tau_dm - eta_d_rot * T_d / Nd) / j_dm
        w_sm = w_sm + h * (tau_sm - eta_s_rot * T_s / Ns) / j_sm
        th_dm = th_dm + h * w_dm
        th_sm = th_sm + h * w_sm

        T_d_out_sum = T_d_out_sum + eta_d_out * T_d
        T_s_out_sum = T_s_out_sum + eta_s_out * T_s
        T_c_out_sum = T_c_out_sum + eta_d_out * c * T_d / Nd
        i_d_sum = i_d_sum + i_d
        i_s_sum = i_s_sum + i_s
        sup_sum = sup_sum + s_d.sum(1, keepdim=True) + s_s.sum(1, keepdim=True)

    inv = 1.0 / substeps
    tau_wheel = T_d_out_sum * inv
    tau_steer = (T_s_out_sum + T_c_out_sum) * inv
    return tau_steer, tau_wheel, th_dm, w_dm, th_sm, w_sm, i_d_sum * inv, i_s_sum * inv, sup_sum * inv


_COMPILED_SUBSTEPS = None


def _get_substeps_fn(use_compile: bool):
    global _COMPILED_SUBSTEPS
    if not use_compile:
        return _drivetrain_substeps_impl
    if _COMPILED_SUBSTEPS is None:
        try:
            _COMPILED_SUBSTEPS = torch.jit.script(_drivetrain_substeps_impl)
        except Exception:
            _COMPILED_SUBSTEPS = _drivetrain_substeps_impl
    return _COMPILED_SUBSTEPS


class MotorBank:
    """N motors per env with per-env nominal models + per-motor randomized constants."""

    def __init__(self, spec: MotorSpec, num_envs: int, n: int, stator_limit: float, supply_limit: float, device):
        shape = (num_envs, n)
        self.spec = spec
        self.device = device
        self.R_nom = torch.full(shape, spec.resistance, device=device)
        self.kt_nom = torch.full(shape, spec.kt, device=device)
        self.kv_nom = torch.full(shape, spec.kv, device=device)
        self.i_free = torch.full(shape, spec.free_current, device=device)
        self.free_speed = torch.full((num_envs, 1), spec.free_speed_rad_s, device=device)
        self.rotor_inertia = torch.full((num_envs, 1), spec.rotor_inertia, device=device)
        self.R = self.R_nom.clone()
        self.kt = self.kt_nom.clone()
        self.kv = self.kv_nom.clone()
        self.stator_limit = torch.full(shape, float(stator_limit), device=device)
        self.supply_limit = torch.full(shape, float(supply_limit), device=device)

    def set_specs(self, env_ids: torch.Tensor, specs: list[MotorSpec], stator_limits: torch.Tensor, supply_limits: torch.Tensor):
        dev = self.device
        r = torch.tensor([s.resistance for s in specs], device=dev, dtype=torch.float32)[:, None]
        kt = torch.tensor([s.kt for s in specs], device=dev, dtype=torch.float32)[:, None]
        kv = torch.tensor([s.kv for s in specs], device=dev, dtype=torch.float32)[:, None]
        ifr = torch.tensor([s.free_current for s in specs], device=dev, dtype=torch.float32)[:, None]
        fs = torch.tensor([s.free_speed_rad_s for s in specs], device=dev, dtype=torch.float32)[:, None]
        ji = torch.tensor([s.rotor_inertia for s in specs], device=dev, dtype=torch.float32)[:, None]
        self.R_nom[env_ids] = r
        self.kt_nom[env_ids] = kt
        self.kv_nom[env_ids] = kv
        self.i_free[env_ids] = ifr
        self.free_speed[env_ids] = fs
        self.rotor_inertia[env_ids] = ji
        self.R[env_ids] = r
        self.kt[env_ids] = kt
        self.kv[env_ids] = kv
        self.stator_limit[env_ids] = stator_limits
        self.supply_limit[env_ids] = supply_limits

    def randomize(self, env_ids, scale: float):
        """Scale R, Kt, Kv per motor around each env's nominal motor model by U(1 - scale, 1 + scale)."""
        for t, nom in ((self.R, self.R_nom), (self.kt, self.kt_nom), (self.kv, self.kv_nom)):
            t[env_ids] = nom[env_ids] * (1.0 + scale * (2.0 * torch.rand_like(t[env_ids]) - 1.0))

    def compute(self, cmd: torch.Tensor, motor_vel: torch.Tensor, v_bus: torch.Tensor, current_mode: bool = False):
        return _motor_compute(
            cmd, motor_vel, v_bus, self.R, self.kt, self.kv, self.i_free,
            self.stator_limit, self.supply_limit, current_mode
        )


class SwerveDrivetrain:
    """Batched swerve module hardware model (4 modules) with explicit rotors, backlash, and per-env specs."""

    def __init__(self, cfg: dict, num_envs: int, device, env_specs: list[RobotSpec] | None = None,
                 compile_step: bool | None = None):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = device
        self._motors_db = load_yaml("motors.yaml")
        self._motor_cache = {k: MotorSpec(**v) for k, v in self._motors_db.items()}
        if compile_step is None:
            compile_step = torch.device(device).type == "cuda" and os.environ.get("FRC_COMPILE_DRIVETRAIN", "1") == "1"
        self._substeps_fn = _get_substeps_fn(compile_step)

        d, s, g = cfg["drive"], cfg["steer"], cfg["geartrain"]
        self.substeps = int(g.get("substeps", 2))
        self.physics_dt = float(cfg["control"]["physics_dt"])

        # Per-env drivetrain parameter tensors [num_envs, 1]
        self.drive_ratio_t = torch.full((num_envs, 1), float(d["ratio"]), device=device)
        self.steer_ratio_t = torch.full((num_envs, 1), float(s["ratio"]), device=device)
        self.couple_t = torch.full((num_envs, 1), float(d.get("couple_ratio", 0.0)), device=device)
        self.eta_d_nom = torch.full((num_envs, 1), float(d["efficiency"]), device=device)
        self.eta_s_nom = torch.full((num_envs, 1), float(s["efficiency"]), device=device)
        self.eta_d = self.eta_d_nom.clone()
        self.eta_s = self.eta_s_nom.clone()

        self.drive_motors = MotorBank(
            self._motor_cache[d["motor"]], num_envs, 4, d["stator_current_limit"], d["supply_current_limit"], device
        )
        self.steer_motors = MotorBank(
            self._motor_cache[s["motor"]], num_envs, 4, s["stator_current_limit"], s["supply_current_limit"], device
        )
        self.j_dm = self.drive_motors.rotor_inertia
        self.j_sm = self.steer_motors.rotor_inertia
        self.k_d = torch.full((num_envs, 1), float(g["drive"]["mesh_stiffness"]), device=device)
        self.c_d = torch.full((num_envs, 1), float(g["drive"]["mesh_damping"]), device=device)
        self.k_s = torch.full((num_envs, 1), float(g["steer"]["mesh_stiffness"]), device=device)
        self.c_s = torch.full((num_envs, 1), float(g["steer"]["mesh_damping"]), device=device)
        self.lash_d = torch.full((num_envs, 4), sum(g["drive"]["backlash"]) / 2, device=device)
        self.lash_s = torch.full((num_envs, 4), sum(g["steer"]["backlash"]) / 2, device=device)

        # Controller gains as [num_envs, 1] tensors (read from cfg if scalar-homogeneous, or per-env from RobotSpec)
        dc_tc, dc_v = d["controller"]["torque_current"], d["controller"]["voltage"]
        sc_tc, sc_v = s["controller"]["torque_current"], s["controller"]["voltage"]
        f1 = lambda val: torch.full((num_envs, 1), float(val), device=device)  # noqa: E731
        self.gains = {
            "drive_kp_tc": f1(dc_tc["kp"]), "drive_ks_tc": f1(dc_tc["ks"]), "drive_ki_tc": f1(dc_tc.get("ki", 0.0)),
            "drive_kp_v": f1(dc_v["kp"]), "drive_ks_v": f1(dc_v["ks"]), "drive_kv_v": f1(dc_v.get("kv", 0.12)),
            "drive_ki_v": f1(dc_v.get("ki", 0.0)),
            "steer_kp_tc": f1(sc_tc["kp"]), "steer_kd_tc": f1(sc_tc["kd"]), "steer_ks_tc": f1(sc_tc["ks"]),
            "steer_kp_v": f1(sc_v["kp"]), "steer_kd_v": f1(sc_v["kd"]), "steer_ks_v": f1(sc_v["ks"]),
        }
        self._homogeneous_cfg_gains = env_specs is None

        z = lambda: torch.zeros(num_envs, 4, device=device)  # noqa: E731
        self.th_dm, self.w_dm, self.th_sm, self.w_sm = z(), z(), z(), z()
        b = cfg["battery"]
        self.v_oc = torch.full((num_envs, 1), sum(b["open_circuit_voltage"]) / 2, device=device)
        self.r_batt = torch.full((num_envs, 1), sum(b["internal_resistance"]) / 2, device=device)
        self.base_load = float(b["base_load"])
        self.brownout_v = float(b["brownout_voltage"])
        self.v_bus = self.v_oc.clone()
        self.total_supply = torch.zeros(num_envs, 1, device=device)
        self.drive_current, self.steer_current = z(), z()
        self.browned_out = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.in_brownout = torch.zeros(num_envs, 1, dtype=torch.bool, device=device)
        self.brownout_recover_v = float(b.get("brownout_recover_voltage", 6.5))
        self.sag_threshold = float(b.get("sag_threshold", 6.0))
        self.sag_accum = torch.zeros(num_envs, device=device)
        self.brownout_events = torch.zeros(num_envs, device=device)
        self._drive_int = z()
        self.gain_scale = {k: torch.ones(num_envs, 1, device=device) for k in ("drive_kp", "steer_kp", "steer_kd")}
        self.max_wheel_speed_t = self.drive_motors.free_speed / self.drive_ratio_t  # [num_envs, 1]

        if env_specs is not None:
            self.apply_robot_specs(torch.arange(num_envs, device=device), env_specs)

    # Scalar properties preserved for single-robot legacy callers
    @property
    def drive_ratio(self) -> float:
        return float(self.drive_ratio_t[0, 0])

    @property
    def steer_ratio(self) -> float:
        return float(self.steer_ratio_t[0, 0])

    @property
    def couple(self) -> float:
        return float(self.couple_t[0, 0])

    @property
    def max_wheel_speed(self) -> float:
        return float(self.max_wheel_speed_t[0, 0])

    def apply_robot_specs(self, env_ids: torch.Tensor, specs: list[RobotSpec]):
        """Configure per-env gearing, motors, current limits, mesh stability, and loop gains from RobotSpecs."""
        if len(env_ids) == 0:
            return
        self._homogeneous_cfg_gains = False
        dev = self.device
        t1 = lambda vals: torch.tensor(vals, device=dev, dtype=torch.float32)[:, None]  # noqa: E731
        self.drive_ratio_t[env_ids] = t1([s.drive_ratio for s in specs])
        self.steer_ratio_t[env_ids] = t1([s.steer_ratio for s in specs])
        self.couple_t[env_ids] = t1([s.couple_ratio for s in specs])
        self.eta_d_nom[env_ids] = t1([s.drive_efficiency for s in specs])
        self.eta_s_nom[env_ids] = t1([s.steer_efficiency for s in specs])
        self.eta_d[env_ids] = self.eta_d_nom[env_ids]
        self.eta_s[env_ids] = self.eta_s_nom[env_ids]

        d_specs = [self._motor_cache[s.drive_motor] for s in specs]
        s_specs = [self._motor_cache[s.steer_motor] for s in specs]
        d_stator = t1([s.drive_stator_limit for s in specs]).expand(-1, 4)
        d_supply = t1([s.drive_supply_limit for s in specs]).expand(-1, 4)
        s_stator = t1([s.steer_stator_limit for s in specs]).expand(-1, 4)
        s_supply = t1([s.steer_supply_limit for s in specs]).expand(-1, 4)
        self.drive_motors.set_specs(env_ids, d_specs, d_stator, d_supply)
        self.steer_motors.set_specs(env_ids, s_specs, s_stator, s_supply)

        meshes = [s.stable_mesh_params(self.physics_dt, self.substeps, self._motors_db) for s in specs]
        self.k_d[env_ids] = t1([m["k_d"] for m in meshes])
        self.c_d[env_ids] = t1([m["c_d"] for m in meshes])
        self.k_s[env_ids] = t1([m["k_s"] for m in meshes])
        self.c_s[env_ids] = t1([m["c_s"] for m in meshes])

        gs = [s.controller_gains(self._motors_db) for s in specs]
        for k in ("drive_kp_tc", "drive_ks_tc", "steer_kp_tc", "steer_kd_tc", "steer_ks_tc",
                  "drive_kp_v", "drive_ks_v", "drive_kv_v", "steer_kp_v", "steer_kd_v", "steer_ks_v"):
            self.gains[k][env_ids] = t1([g[k] for g in gs])
        self.max_wheel_speed_t[env_ids] = self.drive_motors.free_speed[env_ids] / self.drive_ratio_t[env_ids]

    def randomize_drivetrain_specs(self, env_ids: torch.Tensor, base_specs: list[RobotSpec]):
        """Resample gearing, coupling, motors, and current limits per env around each env's base RobotSpec."""
        n = len(env_ids)
        if n == 0:
            return
        mutated: list[RobotSpec] = []
        for s in base_specs:
            m = copy.copy(s)
            m.drive_motor = random.choice(DRIVE_MOTOR_POOL)
            m.steer_motor = random.choice(STEER_MOTOR_POOL)
            m.drive_ratio = random.uniform(3.7, 8.3)
            if random.random() < 0.20:
                m.couple_ratio = 0.0
            else:
                m.couple_ratio = random.uniform(0.8, 3.8) * (1.0 if random.random() < 0.85 else -1.0)
            m.steer_ratio = random.uniform(30.0, 48.0) if m.steer_motor == "neo550" else random.uniform(12.5, 28.0)
            m.drive_stator_limit = random.uniform(55.0, 95.0) if ("kraken" in m.drive_motor or "falcon" in m.drive_motor) else random.uniform(45.0, 70.0)
            m.drive_supply_limit = random.uniform(35.0, 50.0)
            m.steer_stator_limit = random.uniform(22.0, 32.0) if m.steer_motor == "neo550" else random.uniform(30.0, 50.0)
            m.steer_supply_limit = random.uniform(20.0, 35.0)
            m.drive_kp, m.steer_kp, m.steer_kd = None, None, None  # recompute physics-scaled gains
            mutated.append(m)
        self.apply_robot_specs(env_ids, mutated)
        return mutated

    def reset(self, env_ids, q_s, qd_s, q_w, qd_w, randomize: bool = True):
        """Re-seed battery/params and put the rotors at a random spot inside the lash."""
        b, g = self.cfg["battery"], self.cfg["geartrain"]
        n = len(env_ids)
        rand = lambda *shape: torch.rand(*shape, device=self.device)  # noqa: E731
        if randomize:
            lo, hi = b["open_circuit_voltage"]
            self.v_oc[env_ids] = lo + (hi - lo) * rand(n, 1)
            lo, hi = b["internal_resistance"]
            self.r_batt[env_ids] = lo + (hi - lo) * rand(n, 1)
            self.eta_d[env_ids] = (self.eta_d_nom[env_ids] * (0.95 + 0.08 * rand(n, 1))).clamp(max=0.99)
            self.eta_s[env_ids] = (self.eta_s_nom[env_ids] * (0.95 + 0.08 * rand(n, 1))).clamp(max=0.99)
            self.drive_motors.randomize(env_ids, 0.05)
            self.steer_motors.randomize(env_ids, 0.05)
            lo, hi = g["drive"]["backlash"]
            self.lash_d[env_ids] = lo + (hi - lo) * rand(n, 4)
            lo, hi = g["steer"]["backlash"]
            self.lash_s[env_ids] = lo + (hi - lo) * rand(n, 4)
        gap_d = (rand(n, 4) - 0.5) * self.lash_d[env_ids]
        gap_s = (rand(n, 4) - 0.5) * self.lash_s[env_ids]
        Nd, Ns, c = self.drive_ratio_t[env_ids], self.steer_ratio_t[env_ids], self.couple_t[env_ids]
        self.th_dm[env_ids] = Nd * (q_w + gap_d) + c * q_s
        self.w_dm[env_ids] = Nd * qd_w + c * qd_s
        self.th_sm[env_ids] = Ns * (q_s + gap_s)
        self.w_sm[env_ids] = Ns * qd_s
        self.v_bus[env_ids] = self.v_oc[env_ids]
        self.total_supply[env_ids] = 0.0
        self._drive_int[env_ids] = 0.0
        self.browned_out[env_ids] = False
        self.in_brownout[env_ids] = False
        self.sag_accum[env_ids] = 0.0
        self.brownout_events[env_ids] = 0.0

    # -- what the motor encoders measure (upstream of the backlash) ------------------------
    def drive_encoder_wheel_vel(self) -> torch.Tensor:
        return self.w_dm / self.drive_ratio_t

    def steer_encoder_vel(self) -> torch.Tensor:
        return self.w_sm / self.steer_ratio_t

    # -- on-motor-controller loops (Phoenix-style, 1 kHz on the TalonFX) --------------------
    @property
    def current_mode(self) -> bool:
        return self.cfg.get("control_output", "voltage") == "torque_current_foc"

    def drive_velocity_loop(self, rotor_vel_target: torch.Tensor, dt: float) -> torch.Tensor:
        target_rps = rotor_vel_target / TWO_PI
        err = target_rps - self.w_dm / TWO_PI
        self._drive_int = (self._drive_int + err * dt).clamp(-1.0, 1.0)
        if self._homogeneous_cfg_gains:
            dc = self.cfg["drive"]["controller"]["torque_current" if self.current_mode else "voltage"]
            return (dc["ks"] * torch.sign(target_rps) * (target_rps.abs() > 0.05) + dc.get("kv", 0.0) * target_rps
                    + dc["kp"] * self.gain_scale["drive_kp"] * err + dc.get("ki", 0.0) * self._drive_int)
        if self.current_mode:
            kp, ks, kv, ki = self.gains["drive_kp_tc"], self.gains["drive_ks_tc"], 0.0, self.gains["drive_ki_tc"]
        else:
            kp, ks, kv, ki = self.gains["drive_kp_v"], self.gains["drive_ks_v"], self.gains["drive_kv_v"], self.gains["drive_ki_v"]
        return (ks * torch.sign(target_rps) * (target_rps.abs() > 0.05) + kv * target_rps
                + kp * self.gain_scale["drive_kp"] * err + ki * self._drive_int)

    def steer_position_loop(self, azimuth_cmd, azimuth_fb, azimuth_vel_fb) -> torch.Tensor:
        err_rot = wrap_to_pi(azimuth_cmd - azimuth_fb) / TWO_PI
        if self._homogeneous_cfg_gains:
            sc = self.cfg["steer"]["controller"]["torque_current" if self.current_mode else "voltage"]
            return (sc["kp"] * self.gain_scale["steer_kp"] * err_rot
                    - sc["kd"] * self.gain_scale["steer_kd"] * azimuth_vel_fb / TWO_PI
                    + sc["ks"] * torch.sign(err_rot) * (err_rot.abs() > 0.002))
        if self.current_mode:
            kp, kd, ks = self.gains["steer_kp_tc"], self.gains["steer_kd_tc"], self.gains["steer_ks_tc"]
        else:
            kp, kd, ks = self.gains["steer_kp_v"], self.gains["steer_kd_v"], self.gains["steer_ks_v"]
        return (kp * self.gain_scale["steer_kp"] * err_rot
                - kd * self.gain_scale["steer_kd"] * azimuth_vel_fb / TWO_PI
                + ks * torch.sign(err_rot) * (err_rot.abs() > 0.002))

    # -- plant -----------------------------------------------------------------------------
    def step(self, v_drive, v_steer, q_s, qd_s, q_w, qd_w, dt: float, current_mode: bool = False):
        tau_steer, tau_wheel, self.th_dm, self.w_dm, self.th_sm, self.w_sm, i_d, i_s, sup = self._substeps_fn(
            v_drive, v_steer, q_s, qd_s, q_w, qd_w,
            self.th_dm, self.w_dm, self.th_sm, self.w_sm,
            self.v_bus, self.in_brownout,
            self.drive_ratio_t, self.steer_ratio_t, self.couple_t,
            self.eta_d, self.eta_s, self.j_dm, self.j_sm,
            self.k_d, self.c_d, self.k_s, self.c_s, self.lash_d, self.lash_s,
            self.drive_motors.R, self.drive_motors.kt, self.drive_motors.kv, self.drive_motors.i_free,
            self.drive_motors.stator_limit, self.drive_motors.supply_limit,
            self.steer_motors.R, self.steer_motors.kt, self.steer_motors.kv, self.steer_motors.i_free,
            self.steer_motors.stator_limit, self.steer_motors.supply_limit,
            dt, self.substeps, current_mode,
        )
        self.drive_current, self.steer_current = i_d, i_s
        self.total_supply = sup + self.base_load
        self.v_bus = (self.v_oc - self.r_batt * self.total_supply).clamp_min(4.0)
        was_out = self.in_brownout
        self.in_brownout = (self.v_bus < self.brownout_v) | (self.in_brownout & (self.v_bus < self.brownout_recover_v))
        self.browned_out |= self.in_brownout.squeeze(1)
        self.brownout_events += (self.in_brownout & ~was_out).squeeze(1).float()
        self.sag_accum += torch.relu(self.sag_threshold - self.v_bus).squeeze(1) * dt
        return tau_steer, tau_wheel


def optimize_module_state(speed, angle, current_angle):
    """WPILib SwerveModuleState.optimize + cosine compensation."""
    delta = wrap_to_pi(angle - current_angle)
    flip = delta.abs() > math.pi / 2
    angle = torch.where(flip, wrap_to_pi(angle + math.pi), angle)
    speed = torch.where(flip, -speed, speed)
    speed = speed * torch.cos(wrap_to_pi(angle - current_angle)).clamp_min(0.0)
    return speed, angle
