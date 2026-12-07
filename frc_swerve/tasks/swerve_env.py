"""Swerve chassis-velocity tracking and state estimation on FRC carpet.

Supports:
  * Single-robot simulation (imported URDF, `robot.yaml`, or named preset via `cfg.robot_spec`)
  * Heterogeneous multi-robot simulation (`cfg.robot_bank`) across parallel environments using
    Isaac Lab's `ClonePlan` + `MultiAssetSpawnerCfg`, with per-env vectorized wheel sizes,
    wheelbases, drive/steer ratios, coupling factors, motor types, masses, CGs, IMU offsets,
    and bumper clearances.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab import cloner
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from ..estimator.model import (
    ACTION_DIM,
    BASE_SENSOR_DIM,
    UNIV_VEL_SCALE,
    canonicalize_sensors,
    estimator_state_dim,
    policy_features,
    step_estimator,
)
from ..robot.articulation import make_multi_swerve_cfg, make_swerve_cfg
from ..robot.builder import ensure_spec_asset
from ..robot.can_bus import CanSignal, CommandLatency
from ..robot.drivetrain import TWO_PI, SwerveDrivetrain, load_robot_meta, load_yaml, optimize_module_state, wrap_to_pi
from ..robot.spec import ROBOT_PARAM_DIM, RobotSpec
from .swerve_env_cfg import CARPET, WHEEL_CONTACT_CFGS, SwerveEnvCfg, field_terrain_importer

GRAVITY = 9.81


class SwerveEnv(DirectRLEnv):
    cfg: SwerveEnvCfg

    def __init__(self, cfg: SwerveEnvCfg, render_mode: str | None = None, **kwargs):
        self._robot_cfg = load_yaml("robot.yaml")
        self._setpoint_mode = cfg.action_mode in ("module", "chassis")
        self._use_ff = self._setpoint_mode and cfg.drive_feedforward
        cfg.action_space = {"module": 8, "chassis": 3, "voltage": 8}[cfg.action_mode] + (4 if self._use_ff else 0)
        self._policy_sensor_dim = BASE_SENSOR_DIM if cfg.policy_imu_features else BASE_SENSOR_DIM - 3

        if cfg.command_mode == "dynamic":
            cfg.command_mode = "lines"
            cfg.lines_speed, cfg.lines_duration_s = (1.5, 3.5), (1.0, 2.5)
            cfg.lines_stop_prob, cfg.lines_reverse_prob = 0.05, 0.3
            cfg.lines_turn_prob, cfg.lines_omega = 0.85, (1.5, 4.0)
            cfg.defender_mode_probs = cfg.dynamic_defender_probs
        if cfg.command_mode == "wall_drill":
            cfg.command_mode = "lines"
            cfg.lines_speed, cfg.lines_duration_s = (1.0, 3.0), (3.0, 6.0)
            cfg.lines_stop_prob, cfg.lines_reverse_prob = 0.1, 0.2
            cfg.lines_turn_prob, cfg.lines_omega = 0.3, (0.0, 1.5)
            cfg.spawn_offset = 3.0
            cfg.lines_wall_angle = (15.0, 80.0)
        if cfg.field_course and cfg.terrain.terrain_type != "generator":
            cfg.terrain = field_terrain_importer(cfg.field_tiles)

        # Resolve robot configuration(s) BEFORE super().__init__ spawns the scene
        self._bank_templates: list[RobotSpec] | None = None
        if cfg.robot_bank:
            k_max = max(1, cfg.scene.num_envs)
            cfg.robot, self._bank_templates = make_multi_swerve_cfg(cfg.robot_bank, max_variants=k_max)
            # Widen friction and mass randomization across all FRC treads/builds
            cfg.events.tread_friction.params["static_friction_range"] = (0.85, 1.55)
            cfg.events.tread_friction.params["dynamic_friction_range"] = (0.75, 1.35)
            cfg.events.chassis_mass.params["mass_distribution_params"] = (0.88, 1.12)
            if cfg.randomize_drivetrain is None:
                cfg.randomize_drivetrain = True
            self._single_spec = self._bank_templates[0]
        elif cfg.robot_spec:
            sp = ensure_spec_asset(RobotSpec.from_preset(cfg.robot_spec))
            cfg.robot = make_swerve_cfg(spec=sp)
            tread = CARPET["treads"].get(sp.tread, CARPET["treads"]["wcp_molded_high_grip"])
            cfg.events.tread_friction.params["static_friction_range"] = tuple(tread["static"])
            cfg.events.tread_friction.params["dynamic_friction_range"] = tuple(tread["dynamic"])
            if cfg.randomize_drivetrain is None:
                cfg.randomize_drivetrain = False
            self._single_spec = sp
        else:
            meta = load_robot_meta(self._robot_cfg)
            cfg.robot = make_swerve_cfg()
            tread = CARPET["treads"][self._robot_cfg["wheel"]["tread"]]
            cfg.events.tread_friction.params["static_friction_range"] = tuple(tread["static"])
            cfg.events.tread_friction.params["dynamic_friction_range"] = tuple(tread["dynamic"])
            if cfg.randomize_drivetrain is None:
                cfg.randomize_drivetrain = False
            self._single_spec = RobotSpec.from_legacy_cfg(self._robot_cfg, meta)

        self._rand_dt = bool(cfg.randomize_drivetrain)
        cfg.observation_space = 3 + self._policy_sensor_dim + cfg.action_space + (10 if cfg.estimator_path else 0)
        super().__init__(cfg, render_mode, **kwargs)

        n, dev = self.num_envs, self.device
        joint_keys = ("fl", "fr", "bl", "br")
        self._steer_ids, _ = self.robot.find_joints([f"steer_{k}" for k in joint_keys], preserve_order=True)
        self._drive_ids, _ = self.robot.find_joints([f"drive_{k}" for k in joint_keys], preserve_order=True)
        self._base_id = self.robot.find_bodies(self._single_spec.base_link)[0][0]
        self._base_ids_t = torch.tensor([self._base_id], device=dev)

        # Per-env base RobotSpecs (sequential round-robin across bank variants, or single spec)
        if self._bank_templates is not None:
            K = len(self._bank_templates)
            self._base_specs = [self._bank_templates[i % K] for i in range(n)]
            env_specs_arg = self._base_specs
        else:
            self._base_specs = [self._single_spec for _ in range(n)]
            # Keep exact legacy cfg path when default robot.yaml is used without preset/randomization
            env_specs_arg = self._base_specs if (cfg.robot_spec or self._rand_dt) else None
        self._active_specs = [copy.copy(s) for s in self._base_specs]

        # Per-env geometric & inertial tensors (true vs nominal controller-known)
        self.module_pos_b = torch.tensor([s.module_pos for s in self._base_specs], device=dev, dtype=torch.float32)  # [n, 4, 2]
        self.steer_offset = torch.tensor([s.steer_zero_offset for s in self._base_specs], device=dev, dtype=torch.float32)  # [n, 4]
        self.wheel_r_nom = torch.tensor([[s.wheel_radius] for s in self._base_specs], device=dev, dtype=torch.float32)  # [n, 1]
        self.wheel_r_true = self.wheel_r_nom.clone()
        self.wheel_r_est = self.wheel_r_nom.clone()
        self.spawn_heights = torch.tensor([s.spawn_height for s in self._base_specs], device=dev, dtype=torch.float32)  # [n]
        self.mass_nom = torch.tensor([[s.mass] for s in self._base_specs], device=dev, dtype=torch.float32)  # [n, 1]
        self.mass_est = self.mass_nom.clone()
        self.imu_pos_true = torch.tensor([s.imu_xyz for s in self._base_specs], device=dev, dtype=torch.float32)  # [n, 3]
        self.imu_pos_est = self.imu_pos_true.clone()
        self.robot_params = torch.stack([s.to_param_tensor(device=dev) for s in self._base_specs], dim=0)  # [n, 16]

        self.dt_model = SwerveDrivetrain(self._robot_cfg, n, dev, env_specs=env_specs_arg)
        self.max_wheel_vel_b = self.dt_model.max_wheel_speed_t.clone()  # [n, 1]
        self.max_speed_b = self.cfg.max_speed_frac * self.max_wheel_vel_b * self.wheel_r_nom  # [n, 1]
        mod_rad = torch.linalg.norm(self.module_pos_b, dim=-1).amax(dim=1, keepdim=True).clamp_min(0.1)
        self._auto_max_omega = self.cfg.max_omega is None
        if self._auto_max_omega:
            self.max_omega_b = self.max_speed_b / mod_rad
        else:
            self.max_omega_b = torch.full((n, 1), float(self.cfg.max_omega), device=dev)

        # Scalar attributes of env 0 preserved for legacy single-robot scripts
        self.module_pos = self.module_pos_b[0]
        self.wheel_r = float(self.wheel_r_nom[0, 0])
        self.max_wheel_vel = float(self.max_wheel_vel_b[0, 0])
        self.max_speed = float(self.max_speed_b[0, 0])
        if self._auto_max_omega:
            self.cfg.max_omega = float(self.max_omega_b[0, 0])

        self.normal_force_static = self.mass_nom * GRAVITY / 4.0  # [n, 1]
        self.normal_force = float(self.normal_force_static[0, 0])
        self.losses = self._robot_cfg["losses"]
        self.sensors = self._robot_cfg["sensors"]

        # commands
        self.cmd = torch.zeros(n, 3, device=dev)
        self.cmd_src = torch.zeros(n, 3, device=dev)
        self.cmd_target = torch.zeros(n, 3, device=dev)
        self.cmd_field_rel = torch.ones(n, dtype=torch.bool, device=dev)
        self.cmd_timer = torch.zeros(n, device=dev)
        self.cmd_ramped = torch.zeros(n, dtype=torch.bool, device=dev)
        self.cmd_accel = torch.ones(n, device=dev)

        # actions & module commands
        self.actions = torch.zeros(n, cfg.action_space, device=dev)
        self.prev_actions = torch.zeros(n, cfg.action_space, device=dev)
        self._ff_new, self._ff_old = torch.zeros(n, 4, device=dev), torch.zeros(n, 4, device=dev)
        self._est_actions = torch.zeros(n, ACTION_DIM, device=dev)
        self._univ_actions = torch.zeros(n, ACTION_DIM, device=dev)
        self._prev_drive_pos = torch.zeros(n, 4, device=dev)
        self._prev_steer_pos = torch.zeros(n, 4, device=dev)
        self._prev_az = torch.zeros(n, 4, device=dev)
        self._dpos_valid = torch.zeros(n, 1, dtype=torch.bool, device=dev)

        self.estimator = None
        if cfg.estimator_path:
            self.estimator = torch.jit.load(cfg.estimator_path, map_location=dev).eval()
            self._est_h = torch.zeros(n, estimator_state_dim(self.estimator), device=dev)
            self.est_y = torch.zeros(n, 10, device=dev)

        self._substep = 0
        z4 = lambda: torch.zeros(n, 4, device=dev)  # noqa: E731
        self.wheel_cmd, self.azimuth_cmd = z4(), z4()
        self._drive_tgt_new, self._drive_tgt_old = z4(), z4()
        self._az_new, self._az_old = z4(), z4()
        self._v_new, self._v_old = torch.zeros(n, 8, device=dev), torch.zeros(n, 8, device=dev)

        # CAN FD timing
        can = self._robot_cfg["can"]
        sig = can["signals"]
        dt_ms = self.physics_dt * 1000.0
        mk = lambda name, d, w: CanSignal(n, d, w, sig[name]["hz"], sig[name]["latency_ms"], dt_ms, 60, dev)  # noqa: E731
        self.sig_drive = mk("drive_talon", 4, 2)
        self.sig_steer = mk("steer_talon", 4, 2)
        self.sig_cancoder = mk("cancoder", 4, 3)
        self.sig_gyro = mk("pigeon_gyro", 1, 3)
        self.sig_accel = mk("pigeon_accel", 1, 6)
        self.sig_imu = mk("pigeon_imu_hr", 1, 3)
        self.sig_drive_cur = mk("drive_talon", 4, 1)
        self.sig_steer_cur = mk("steer_talon", 4, 1)
        self._signals = (
            self.sig_drive, self.sig_steer, self.sig_cancoder, self.sig_gyro,
            self.sig_accel, self.sig_imu, self.sig_drive_cur, self.sig_steer_cur,
        )

        self._imu_dv = torch.zeros(n, 2, device=dev)
        self._imu_peak = torch.zeros(n, 1, device=dev)
        self.accel_bias = torch.zeros(n, 3, device=dev)
        self._bump_timer = torch.zeros(n, device=dev)
        self._bump_left = torch.zeros(n, dtype=torch.long, device=dev)
        self._bump_force = torch.zeros(n, 3, device=dev)
        self._bump_torque = torch.zeros(n, 3, device=dev)
        self.cmd_latency = CommandLatency(n, 8, can["command_latency_ms"], dt_ms, dev)
        self._cc_talon_lat = torch.zeros(n, 4, dtype=torch.long, device=dev)
        self._rotor_az_offset = z4()
        self._q_raw_prev = torch.zeros(n, 8, device=dev)
        self._q_unwrapped = torch.zeros(n, 8, device=dev)
        self._t = 0
        self._q_az = TWO_PI / can["cancoder_cpr"]
        self.fb: dict[str, torch.Tensor] = {}

        self.gyro_bias = torch.zeros(n, 3, device=dev)
        self._prev_v_w = torch.zeros(n, 3, device=dev)
        self._acc_lp_w = torch.zeros(n, 3, device=dev)
        self._prev_w_b = torch.zeros(n, 3, device=dev)
        self._alpha_lp_b = torch.zeros(n, 3, device=dev)
        self._prev_w_lat = torch.zeros(n, 3, device=dev)
        self._alpha_lat_b = torch.zeros(n, 3, device=dev)
        self.pile_dir = torch.zeros(n, 3, device=dev)
        self.pile_eps = torch.zeros(n, 1, device=dev)
        self.slip = torch.zeros(n, 4, device=dev)

        self._def_mode = torch.zeros(n, dtype=torch.long, device=dev)
        self._def_timer = torch.zeros(n, device=dev)
        self._def_speed = torch.ones(n, device=dev)
        self.events = {
            "contact": torch.zeros(n, dtype=torch.bool, device=dev),
            "uneven": torch.zeros(n, dtype=torch.bool, device=dev),
        }
        self._episode_sums = {
            k: torch.zeros(n, device=dev)
            for k in (
                "track_lin", "track_ang", "track_abs", "slip", "current", "brownout_sag",
                "brownout_event", "action_rate", "residual", "tipped",
            )
        }

    # ------------------------------------------------------------------ scene
    def _setup_scene(self):
        n_envs = self.scene.cfg.num_envs
        if self._bank_templates is not None:
            K = len(self._bank_templates)
            robot_sources = [f"/World/envs/env_{i}/Robot" for i in range(K)]
            self.cfg.robot.spawn.spawn_paths = robot_sources
            src_groups = [robot_sources]
            dst_groups = ["/World/envs/env_{}/Robot"]
            if self.cfg.field_course and self.cfg.defender:
                self.cfg.defender_cfg.spawn.spawn_path = "/World/envs/env_0/Defender"
                src_groups.append(["/World/envs/env_0/Defender"])
                dst_groups.append("/World/envs/env_{}/Defender")
            sources, destinations, clone_mask = cloner.make_clone_plan(
                sources=src_groups,
                destinations=dst_groups,
                num_clones=n_envs,
                clone_strategy=cloner.sequential,
                device=self.device,
            )
            plan = cloner.ClonePlan(sources=tuple(sources), destinations=tuple(destinations), clone_mask=clone_mask)
            self.scene._clone_plan = plan
            self.sim.set_clone_plan(plan)

        self.robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self.robot
        self.defender = None
        self.contact = None
        self.wheel_contacts: list[ContactSensor] | None = None
        if self.cfg.dynamic_wheel_loads:
            # URDF importer v0.1.3 nests azimuth/wheel prims under `chassis` (which has RigidBodyAPI),
            # so Isaac Lab's top-down `activate_contact_sensors` stops at `chassis`; activate wheels explicitly:
            n_src = len(self._bank_templates) if self._bank_templates is not None else 1
            for i in range(n_src):
                for k in ("fl", "fr", "bl", "br"):
                    sim_utils.activate_contact_sensors(f"/World/envs/env_{i}/Robot/Geometry/chassis/azimuth_{k}/wheel_{k}")
            self.wheel_contacts = []
            for k in ("fl", "fr", "bl", "br"):
                cs = ContactSensor(WHEEL_CONTACT_CFGS[k])
                self.scene.sensors[f"wheel_contact_{k}"] = cs
                self.wheel_contacts.append(cs)
        if self.cfg.field_course:
            if self.cfg.defender:
                self.defender = RigidObject(self.cfg.defender_cfg)
                self.scene.rigid_objects["defender"] = self.defender
            self.contact = ContactSensor(self.cfg.chassis_contact_cfg)
            self.scene.sensors["chassis_contact"] = self.contact

        self.cfg.terrain.num_envs = n_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.9, 0.9, 0.9))
        light_cfg.func("/World/Light", light_cfg)

    @property
    def spawn_origins(self) -> torch.Tensor:
        return self._terrain.env_origins if self.cfg.field_course else self.scene.env_origins

    # ------------------------------------------------------------------ state helpers
    def _joint_state(self):
        q = self.robot.data.joint_pos.torch
        qd = self.robot.data.joint_vel.torch
        azimuth = wrap_to_pi(q[:, self._steer_ids] + self.steer_offset)
        return azimuth, qd[:, self._steer_ids], qd[:, self._drive_ids]

    def _module_ground_vel(self) -> torch.Tensor:
        v = self.robot.data.root_link_lin_vel_b.torch[:, None, :2]
        w = self.robot.data.root_link_ang_vel_b.torch[:, 2:3, None]  # [n, 1, 1]
        r = self.module_pos_b  # [n, 4, 2]
        return v + torch.stack((-w.squeeze(-1) * r[..., 1], w.squeeze(-1) * r[..., 0]), dim=-1)

    def baseline_module_vectors(self, cmd: torch.Tensor) -> torch.Tensor:
        if self.cfg.baseline_discretize:
            cmd = discretize_chassis_speeds(cmd, self.step_dt)
        vx, vy, w = cmd[:, 0:1], cmd[:, 1:2], cmd[:, 2:3]
        mvx = vx - w * self.module_pos_b[:, :, 1]
        mvy = vy + w * self.module_pos_b[:, :, 0]
        speed = torch.sqrt(mvx**2 + mvy**2)
        vmax = self.max_wheel_vel_b * self.wheel_r_est
        scale = torch.clamp(speed.amax(1, keepdim=True) / vmax, min=1.0)
        return torch.cat((mvx, mvy), dim=1) / (scale * vmax)

    @staticmethod
    def _lever_arm_accel(w: torch.Tensor, alpha: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """alpha x r + w x (w x r) in body frame, [n, 3]."""
        return torch.linalg.cross(alpha, r) + torch.linalg.cross(w, torch.linalg.cross(w, r))

    # ------------------------------------------------------------------ actions
    def _pre_physics_step(self, actions: torch.Tensor):
        self.prev_actions = self.actions.clone()
        self.actions = actions.clone().clamp(-1.0, 1.0) if self.cfg.action_mode == "voltage" else actions.clone()
        self._substep = 0
        self._update_commands()
        self._schedule_bumps()
        if self.defender is not None:
            self._def_timer -= self.step_dt
            ids = (self._def_timer <= 0).nonzero(as_tuple=False).squeeze(-1)
            if len(ids):
                k = len(ids)
                lo, hi = self.cfg.defender_mode_s
                self._def_timer[ids] = lo + (hi - lo) * torch.rand(k, device=self.device)
                probs = torch.tensor(self.cfg.defender_mode_probs, device=self.device)
                self._def_mode[ids] = torch.multinomial(probs, k, replacement=True)
                lo, hi = self.cfg.defender_speed
                self._def_speed[ids] = lo + (hi - lo) * torch.rand(k, device=self.device)

        self._drive_tgt_old, self._az_old, self._v_old = self._drive_tgt_new, self._az_new, self._v_new
        self._ff_old = self._ff_new
        if self._setpoint_mode:
            base = self.baseline_module_vectors(self.cmd) if self.cfg.residual else torch.zeros_like(self.actions[:, :8])
            if self.cfg.action_mode == "chassis":
                n_res = 3
                scale = torch.cat((self.max_speed_b, self.max_speed_b, self.max_omega_b), dim=1)
                vec = self.baseline_module_vectors(self.cmd + self.cfg.chassis_residual_scale * self.actions[:, :3] * scale)
            else:
                n_res = 8
                vec = base + self.cfg.residual_scale * self.actions[:, :8]
            self.wheel_cmd, self.azimuth_cmd = self._module_setpoints(vec)
            self._est_actions[:, :8] = (vec - base) / self.cfg.residual_scale
            vmax = self.max_wheel_vel_b * self.wheel_r_est
            self._univ_actions[:, :8] = (vec * vmax) / UNIV_VEL_SCALE
            if self._use_ff:
                ff_scale = self.cfg.ff_current_scale if self.dt_model.current_mode else self.cfg.ff_voltage_scale
                ff = self.actions[:, n_res:n_res + 4].clamp(-1.0, 1.0)
                self._ff_new = ff * ff_scale
                self._est_actions[:, 8:12] = ff
                self._univ_actions[:, 8:12] = ff
            else:
                self._univ_actions[:, 8:12] = 0.0
            self._drive_tgt_new = self.dt_model.drive_ratio_t * self.wheel_cmd + self.dt_model.couple_t * self.fb["steer_vel"]
            self._az_new = self.azimuth_cmd
        else:
            self._v_new = self.actions[:, :8] * 12.0
            self._est_actions[:, :8] = self.actions[:, :8]
            self._univ_actions[:, :8] = self.actions[:, :8]
            self._univ_actions[:, 8:12] = 0.0

    def _module_setpoints(self, vec):
        vmax = self.max_wheel_vel_b * self.wheel_r_est
        mvx, mvy = vec[:, :4] * vmax, vec[:, 4:] * vmax
        speed = torch.sqrt(mvx**2 + mvy**2)
        angle = torch.atan2(mvy, mvx)
        azimuth = self.fb["azimuth"]
        angle = torch.where(speed < 0.02, azimuth, angle)
        speed, angle = optimize_module_state(speed, angle, azimuth)
        return speed / self.wheel_r_est, angle

    def _push_sensors(self, step: int):
        """Record true state + sensor noise (incl. off-center IMU lever-arm kinematics) into CAN history."""
        dm = self.dt_model
        q = self.robot.data.joint_pos.torch
        qd = self.robot.data.joint_vel.torch
        az = wrap_to_pi(q[:, self._steer_ids] + self.steer_offset)
        az_vel = qd[:, self._steer_ids]

        v_w = self.robot.data.root_link_lin_vel_w.torch
        self._acc_lp_w += 0.2 * ((v_w - self._prev_v_w) / self.physics_dt - self._acc_lp_w)
        self._prev_v_w = v_w.clone()

        w_b = self.robot.data.root_link_ang_vel_b.torch
        self._alpha_lp_b += 0.2 * ((w_b - self._prev_w_b) / self.physics_dt - self._alpha_lp_b)
        self._prev_w_b = w_b.clone()
        a_lever_b = self._lever_arm_accel(w_b, self._alpha_lp_b, self.imu_pos_true)

        a_w = self._acc_lp_w.clone()
        a_w[:, 2] += GRAVITY
        accel_b = quat_apply_inverse(self.robot.data.root_quat_w.torch, a_w) + a_lever_b
        gyro = w_b.clone()
        if self.cfg.obs_noise:
            s = self.sensors
            az = torch.round(az / self._q_az) * self._q_az + s["azimuth_noise_std"] * torch.randn_like(az)
            gyro = gyro + self.gyro_bias + s["gyro_noise_std"] * torch.randn_like(gyro)
            accel_b = accel_b + s["accel_noise_std"] * torch.randn_like(accel_b)

        nd3 = dm.drive_ratio_t[..., None]
        ns = dm.steer_ratio_t
        self.sig_drive.push(step, torch.stack((dm.th_dm, dm.w_dm), -1) / nd3)
        self.sig_drive_cur.push(step, dm.drive_current[..., None])
        self.sig_steer_cur.push(step, dm.steer_current[..., None])
        self.sig_steer.push(step, torch.stack((dm.steer_encoder_vel(), dm.th_sm / ns), -1))
        self.sig_cancoder.push(step, torch.stack((az, az_vel, dm.th_sm / ns), -1))
        self.sig_gyro.push(step, gyro[:, None])
        self.sig_accel.push(step, torch.cat((self.robot.data.projected_gravity_b.torch, accel_b), -1)[:, None])

        lin_b = quat_apply_inverse(self.robot.data.root_quat_w.torch, self._acc_lp_w) + a_lever_b
        if self.cfg.obs_noise:
            lin_b = lin_b + self.accel_bias + self.sensors["accel_noise_std"] * torch.randn_like(lin_b)
        self.sig_imu.push(step, lin_b[:, None])

    def _backfill_sensors(self, env_ids: torch.Tensor):
        """Back-fill CAN history ONLY for `env_ids` at reset without disturbing running environments."""
        k = len(env_ids)
        if k == 0:
            return
        dm = self.dt_model
        q = self.robot.data.joint_pos.torch[env_ids]
        qd = self.robot.data.joint_vel.torch[env_ids]
        az = wrap_to_pi(q[:, self._steer_ids] + self.steer_offset[env_ids])
        az_vel = qd[:, self._steer_ids]

        quat = self.robot.data.root_quat_w.torch[env_ids]
        g_w = torch.zeros(k, 3, device=self.device)
        g_w[:, 2] = GRAVITY
        accel_b = quat_apply_inverse(quat, g_w)
        grav_b = self.robot.data.projected_gravity_b.torch[env_ids]
        gyro = torch.zeros(k, 3, device=self.device)
        lin_b = torch.zeros(k, 3, device=self.device)
        if self.cfg.obs_noise:
            s = self.sensors
            az = torch.round(az / self._q_az) * self._q_az + s["azimuth_noise_std"] * torch.randn_like(az)
            gyro = gyro + self.gyro_bias[env_ids] + s["gyro_noise_std"] * torch.randn_like(gyro)
            accel_b = accel_b + s["accel_noise_std"] * torch.randn_like(accel_b)
            lin_b = lin_b + self.accel_bias[env_ids] + s["accel_noise_std"] * torch.randn_like(lin_b)

        nd3 = dm.drive_ratio_t[env_ids, None]
        ns = dm.steer_ratio_t[env_ids]
        self.sig_drive.backfill(env_ids, torch.stack((dm.th_dm[env_ids], dm.w_dm[env_ids]), -1) / nd3)
        self.sig_drive_cur.backfill(env_ids, dm.drive_current[env_ids, ..., None])
        self.sig_steer_cur.backfill(env_ids, dm.steer_current[env_ids, ..., None])
        self.sig_steer.backfill(
            env_ids, torch.stack((dm.w_sm[env_ids] / ns, dm.th_sm[env_ids] / ns), -1)
        )
        self.sig_cancoder.backfill(env_ids, torch.stack((az, az_vel, dm.th_sm[env_ids] / ns), -1))
        self.sig_gyro.backfill(env_ids, gyro[:, None])
        self.sig_accel.backfill(env_ids, torch.cat((grav_b, accel_b), -1)[:, None])
        self.sig_imu.backfill(env_ids, lin_b[:, None])

    def _steer_feedback(self, step: int):
        dm = self.dt_model
        mode = self.cfg.steer_feedback or self._robot_cfg["can"]["steer_feedback"]
        if mode == "sync_cancoder":
            return wrap_to_pi(dm.th_sm / dm.steer_ratio_t - self._rotor_az_offset), dm.steer_encoder_vel()
        cc = self.sig_cancoder.read(step, self._cc_talon_lat)
        if mode == "remote_cancoder":
            return cc[..., 0], cc[..., 1]
        if mode == "fused_cancoder":
            return wrap_to_pi(cc[..., 0] + dm.th_sm / dm.steer_ratio_t - cc[..., 2]), dm.steer_encoder_vel()
        raise ValueError(f"unknown steer_feedback '{mode}'")

    def _apply_action(self):
        t = self._t
        self._push_sensors(t)
        arrived = self.cmd_latency.arrived(self._substep)
        self._substep += 1
        qd = self.robot.data.joint_vel.torch
        q_raw = self.robot.data.joint_pos.torch[:, self._steer_ids + self._drive_ids]
        self._q_unwrapped += wrap_to_pi(q_raw - self._q_raw_prev)
        self._q_raw_prev = q_raw.clone()
        q_s, q_w = self._q_unwrapped[:, :4], self._q_unwrapped[:, 4:]
        qd_s, qd_w = qd[:, self._steer_ids], qd[:, self._drive_ids]

        if self._setpoint_mode:
            drive_tgt = torch.where(arrived[:, :4], self._drive_tgt_new, self._drive_tgt_old)
            az_tgt = torch.where(arrived[:, 4:], self._az_new, self._az_old)
            v_drive = self.dt_model.drive_velocity_loop(drive_tgt, self.physics_dt) \
                + torch.where(arrived[:, :4], self._ff_new, self._ff_old)
            az_fb, az_vel_fb = self._steer_feedback(t)
            v_steer = self.dt_model.steer_position_loop(az_tgt, az_fb, az_vel_fb)
        else:
            v = torch.where(arrived, self._v_new, self._v_old)
            v_drive, v_steer = v[:, :4], v[:, 4:]

        cur = self._setpoint_mode and self.dt_model.current_mode
        tau_steer, tau_wheel = self.dt_model.step(v_drive, v_steer, q_s, qd_s, q_w, qd_w, self.physics_dt, cur)

        # Losses proportional to actual per-wheel vertical contact force (zero when airborne!)
        if self.wheel_contacts is not None:
            n_f = torch.stack([cs.data.net_forces_w.torch[:, 0, 2].clamp_min(0.0) for cs in self.wheel_contacts], dim=1)
            total_nf = n_f.sum(dim=1, keepdim=True)
        else:
            n_f = self.normal_force_static.expand(-1, 4)
            total_nf = self.mass_nom * GRAVITY
        tau_wheel = tau_wheel - self.losses["rolling_resistance"] * n_f * self.wheel_r_true * torch.tanh(qd_w / 1.0)
        tau_steer = tau_steer - self.losses["scrub_coeff"] * n_f * torch.tanh(qd_s / 0.2)
        efforts = torch.cat((tau_steer, tau_wheel), dim=1)
        self.robot.set_joint_effort_target_index(target=efforts, joint_ids=self._steer_ids + self._drive_ids)

        # Controller odometry thread: compensate IMU lever arm using latent gyro, then integrate at 1 kHz
        a_raw = self.sig_imu.read(t)[:, 0]
        w_lat = self.sig_gyro.read(t)[:, 0]
        self._alpha_lat_b += 0.2 * ((w_lat - self._prev_w_lat) / self.physics_dt - self._alpha_lat_b)
        self._prev_w_lat = w_lat.clone()
        a_center = a_raw - self._lever_arm_accel(w_lat, self._alpha_lat_b, self.imu_pos_est)
        self._imu_dv += a_center[:, :2] * self.physics_dt
        self._imu_peak = torch.maximum(self._imu_peak, torch.linalg.norm(a_center[:, :2], dim=1, keepdim=True))

        force = torch.zeros(self.num_envs, 3, device=self.device)
        if self.cfg.pile_anisotropy:
            v_w = self.robot.data.root_link_lin_vel_w.torch
            along = (v_w * self.pile_dir).sum(-1, keepdim=True)
            force = force - self.pile_eps * total_nf * torch.tanh(along / 0.05) * self.pile_dir
        active = (self._bump_left > 0).float()[:, None]
        force = force + active * self._bump_force
        self._bump_left = (self._bump_left - 1).clamp_min(0)
        self.robot.instantaneous_wrench_composer.add_forces_and_torques_index(
            forces=force[:, None, :], torques=(active * self._bump_torque)[:, None, :],
            body_ids=self._base_ids_t, is_global=True,
        )
        if self.defender is not None:
            self._drive_defender()
        self._t += 1

    def _drive_defender(self):
        d = self.defender.data
        p_def = d.root_link_pos_w.torch[:, :2]
        v_def = d.root_link_lin_vel_w.torch[:, :2]
        to_us = self.robot.data.root_link_pos_w.torch[:, :2] - p_def
        dist = torch.linalg.norm(to_us, dim=1, keepdim=True).clamp_min(1e-3)
        speed = torch.where(self._def_mode == 0, torch.zeros_like(self._def_speed), self._def_speed)[:, None]
        v_des = to_us / dist * speed
        f = 64.0 * 8.0 * (v_des - v_def)
        push = (self._def_mode == 2)[:, None] & (dist < 1.0)
        f = torch.where(push, to_us / dist * self.cfg.defender_max_force, f)
        mag = torch.linalg.norm(f, dim=1, keepdim=True)
        f = f * (self.cfg.defender_max_force / mag.clamp_min(1e-6)).clamp(max=1.0)
        force = torch.cat((f, torch.zeros_like(f[:, :1])), dim=1)[:, None, :]
        self.defender.instantaneous_wrench_composer.add_forces_and_torques_index(forces=force, is_global=True)

    def _schedule_bumps(self):
        self._bump_timer -= self.step_dt
        start = (self._bump_timer <= 0).nonzero(as_tuple=False).squeeze(-1)
        if len(start) == 0:
            return
        k, dev, c = len(start), self.device, self.cfg
        lo, hi = c.bump_interval_s
        self._bump_timer[start] = lo + (hi - lo) * torch.rand(k, device=dev)
        lo, hi = c.bump_force_n
        mag = lo + (hi - lo) * torch.rand(k, device=dev)
        phi = 2 * math.pi * torch.rand(k, device=dev)
        d = torch.stack((torch.cos(phi), torch.sin(phi), torch.zeros_like(phi)), dim=1)
        self._bump_force[start] = mag[:, None] * d
        lever = (2 * torch.rand(k, device=dev) - 1) * c.bump_lever_m
        self._bump_torque[start] = torch.stack((torch.zeros_like(mag), torch.zeros_like(mag), -lever * mag), dim=1)
        lo, hi = c.bump_duration_s
        self._bump_left[start] = torch.round((lo + (hi - lo) * torch.rand(k, device=dev)) / self.physics_dt).long()

    # ------------------------------------------------------------------ commands
    def _update_commands(self):
        dt = self.step_dt
        self.cmd_timer -= dt
        resample = (self.cmd_timer <= 0).nonzero(as_tuple=False).squeeze(-1)
        if len(resample):
            self._sample_commands(resample)
        step = self.cmd_accel[:, None] * dt * torch.tensor([1.0, 1.0, 1.0 / 0.4], device=self.device)
        ramped = self.cmd_src + torch.clamp(self.cmd_target - self.cmd_src, -step, step)
        self.cmd_src = torch.where(self.cmd_ramped[:, None], ramped, self.cmd_target)
        q = self.robot.data.root_quat_w.torch
        yaw = torch.atan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))
        c, s_ = torch.cos(yaw), torch.sin(yaw)
        vx, vy, w = self.cmd_src.unbind(1)
        body = torch.stack((c * vx + s_ * vy, -s_ * vx + c * vy, w), dim=1)
        speed = torch.linalg.norm(self.cmd_src[:, :2], dim=1).clamp_min(1e-3)
        w_cap = self.cfg.robot_relative_max_lat_accel / speed
        robot = torch.stack((vx, vy, w.clamp(-w_cap, w_cap)), dim=1)
        self.cmd = torch.where(self.cmd_field_rel[:, None], body, robot)

    def _sample_commands(self, ids):
        if self.cfg.command_mode == "lines":
            return self._sample_line_commands(ids)
        n = len(ids)
        lo, hi = self.cfg.command_resample_s
        self.cmd_timer[ids] = lo + (hi - lo) * torch.rand(n, device=self.device)
        u = torch.rand(n, device=self.device)
        lin_frac = torch.rand(n, device=self.device) * (1 - u * 0.5)
        heading = torch.rand(n, device=self.device) * 2 * math.pi
        speed = lin_frac * self.max_speed_b[ids, 0]
        omega = (1 - lin_frac) * self.max_omega_b[ids, 0] * (2 * torch.rand(n, device=self.device) - 1)
        cmd = torch.stack((speed * torch.cos(heading), speed * torch.sin(heading), omega), dim=1)
        zero = torch.rand(n, device=self.device) < self.cfg.zero_command_prob
        cmd[zero] = 0.0
        self.cmd_target[ids] = cmd

    def _sample_line_commands(self, ids):
        c, n, dev = self.cfg, len(ids), self.device
        if not hasattr(self, "_line_heading"):
            self._line_heading = torch.rand(self.num_envs, device=dev) * 2 * math.pi
        r = torch.rand(n, device=dev)
        was_stopped = torch.linalg.norm(self.cmd_target[ids, :2], dim=1) < 1e-3
        stop = (r < c.lines_stop_prob) & ~was_stopped
        reverse = (r >= c.lines_stop_prob) & (r < c.lines_stop_prob + c.lines_reverse_prob)
        fresh = torch.rand(n, device=dev) * 2 * math.pi
        if c.lines_wall_angle is not None:
            a_lo, a_hi = (math.radians(v) for v in c.lines_wall_angle)
            axis = torch.randint(0, 4, (n,), device=dev).float() * (math.pi / 2)
            off = (a_lo + (a_hi - a_lo) * torch.rand(n, device=dev)) * torch.sign(torch.rand(n, device=dev) - 0.5)
            fresh = axis + off
        heading = torch.where(reverse, self._line_heading[ids] + math.pi, fresh)
        lo, hi = c.lines_speed
        speed = lo + (hi - lo) * torch.rand(n, device=dev)
        w_lo, w_hi = c.lines_omega
        w_mag = (w_lo + (w_hi - w_lo) * torch.rand(n, device=dev)) * torch.sign(torch.rand(n, device=dev) - 0.5)
        omega = torch.where(torch.rand(n, device=dev) < c.lines_turn_prob, w_mag, torch.zeros(n, device=dev))
        cmd = torch.stack((speed * torch.cos(heading), speed * torch.sin(heading), omega), 1)
        cmd[stop] = 0.0
        self._line_heading[ids] = torch.where(stop, self._line_heading[ids], heading)
        lo, hi = c.lines_duration_s
        dur = lo + (hi - lo) * torch.rand(n, device=dev)
        self.cmd_timer[ids] = torch.where(stop, 0.5 + torch.rand(n, device=dev), dur)
        self.cmd_field_rel[ids] = True
        self.cmd_target[ids] = cmd

    # ------------------------------------------------------------------ observations
    def _read_feedback(self) -> dict[str, torch.Tensor]:
        step = self._t - 1
        d = self.sig_drive.read(step)
        st = self.sig_steer.read(step)
        a = self.sig_accel.read(step)[:, 0]
        return {
            "drive_pos": d[..., 0],
            "drive_vel": d[..., 1],
            "steer_vel": st[..., 0],
            "steer_pos": st[..., 1],
            "azimuth": self.sig_cancoder.read(step)[..., 0],
            "gyro": self.sig_gyro.read(step)[:, 0],
            "gravity": a[:, :3],
            "accel": a[:, 3:],
            "drive_cur": self.sig_drive_cur.read(step)[..., 0],
            "steer_cur": self.sig_steer_cur.read(step)[..., 0],
        }

    def _sensor_obs(self) -> torch.Tensor:
        fb = self.fb
        return torch.cat(
            (
                torch.sin(fb["azimuth"]),
                torch.cos(fb["azimuth"]),
                fb["steer_vel"] * 0.1,
                fb["drive_vel"] / self.max_wheel_vel_b,
                fb["drive_dpos"] / self.max_wheel_vel_b,
                fb["gyro"] * 0.25,
                fb["gravity"],
                fb["accel_center"] / GRAVITY,
                (self.dt_model.v_bus - 12.0) / 2.0,
                fb["imu_dv"] / 0.5,
                fb["imu_peak"] / 20.0,
                fb["drive_cur"] / self.dt_model.drive_motors.stator_limit,
                fb["steer_cur"] / self.dt_model.steer_motors.stator_limit,
            ),
            dim=-1,
        )

    def _univ_sensor_obs(self) -> torch.Tensor:
        fb = self.fb
        dm = self.dt_model
        cr = dm.couple_t / dm.drive_ratio_t
        f_per_amp = dm.drive_motors.kt_nom * dm.drive_ratio_t / self.wheel_r_est.clamp_min(0.02)
        t_per_amp = dm.steer_motors.kt_nom * dm.steer_ratio_t
        w_load = self.mass_est * GRAVITY / 4.0
        return canonicalize_sensors(
            azimuth=fb["azimuth"],
            az_dpos_rate=fb["az_dpos"],
            steer_vel=fb["steer_vel"],
            steer_dpos_rate=fb["steer_dpos"],
            drive_vel=fb["drive_vel"],
            drive_dpos_rate=fb["drive_dpos"],
            gyro=fb["gyro"],
            gravity=fb["gravity"],
            accel_center=fb["accel_center"],
            v_bus=dm.v_bus,
            imu_dv_center=fb["imu_dv"],
            imu_peak_center=fb["imu_peak"],
            drive_cur=fb["drive_cur"],
            steer_cur=fb["steer_cur"],
            module_pos=self.module_pos_b,
            wheel_r=self.wheel_r_est,
            couple_over_ratio=cr,
            drive_force_per_amp=f_per_amp,
            steer_torque_per_amp=t_per_amp,
            wheel_normal_load=w_load,
        )

    def _get_observations(self) -> dict:
        self.fb = self._read_feedback()
        d_drive = (self.fb["drive_pos"] - self._prev_drive_pos) / self.step_dt
        d_steer = (self.fb["steer_pos"] - self._prev_steer_pos) / self.step_dt
        d_az = wrap_to_pi(self.fb["azimuth"] - self._prev_az) / self.step_dt
        self.fb["drive_dpos"] = torch.where(self._dpos_valid, d_drive, self.fb["drive_vel"])
        self.fb["steer_dpos"] = torch.where(self._dpos_valid, d_steer, self.fb["steer_vel"])
        self.fb["az_dpos"] = torch.where(self._dpos_valid, d_az, self.fb["steer_vel"])
        self._prev_drive_pos = self.fb["drive_pos"].clone()
        self._prev_steer_pos = self.fb["steer_pos"].clone()
        self._prev_az = self.fb["azimuth"].clone()
        self._dpos_valid[:] = True

        self.fb["accel_center"] = self.fb["accel"] - self._lever_arm_accel(
            self.fb["gyro"], self._alpha_lat_b, self.imu_pos_est
        )
        self.fb["imu_dv"], self.fb["imu_peak"] = self._imu_dv.clone(), self._imu_peak.clone()
        self._imu_dv.zero_()
        self._imu_peak.zero_()

        cmd_scale = torch.cat((self.max_speed_b, self.max_speed_b, self.max_omega_b), dim=1)
        cmd_n = self.cmd / cmd_scale
        sensors = self._sensor_obs()
        univ_sensors = self._univ_sensor_obs()
        est_actions = self._est_actions.clone()
        univ_actions = self._univ_actions.clone()

        est_dict = {
            "sensors": sensors,
            "actions": est_actions,
            "univ_sensors": univ_sensors,
            "univ_actions": univ_actions,
            "robot_params": self.robot_params.clone(),
        }
        policy = torch.cat((cmd_n, sensors[:, :self._policy_sensor_dim], self.actions), dim=-1)
        if self.estimator is not None:
            with torch.no_grad():
                self.est_y, self._est_h = step_estimator(self.estimator, est_dict, self._est_h)
            policy = torch.cat((policy, policy_features(self.est_y, self.max_speed_b, self.max_omega_b)), dim=-1)

        self._compute_slip()
        _, _, wheel_vel = self._joint_state()
        critic = torch.cat(
            (
                self.robot.data.root_link_lin_vel_b.torch / self.max_speed_b,
                self.slip,
                self.dt_model.drive_current / self.dt_model.drive_motors.stator_limit,
                wheel_vel / self.max_wheel_vel_b,
                (self.dt_model.v_bus - 12.0) / 2.0,
            ),
            dim=-1,
        )
        if self.contact is not None:
            f = self.contact.data.net_forces_w.torch
            self.events["contact"] = torch.linalg.norm(f[:, 0], dim=-1) > 30.0
            tilt = torch.linalg.norm(self.robot.data.projected_gravity_b.torch[:, :2], dim=1)
            dz = (self.robot.data.root_link_pos_w.torch[:, 2] - self.spawn_origins[:, 2] - self.spawn_heights).abs()
            self.events["uneven"] = (tilt > math.sin(math.radians(2.0))) | (dz > 0.005)
            self.extras["events"] = self.events

        slipping = self.slip > 0.05 + 0.1 * torch.linalg.norm(self._module_ground_vel(), dim=-1)
        est_dict["target"] = torch.cat(
            (
                self.robot.data.root_link_lin_vel_b.torch[:, :2],
                self.robot.data.root_link_ang_vel_b.torch[:, 2:3],
                slipping.float(),
            ),
            dim=-1,
        )
        self.extras["estimator"] = est_dict
        return {"policy": policy, "critic": critic}

    def _compute_slip(self):
        azimuth, _, wheel_vel = self._joint_state()
        ground = self._module_ground_vel()
        surf = (wheel_vel * self.wheel_r_true)[..., None] * torch.stack((torch.cos(azimuth), torch.sin(azimuth)), dim=-1)
        self.slip = torch.linalg.norm(ground - surf, dim=-1)

    # ------------------------------------------------------------------ rewards / dones
    def _get_rewards(self) -> torch.Tensor:
        c = self.cfg
        v = self.robot.data.root_link_lin_vel_b.torch
        w = self.robot.data.root_link_ang_vel_b.torch[:, 2]
        lin_err = torch.sum((self.cmd[:, :2] - v[:, :2]) ** 2, dim=1)
        ang_err = (self.cmd[:, 2] - w) ** 2
        currents = torch.sum(self.dt_model.drive_current**2, 1) + torch.sum(self.dt_model.steer_current**2, 1)
        terms = {
            "track_lin": c.rew_track_lin * torch.exp(-lin_err / c.track_sigma_lin**2),
            "track_ang": c.rew_track_ang * torch.exp(-ang_err / c.track_sigma_ang**2),
            "track_abs": c.rew_track_lin_abs * torch.sqrt(lin_err) + c.rew_track_ang_abs * torch.sqrt(ang_err),
            "slip": c.rew_slip * self.slip.sum(1),
            "current": c.rew_current * currents,
            "brownout_sag": c.rew_brownout_sag * self.dt_model.sag_accum / self.step_dt,
            "brownout_event": c.rew_brownout_event * self.dt_model.brownout_events.clamp(max=1.0) / self.step_dt,
            "action_rate": c.rew_action_rate * torch.sum((self.actions - self.prev_actions) ** 2, dim=1),
            "residual": c.rew_residual * torch.sum(self.actions**2, dim=1),
            "tipped": c.rew_tipped * self.reset_terminated.float(),
        }
        self.dt_model.sag_accum.zero_()
        self.dt_model.brownout_events.zero_()
        for k, val in terms.items():
            self._episode_sums[k] += val * (1.0 if k == "tipped" else self.step_dt)
        return sum(t * (1.0 if k == "tipped" else self.step_dt) for k, t in terms.items())

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        tipped = self.robot.data.projected_gravity_b.torch[:, 2] > -0.7
        return tipped, time_out

    def _refresh_robot_params(self, env_ids: torch.Tensor):
        """Rebuild `robot_params` [k, 16] and speed caps after drivetrain/spec randomization or jitter."""
        k = len(env_ids)
        dev = self.device
        if self._rand_dt:
            sub_base = [self._base_specs[int(i)] for i in env_ids.tolist()]
            mutated = self.dt_model.randomize_drivetrain_specs(env_ids, sub_base)
            for idx_local, eid in enumerate(env_ids.tolist()):
                self._active_specs[eid] = mutated[idx_local]
            # Randomize off-center IMU placement (+-14 cm); PhysX wheel collider radius is fixed at wheel_r_nom
            imu_xy = (torch.rand(k, 2, device=dev) * 2.0 - 1.0) * 0.14
            imu_z = torch.full((k, 1), 0.09, device=dev)
            self.imu_pos_true[env_ids] = torch.cat((imu_xy, imu_z), dim=1)
            self.imu_pos_est[env_ids] = self.imu_pos_true[env_ids]
            self.wheel_r_true[env_ids] = self.wheel_r_nom[env_ids]
            self.wheel_r_est[env_ids] = self.wheel_r_nom[env_ids]

        # Optional zero-mean spec mismatch between true physics and what the controller/estimator is told
        if self.cfg.spec_jitter:
            self.wheel_r_est[env_ids] = self.wheel_r_true[env_ids] * (1.0 + (2 * torch.rand(k, 1, device=dev) - 1) * 0.004)
            self.mass_est[env_ids] = self.mass_nom[env_ids] * (1.0 + (2 * torch.rand(k, 1, device=dev) - 1) * 0.03)
            pos_jit = (2 * torch.rand(k, 8, device=dev) - 1) * 0.004
            bmp_xy_jit = (2 * torch.rand(k, 2, device=dev) - 1) * 0.006
            bmp_z_jit = (2 * torch.rand(k, device=dev) - 1) * 0.003
            cg_jit = 1.0 + (2 * torch.rand(k, device=dev) - 1) * 0.15
        else:
            self.wheel_r_est[env_ids] = self.wheel_r_true[env_ids]
            self.mass_est[env_ids] = self.mass_nom[env_ids]
            pos_jit = torch.zeros(k, 8, device=dev)
            bmp_xy_jit = torch.zeros(k, 2, device=dev)
            bmp_z_jit = torch.zeros(k, device=dev)
            cg_jit = torch.ones(k, device=dev)

        p = torch.empty(k, ROBOT_PARAM_DIM, device=dev, dtype=torch.float32)
        p[:, 0:8] = self.module_pos_b[env_ids].reshape(k, 8) + pos_jit
        p[:, 8] = self.wheel_r_est[env_ids, 0]
        for j, eid in enumerate(env_ids.tolist()):
            sp = self._active_specs[eid]
            p[j, 9] = sp.bumper_length_x + float(bmp_xy_jit[j, 0])
            p[j, 10] = sp.bumper_width_y + float(bmp_xy_jit[j, 1])
            p[j, 11] = sp.bumper_height
            p[j, 12] = max(0.005, sp.bumper_z_bottom + float(bmp_z_jit[j]))
            p[j, 14] = sp.com_xyz[2] * float(cg_jit[j])
        p[:, 13] = self.mass_est[env_ids, 0] / 60.0
        p[:, 15] = (self.dt_model.couple_t[env_ids, 0] / self.dt_model.drive_ratio_t[env_ids, 0])
        self.robot_params[env_ids] = p

        self.max_wheel_vel_b[env_ids] = self.dt_model.max_wheel_speed_t[env_ids]
        self.max_speed_b[env_ids] = self.cfg.max_speed_frac * self.max_wheel_vel_b[env_ids] * self.wheel_r_est[env_ids]
        mod_rad = torch.linalg.norm(self.module_pos_b[env_ids], dim=-1).amax(dim=1, keepdim=True).clamp_min(0.1)
        if self._auto_max_omega:
            self.max_omega_b[env_ids] = self.max_speed_b[env_ids] / mod_rad

    # ------------------------------------------------------------------ reset
    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        env_ids = torch.as_tensor(env_ids, device=self.device).long()
        log = {}
        for k, s in self._episode_sums.items():
            log[f"Episode_Reward/{k}"] = (s[env_ids].mean() / self.max_episode_length_s).item()
            s[env_ids] = 0.0
        log["Metrics/brownout_rate"] = self.dt_model.browned_out[env_ids].float().mean().item()
        self.extras["log"] = log

        super()._reset_idx(env_ids)
        n = len(env_ids)
        dev = self.device

        if self._rand_dt or self.cfg.spec_jitter:
            self._refresh_robot_params(env_ids)

        root = self.robot.data.default_root_pose.torch[env_ids].clone()
        root[:, :2] += self.spawn_origins[env_ids, :2]
        root[:, 2] = self.spawn_origins[env_ids, 2] + self.spawn_heights[env_ids] + 0.002
        yaw = (torch.rand(n, device=dev) * 2 - 1) * math.pi
        root[:, 3:7] = torch.stack(
            (torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2), torch.cos(yaw / 2)), dim=1
        )
        if self.cfg.field_course:
            root[:, :2] += (torch.rand(n, 2, device=dev) * 2 - 1) * self.cfg.spawn_offset
        self.robot.write_root_pose_to_sim_index(root_pose=root, env_ids=env_ids)
        if self.defender is not None:
            dp = self.defender.data.default_root_pose.torch[env_ids].clone()
            ang = torch.rand(n, device=dev) * 2 * math.pi
            rad = 2.5 + torch.rand(n, device=dev) * 1.5
            dp[:, :2] = root[:, :2] + torch.stack((torch.cos(ang), torch.sin(ang)), dim=1) * rad[:, None]
            dp[:, 2] = self.spawn_origins[env_ids, 2] + 0.22
            self.defender.write_root_pose_to_sim_index(root_pose=dp, env_ids=env_ids)
            self.defender.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev), env_ids=env_ids)
            self._def_timer[env_ids] = 0.0
        self.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev), env_ids=env_ids)
        q = self.robot.data.default_joint_pos.torch[env_ids].clone()
        q[:, self._steer_ids] = (torch.rand(n, 4, device=dev) * 2 - 1) * math.pi
        self.robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=env_ids)

        zero4 = torch.zeros(n, 4, device=dev)
        q_s0 = q[:, self._steer_ids]
        q8 = q[:, self._steer_ids + self._drive_ids]
        self._q_raw_prev[env_ids] = wrap_to_pi(q8)
        self._q_unwrapped[env_ids] = q8
        self.dt_model.reset(env_ids, q_s0, zero4, q[:, self._drive_ids], zero4)
        az0 = wrap_to_pi(q_s0 + self.steer_offset[env_ids])
        self._rotor_az_offset[env_ids] = self.dt_model.th_sm[env_ids] / self.dt_model.steer_ratio_t[env_ids] - az0
        for sgl in self._signals:
            sgl.reset(env_ids)
        can = self._robot_cfg["can"]
        self.cmd_latency.reset(env_ids)
        resend = torch.rand(n, 8, device=dev) < can["control_resend_prob"]
        wait = torch.rand(n, 8, device=dev) * (1000.0 / can["control_update_hz"]) / (self.physics_dt * 1000.0)
        self.cmd_latency.steps[env_ids] += (resend * wait).long()
        self.cmd_latency.steps[env_ids] = self.cmd_latency.steps[env_ids].clamp(max=self.cfg.decimation - 1)
        lo, hi = can["cancoder_to_talon_ms"]
        self._cc_talon_lat[env_ids] = torch.round(
            (lo + (hi - lo) * torch.rand(n, 4, device=dev)) / (self.physics_dt * 1000.0)
        ).long()
        self._drive_tgt_new[env_ids] = 0.0
        self._drive_tgt_old[env_ids] = 0.0
        self._az_new[env_ids] = az0
        self._az_old[env_ids] = az0
        self.azimuth_cmd[env_ids] = az0
        self.wheel_cmd[env_ids] = 0.0
        self._v_new[env_ids] = 0.0
        self._v_old[env_ids] = 0.0
        self.actions[env_ids] = 0.0
        self._ff_new[env_ids] = 0.0
        self._est_actions[env_ids] = 0.0
        self._univ_actions[env_ids] = 0.0
        self._ff_old[env_ids] = 0.0
        self._dpos_valid[env_ids] = False
        if self.estimator is not None:
            self._est_h[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.cmd[env_ids] = 0.0
        self.cmd_src[env_ids] = 0.0
        self.cmd_field_rel[env_ids] = torch.rand(n, device=dev) < self.cfg.field_relative_prob
        self.cmd_timer[env_ids] = 0.0
        self.cmd_ramped[env_ids] = torch.rand(n, device=dev) < self.cfg.ramped_command_prob
        lo, hi = self.cfg.ramp_accel
        self.cmd_accel[env_ids] = lo + (hi - lo) * torch.rand(n, device=dev)
        self._sample_commands(env_ids)
        self.gyro_bias[env_ids] = self.sensors["gyro_bias_std"] * torch.randn(n, 3, device=dev)
        self.accel_bias[env_ids] = self.sensors["accel_bias_std"] * torch.randn(n, 3, device=dev)
        self._imu_dv[env_ids] = 0.0
        self._imu_peak[env_ids] = 0.0
        lo, hi = self.cfg.bump_interval_s
        self._bump_timer[env_ids] = lo + (hi - lo) * torch.rand(n, device=dev)
        self._bump_left[env_ids] = 0
        self._prev_v_w[env_ids] = 0.0
        self._acc_lp_w[env_ids] = 0.0
        self._prev_w_b[env_ids] = 0.0
        self._alpha_lp_b[env_ids] = 0.0
        self._prev_w_lat[env_ids] = 0.0
        self._alpha_lat_b[env_ids] = 0.0
        self._backfill_sensors(env_ids)
        phi = torch.rand(n, device=dev) * 2 * math.pi
        self.pile_dir[env_ids] = torch.stack((torch.cos(phi), torch.sin(phi), torch.zeros_like(phi)), dim=1)
        lo, hi = CARPET["carpet"]["anisotropy"]
        self.pile_eps[env_ids] = lo + (hi - lo) * torch.rand(n, 1, device=dev)


def discretize_chassis_speeds(cmd: torch.Tensor, dt: float) -> torch.Tensor:
    x, y, theta = cmd[:, 0] * dt, cmd[:, 1] * dt, cmd[:, 2] * dt
    half = theta / 2
    cos_m1 = torch.cos(theta) - 1
    small = cos_m1.abs() < 1e-9
    h = torch.where(small, 1 - theta**2 / 12, -(half * torch.sin(theta)) / torch.where(small, torch.ones_like(cos_m1), cos_m1))
    norm = torch.sqrt(h**2 + half**2)
    c, s = h / norm, -half / norm
    dx = (x * c - y * s) * norm
    dy = (x * s + y * c) * norm
    return torch.stack((dx / dt, dy / dt, cmd[:, 2]), dim=1)


def chassis_speeds_to_field(quat_w: torch.Tensor, v_b: torch.Tensor) -> torch.Tensor:
    return quat_apply(quat_w, v_b)
