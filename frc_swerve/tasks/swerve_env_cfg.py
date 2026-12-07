"""Config for the swerve velocity-tracking and state-estimation task on FRC carpet."""

from __future__ import annotations

import copy
import os

from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.spawners.materials import PhysxRigidBodyMaterialCfg

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils.configclass import configclass

from ..robot.articulation import make_swerve_cfg
from ..robot.drivetrain import load_robot_meta, load_yaml

ROBOT = load_yaml("robot.yaml")
CARPET = load_yaml("carpet.yaml")
META = load_robot_meta(ROBOT)
TREAD = CARPET["treads"][ROBOT["wheel"]["tread"]]
WHEEL_LINKS = [m["wheel_link"] for m in META["modules"].values()]


def carpet_material() -> PhysxRigidBodyMaterialCfg:
    c = CARPET["carpet"]
    return PhysxRigidBodyMaterialCfg(
        static_friction=c["static_friction"],
        dynamic_friction=c["dynamic_friction"],
        restitution=c["restitution"],
        friction_combine_mode="multiply",
        restitution_combine_mode="multiply",
        compliant_contact_stiffness=float(c["compliant_contact_stiffness"]) or None,
        compliant_contact_damping=float(c["compliant_contact_damping"]) if float(c["compliant_contact_stiffness"]) else None,
    )


def field_terrain_importer(tiles: str = "course") -> TerrainImporterCfg:
    """Walled course tiles with field elements from recent seasons (deep-copied so runs never pollute globals)."""
    from .field_terrain import DRILL_COURSE_CFG, FIELD_COURSE_CFG, GAUNTLET_COURSE_CFG, WALLS_COURSE_CFG

    src = {"drill": DRILL_COURSE_CFG, "gauntlet": GAUNTLET_COURSE_CFG, "walls": WALLS_COURSE_CFG}.get(
        tiles, FIELD_COURSE_CFG
    )
    return TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=copy.deepcopy(src),
        max_init_terrain_level=None,
        collision_group=-1,
        physics_material=carpet_material(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(CARPET["carpet"]["color"]), roughness=1.0),
        debug_vis=False,
    )


DEFENDER_CFG = RigidObjectCfg(
    prim_path="/World/envs/env_.*/Defender",
    spawn=sim_utils.CuboidCfg(
        size=(0.84, 0.84, 0.40),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0, angular_damping=2.0),
        mass_props=sim_utils.MassPropertiesCfg(mass=64.0),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        physics_material=PhysxRigidBodyMaterialCfg(static_friction=0.3, dynamic_friction=0.3),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.7, 0.1, 0.1)),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(3.0, 0.0, 0.22)),
)

_ROOT = "/World/envs/env_.*/Robot/Geometry"
CHASSIS_CONTACT_CFG = ContactSensorCfg(prim_path=f"{_ROOT}/chassis", history_length=0, update_period=0.0)
WHEEL_CONTACT_CFGS = {
    k: ContactSensorCfg(prim_path=f"{_ROOT}/chassis/azimuth_{k}/wheel_{k}", history_length=0, update_period=0.0)
    for k in ("fl", "fr", "bl", "br")
}


@configclass
class EventCfg:
    tread_friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_LINKS),
            "static_friction_range": tuple(TREAD["static"]),
            "dynamic_friction_range": tuple(TREAD["dynamic"]),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    bumper_friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["chassis"]),
            "static_friction_range": tuple(CARPET["bumper"]["randomize"]["static"]),
            "dynamic_friction_range": tuple(CARPET["bumper"]["randomize"]["dynamic"]),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    chassis_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["chassis"]),
            "mass_distribution_params": (0.95, 1.05),
            "operation": "scale",
        },
    )
    chassis_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["chassis"]),
            "com_range": {"x": (-0.06, 0.06), "y": (-0.06, 0.06), "z": (-0.02, 0.05)},
        },
    )


@configclass
class SwerveEnvCfg(DirectRLEnvCfg):
    # timing: 1 kHz physics + TalonFX loops, 50 Hz robot controller loop
    decimation = round(ROBOT["control"]["policy_dt"] / ROBOT["control"]["physics_dt"])
    episode_length_s = 12.0

    # Configurable robot options:
    #   * robot_spec: named preset in frc_swerve/config/presets.yaml (e.g. "mk4n_l3_30x24",
    #                 "maxswerve_24x24") or path to a RobotSpec YAML. None = robot.yaml.
    #   * robot_bank: directory of procedural URDF variants (e.g. "assets/robot_bank") spawned
    #                 heterogeneously across parallel environments.
    #   * randomize_drivetrain: per-episode randomization of ratios, coupling, motors, current
    #                           limits, and off-center IMU offset (auto-enabled when robot_bank is set).
    #   * spec_jitter: realistic mismatch between true PhysX parameters and nominal parameters
    #                  reported to the estimator (wheel radius +-0.4%, module xy +-4 mm, mass +-3%,
    #                  bumper +-6/3 mm, CG height +-15%).
    robot_spec: str | None = os.environ.get("FRC_ROBOT_SPEC") or None
    robot_bank: str | None = os.environ.get("FRC_ROBOT_BANK") or None
    randomize_drivetrain: bool | None = None
    spec_jitter: bool = False

    action_mode = "module"
    residual = True
    residual_scale = 0.25
    chassis_residual_scale = 0.25
    bump_interval_s = (3.0, 8.0)
    bump_force_n = (300.0, 900.0)
    bump_duration_s = (0.06, 0.20)
    bump_lever_m = 0.35
    policy_imu_features = True

    field_course = False
    field_tiles = "course"
    defender = True
    defender_cfg: RigidObjectCfg = DEFENDER_CFG
    chassis_contact_cfg: ContactSensorCfg = CHASSIS_CONTACT_CFG
    dynamic_wheel_loads: bool = True  # use actual per-wheel vertical contact forces for scrub & rolling resistance
    defender_max_force = 690.0
    defender_speed = (1.0, 3.0)
    defender_mode_probs = (0.5, 0.25, 0.25)
    dynamic_defender_probs = (0.2, 0.4, 0.4)
    defender_mode_s = (2.0, 5.0)
    spawn_offset = 0.5

    baseline_discretize = True
    drive_feedforward = True
    ff_current_scale = 40.0
    ff_voltage_scale = 4.0

    estimator_path: str | None = None

    action_space = 12
    observation_space = 55
    state_space = 16

    sim: SimulationCfg = SimulationCfg(
        dt=ROBOT["control"]["physics_dt"],
        render_interval=round(ROBOT["control"]["policy_dt"] / ROBOT["control"]["physics_dt"]),
        physics=PhysxCfg(enable_external_forces_every_iteration=True),
        physics_material=carpet_material(),
    )
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=carpet_material(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(CARPET["carpet"]["color"]), roughness=1.0),
        debug_vis=False,
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=3.0, replicate_physics=True)
    robot: ArticulationCfg = make_swerve_cfg()
    events: EventCfg = EventCfg()

    field_relative_prob = 0.9
    robot_relative_max_lat_accel = 6.0
    max_speed_frac = 0.9
    max_omega: float | None = None
    command_resample_s = (1.0, 3.0)
    zero_command_prob = 0.1
    command_mode = "random"
    lines_speed = (1.0, 3.0)
    lines_duration_s = (1.5, 4.0)
    lines_stop_prob = 0.25
    lines_reverse_prob = 0.35
    lines_turn_prob = 0.3
    lines_omega = (0.0, 1.0)
    lines_wall_angle: tuple | None = None
    ramped_command_prob = 0.5
    ramp_accel = (3.0, 12.0)

    steer_feedback: str | None = None
    pile_anisotropy = True
    obs_noise = True

    # rewards
    rew_track_lin = 2.0
    rew_track_ang = 1.0
    track_sigma_lin = 0.25
    track_sigma_ang = 0.5
    rew_track_lin_abs = -0.5
    rew_track_ang_abs = -0.2
    rew_slip = -0.1
    rew_current = -2.0e-6
    rew_brownout_sag = -10.0  # per volt-second below robot.yaml:battery.sag_threshold (6.0 V)
    rew_brownout_event = -5.0
    rew_action_rate = -0.01
    rew_residual = -0.2
    rew_tipped = -10.0
