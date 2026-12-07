"""ArticulationCfg for single-robot (imported or preset) and multi-robot bank swerve simulations."""

from __future__ import annotations

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim.converters import UrdfConverterCfg

from .builder import ensure_spec_asset, load_robot_bank
from .drivetrain import REPO, load_robot_meta, load_yaml, reflected_armature
from .spec import RobotSpec


def _urdf_spawn_cfg(urdf_path: Path) -> sim_utils.UrdfFileCfg:
    return sim_utils.UrdfFileCfg(
        asset_path=str(urdf_path),
        usd_dir=str(urdf_path.parent / "usd"),
        fix_base=False,
        merge_fixed_joints=True,
        self_collision=False,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="none",
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            max_depenetration_velocity=1.0,
            enable_gyroscopic_forces=True,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=2,
        ),
    )


def make_swerve_cfg(prim_path: str = "/World/envs/env_.*/Robot", spec: RobotSpec | None = None) -> ArticulationCfg:
    cfg = load_yaml("robot.yaml")
    if spec is None:
        meta = load_robot_meta(cfg)
        urdf_path = REPO / cfg["robot"]["urdf"]
        steer_arm, drive_arm = reflected_armature(cfg)
        spawn_h = meta["spawn_height"]
        steer_joints = [m["steer_joint"] for m in meta["modules"].values()]
        drive_joints = [m["drive_joint"] for m in meta["modules"].values()]
        other_joints = meta.get("other_joints", [])
    else:
        spec = ensure_spec_asset(spec)
        urdf_path = Path(spec.urdf_path) if Path(spec.urdf_path).is_absolute() else (REPO / spec.urdf_path)
        meta = load_robot_meta({"robot": {"urdf": str(urdf_path.relative_to(REPO)) if urdf_path.is_relative_to(REPO) else str(urdf_path)}})
        steer_arm, drive_arm = spec.steer_gear_inertia, spec.drive_gear_inertia
        spawn_h = spec.spawn_height
        steer_joints = [m["steer_joint"] for m in meta["modules"].values()]
        drive_joints = [m["drive_joint"] for m in meta["modules"].values()]
        other_joints = meta.get("other_joints", [])

    art = ArticulationCfg(
        prim_path=prim_path,
        spawn=_urdf_spawn_cfg(urdf_path),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, spawn_h + 0.002)),
        actuators={
            "steer": ImplicitActuatorCfg(
                joint_names_expr=steer_joints, stiffness=0.0, damping=0.0, armature=steer_arm,
                effort_limit_sim=1.0e4, velocity_limit_sim=1.0e3, friction=0.0,
            ),
            "drive": ImplicitActuatorCfg(
                joint_names_expr=drive_joints, stiffness=0.0, damping=0.0, armature=drive_arm,
                effort_limit_sim=1.0e4, velocity_limit_sim=1.0e3, friction=0.0,
            ),
        },
    )
    if other_joints:
        art.actuators["other"] = ImplicitActuatorCfg(
            joint_names_expr=other_joints, stiffness=1.0e4, damping=1.0e2
        )
    return art


def make_multi_swerve_cfg(
    bank_dir: str | Path,
    max_variants: int | None = None,
    prim_path: str = "/World/envs/env_.*/Robot",
) -> tuple[ArticulationCfg, list[RobotSpec]]:
    """Build a MultiAssetSpawnerCfg over a procedural bank of RobotSpecs for heterogeneous cloning."""
    specs = load_robot_bank(Path(bank_dir))
    if max_variants is not None:
        specs = specs[:max_variants]
    urdf_cfgs = []
    for sp in specs:
        p = Path(sp.urdf_path) if Path(sp.urdf_path).is_absolute() else (REPO / sp.urdf_path)
        urdf_cfgs.append(_urdf_spawn_cfg(p))

    steer_joints = ["steer_fl", "steer_fr", "steer_bl", "steer_br"]
    drive_joints = ["drive_fl", "drive_fr", "drive_bl", "drive_br"]
    spawn = sim_utils.MultiAssetSpawnerCfg(
        assets_cfg=urdf_cfgs,
        random_choice=False,
        activate_contact_sensors=True,
    )
    art = ArticulationCfg(
        prim_path=prim_path,
        spawn=spawn,
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, specs[0].spawn_height + 0.002)),
        actuators={
            "steer": ImplicitActuatorCfg(
                joint_names_expr=steer_joints, stiffness=0.0, damping=0.0, armature=specs[0].steer_gear_inertia,
                effort_limit_sim=1.0e4, velocity_limit_sim=1.0e3, friction=0.0,
            ),
            "drive": ImplicitActuatorCfg(
                joint_names_expr=drive_joints, stiffness=0.0, damping=0.0, armature=specs[0].drive_gear_inertia,
                effort_limit_sim=1.0e4, velocity_limit_sim=1.0e3, friction=0.0,
            ),
        },
    )
    return art, specs
