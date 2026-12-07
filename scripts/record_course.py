"""Render the robot driving the field-element course with a ghost of the estimated pose.

    python scripts/record_course.py --headless --estimator logs/estimator/<run>_cal/estimator.pt

One rollout (classical stack, defender on, fixed course layout) is rendered twice per frame: once
with the WPILib SwerveDriveOdometry ghost (pink) and once with the learned estimator's ghost
(cyan), so both videos show exactly the same driving. The real robot is the simulated asset; the
white dots are its true path, the colored dots the estimated path. Both ghosts take heading from
the Pigeon (gyro yaw incl. bias) - only the translation estimate differs.

Several candidate robots are recorded (one per course tile); the one kept is chosen by WPILib
drift and bumper contact only (never by how well the learned estimator did), and every
candidate's numbers are printed. Writes <out>/course_{worst,typical}_{wpilib,learned,side_by_side}.mp4
(worst = most WPILib drift + contact, typical = median WPILib drift).
"""

import argparse
import math
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("FRC_COURSE_SEED", "7")  # fixed layout (read when the course is built)

import gymnasium as gym
import numpy as np
import torch

import frc_swerve.tasks  # noqa: F401
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--estimator", type=str, required=True)
parser.add_argument("--seconds", type=float, default=11.9, help="max length (lane stops when the run is done)")
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--num_envs", type=int, default=6, help="robots, one per tile (<= 12: non-adjacent tiles)")
parser.add_argument("--candidates", type=int, default=6, help="robots recorded; the best by WPILib drift is kept")
parser.add_argument("--fps", type=int, default=25)
parser.add_argument("--light", type=float, default=350.0, help="dome (sky) light intensity for the recording")
parser.add_argument("--sun", type=float, default=1500.0, help="distant 'sun' light intensity (shadows); 0 = off")
parser.add_argument("--plain", action="store_true", help="single carpet material instead of per-element colors")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--max_frames", type=int, default=None, help="stop early (testing)")
parser.add_argument("--out", type=str, default="docs/media")
parser.add_argument("--scenario", choices=["random", "lane", "dynamic", "wall", "medley"], default="random",
                    help="random: random commands on the full course with the defender; lane: scripted drive "
                         "over a cable protector then a BUMP and back (no defender, no shoves); dynamic: fast "
                         "straight runs while spinning, frequent reversals, aggressive defender, on the course; "
                         "wall: drive into a wall at 15-75 deg off perpendicular and slide along it (eval_wall.py); "
                         "medley: one scripted run through everything (obstacles while spinning, wall slide, "
                         "ramming a post, defense, charge station)")
parser.add_argument("--tiles", choices=["course", "drill", "gauntlet"], default="course",
                    help="course tiles; drill tiles (dense drive-over elements); gauntlet (rings of cable "
                         "protectors / BUMPs / lips around the spawn - every direction crosses them)")
parser.add_argument("--min_crossings", type=int, default=0,
                    help="only keep robots that climbed onto an element at least this many times")
parser.add_argument("--defender_probs", type=float, nargs=3, default=None, help="park ram push (dynamic scenario)")
parser.add_argument("--min_obstacle_s", type=float, default=0.0,
                    help="only keep robots that spent at least this long raised on an obstacle (ride height +1 cm)")
parser.add_argument("--lane_speed", type=float, default=2.0, help="[m/s] lane scenario drive speed")
parser.add_argument("--task", type=str, default="FRC-Swerve-Velocity-v0")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args

IN = 0.0254
MODES = {"wpilib": ("WPILib SwerveDriveOdometry", (1.0, 0.1, 0.45)),
         "learned": ("Learned estimator (GRU)", (0.0, 0.75, 1.0))}


def make_markers(name, color, ghost_x: float, ghost_y: float):
    import isaaclab.sim as sim_utils
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

    # outline ghost (bumper ring): RTX real-time ignores opacity, and a solid box would hide the robot
    solid = sim_utils.PreviewSurfaceCfg(diffuse_color=color, emissive_color=tuple(0.3 * c for c in color))
    return VisualizationMarkers(VisualizationMarkersCfg(prim_path=f"/Visuals/{name}", markers={
        "bar_x": sim_utils.CuboidCfg(size=(ghost_x, 0.07, 0.14), visual_material=solid),
        "bar_y": sim_utils.CuboidCfg(size=(0.07, ghost_y, 0.14), visual_material=solid),
        "trail": sim_utils.SphereCfg(radius=0.045, visual_material=solid),
        "nose": sim_utils.CuboidCfg(size=(0.10, 0.30, 0.22), visual_material=solid),  # marks the robot's front
    }))


def yaw_quat(yaw):  # xyzw
    z = torch.zeros_like(yaw)
    return torch.stack((z, z, torch.sin(yaw / 2), torch.cos(yaw / 2)), dim=-1)


def overlay(frame, title, color, t, err, err_hist, other_hist, label=""):
    from PIL import Image, ImageDraw, ImageFont

    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img, "RGBA")
    W, H = img.size

    def font(sz):
        for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"):
            try:
                return ImageFont.truetype(f, sz)
            except OSError:
                pass
        return ImageFont.load_default()

    c = tuple(int(255 * v) for v in color)
    d.rectangle((0, 0, W, 64), fill=(0, 0, 0, 170))
    d.text((18, 12), title, fill=c, font=font(32))
    d.text((W - 300, 18), f"t = {t:4.1f} s", fill=(255, 255, 255), font=font(26))
    d.rectangle((0, H - 120, W, H), fill=(0, 0, 0, 170))
    d.text((18, H - 108), f"position error {err:5.2f} m", fill=c, font=font(30))
    if label:
        tw = d.textlength(label, font=font(30))
        d.rectangle(((W - tw) / 2 - 16, 76, (W + tw) / 2 + 16, 124), fill=(0, 0, 0, 170))
        d.text(((W - tw) / 2, 82), label, fill=(255, 220, 80), font=font(30))
    d.text((18, H - 62), "real robot + white path  |  ghost + colored path = estimate", fill=(220, 220, 220), font=font(20))
    # error-over-time plot (this estimator solid, the other one grey)
    x0, x1, y0, y1 = W - 520, W - 20, H - 110, H - 12
    ymax = max(1.0, max(err_hist + other_hist + [0.0]) * 1.1)
    d.line((x0, y1, x1, y1), fill=(160, 160, 160), width=1)
    d.text((x0 - 70, y0 - 4), f"{ymax:.1f} m", fill=(160, 160, 160), font=font(16))
    n = int(args_cli.seconds * args_cli.fps)
    for hist, col, w in ((other_hist, (150, 150, 150), 2), (err_hist, c, 3)):
        if len(hist) > 1:
            pts = [(x0 + (x1 - x0) * i / n, y1 - (y1 - y0) * e / ymax) for i, e in enumerate(hist)]
            d.line(pts, fill=col, width=w)
    return np.asarray(img)


def main():
    import imageio.v2 as imageio

    from frc_swerve.estimator.model import estimator_state_dim, step_estimator
    from frc_swerve.estimator.odometry import WpilibOdometry, pose_exp, wrap, yaw_of

    env_cfg, _ = resolve_task_config(args_cli.task, "")
    with launch_simulation(env_cfg, args_cli):
        import omni.kit.app
        import omni.replicator.core as rep
        from isaacsim.core.rendering_manager import ViewportManager

        env_cfg.field_course = True
        env_cfg.field_tiles = args_cli.tiles
        env_cfg.scene.num_envs = args_cli.num_envs
        lane = args_cli.scenario == "lane"
        wall = args_cli.scenario == "wall"
        medley = args_cli.scenario == "medley"
        if medley:
            import frc_swerve.tasks.field_terrain as ft
            from frc_swerve.tasks.swerve_env_cfg import field_terrain_importer

            t_cfg = field_terrain_importer("course")
            t_cfg.terrain_generator.sub_terrains = {"medley": ft.FieldTileCfg(kind="medley", proportion=1.0)}
            t_cfg.terrain_generator.num_rows, t_cfg.terrain_generator.num_cols = 1, 1
            env_cfg.terrain = t_cfg
            env_cfg.scene.num_envs = 1
            env_cfg.defender = True
            env_cfg.bump_force_n = (0.0, 0.0)
            env_cfg.bump_interval_s = (1.0e+3, 1.0e+3)
            env_cfg.spawn_offset = 0.0
            env_cfg.episode_length_s = 120.0
        if wall:  # one bare walled tile per robot (spread tiles: no neighbours in view)
            import frc_swerve.tasks.field_terrain as ft
            from frc_swerve.tasks.swerve_env_cfg import field_terrain_importer

            t_cfg = field_terrain_importer("course")
            t_cfg.terrain_generator.sub_terrains = {"walls": ft.FieldTileCfg(kind="walls", proportion=1.0)}
            t_cfg.terrain_generator.num_rows, t_cfg.terrain_generator.num_cols = 6, 8
            env_cfg.terrain = t_cfg
            env_cfg.defender = False
            env_cfg.bump_force_n = (0.0, 0.0)
            env_cfg.bump_interval_s = (1.0e+3, 1.0e+3)
            env_cfg.spawn_offset = 0.0
            env_cfg.episode_length_s = 30.0
        if args_cli.scenario == "dynamic":  # translate + spin through the course, defender rams / pushes
            env_cfg.command_mode = "dynamic"  # preset in SwerveEnv.__init__
            if args_cli.defender_probs:
                env_cfg.dynamic_defender_probs = tuple(args_cli.defender_probs)
        if lane:
            import frc_swerve.tasks.field_terrain as ft
            from frc_swerve.tasks.swerve_env_cfg import field_terrain_importer

            t_cfg = field_terrain_importer("course")
            t_cfg.terrain_generator.sub_terrains = {"lane": ft.FieldTileCfg(kind="lane", proportion=1.0)}
            t_cfg.terrain_generator.num_rows, t_cfg.terrain_generator.num_cols = 1, 1
            env_cfg.terrain = t_cfg
            env_cfg.scene.num_envs = 1
            env_cfg.defender = False
            env_cfg.bump_force_n = (0.0, 0.0)       # no random shoves: only the obstacles disturb it
            env_cfg.bump_interval_s = (1.0e+3, 1.0e+3)
            env_cfg.spawn_offset = 0.0
            env_cfg.episode_length_s = 30.0          # the scripted run must not hit an episode reset
        env_cfg.seed = args_cli.seed
        env_cfg.baseline_discretize = True
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        dt = u.step_dt
        N = u.num_envs
        # one robot per course tile (no other robots driving through the shot)
        grid = u._terrain.terrain_origins
        spread = grid[::2, ::2].reshape(-1, 3)  # non-adjacent tiles: no neighbours visible over the walls
        tiles = spread if N <= len(spread) else grid.reshape(-1, 3)
        assert N <= len(tiles), f"use --num_envs <= {len(tiles)} (one robot per tile)"
        u._terrain.env_origins[:] = tiles[torch.randperm(len(tiles), generator=torch.Generator().manual_seed(1))[:N]]
        est = torch.jit.load(args_cli.estimator, map_location=dev).eval()
        h = torch.zeros(N, estimator_state_dim(est), device=dev)
        cr = u.dt_model.couple_t / u.dt_model.drive_ratio_t
        zeros = torch.zeros(N, u.cfg.action_space, device=dev)

        torch.manual_seed(args_cli.seed)
        with torch.inference_mode():
            env.reset()
        if lane:  # line the robot up facing +x at the start of the lane, settle on its wheels
            from frc_swerve.tasks.field_terrain import LANE

            ids0 = torch.arange(N, device=dev)
            root = u.robot.data.default_root_pose.torch.clone()
            root[:, :2] = u.spawn_origins[:, :2]
            root[:, 0] += LANE["start"]
            root[:, 2] = u.spawn_origins[:, 2] + u.spawn_heights + 0.002
            root[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev)
            with torch.inference_mode():
                u.robot.write_root_pose_to_sim_index(root_pose=root, env_ids=ids0)
                u.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev), env_ids=ids0)
                for _ in range(25):
                    u.cmd_timer[:] = 1.0e9
                    u.cmd_target[:] = 0.0
                    env.step(zeros)
            lane_x0 = u.spawn_origins[:, 0]
            phase, hold = 0, 0.0
        if wall:  # start 1.9 m from the +x wall, then drive into it at an angle (as scripts/eval_wall.py)
            import frc_swerve.tasks.field_terrain as ft

            wall_x = u.cfg.terrain.terrain_generator.size[0] / 2 - ft.FIELD["wall_thickness"] * ft.IN
            ids0 = torch.arange(N, device=dev)
            root = u.robot.data.default_root_pose.torch.clone()
            root[:, :2] = u.spawn_origins[:, :2]
            root[:, 0] += wall_x - 1.9
            root[:, 2] = u.spawn_origins[:, 2] + u.spawn_heights + 0.002
            hd = torch.rand(N, device=dev) * 2 * math.pi
            root[:, 3:7] = torch.stack((torch.zeros_like(hd), torch.zeros_like(hd), torch.sin(hd / 2), torch.cos(hd / 2)), 1)
            with torch.inference_mode():
                u.robot.write_root_pose_to_sim_index(root_pose=root, env_ids=ids0)
                u.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev), env_ids=ids0)
                for _ in range(25):
                    u.cmd_timer[:] = 1.0e9
                    u.cmd_target[:] = 0.0
                    env.step(zeros)
            w_speed = 1.0 + 2.0 * torch.rand(N, device=dev)
            w_ang = torch.deg2rad(15.0 + 60.0 * torch.rand(N, device=dev)) * torch.sign(torch.rand(N, device=dev) - 0.5)
            w_cmd = torch.stack((w_speed * torch.cos(w_ang), w_speed * torch.sin(w_ang), torch.zeros_like(w_speed)), 1)
            w_contact = torch.full((N,), -1.0, device=dev)
            view = getattr(u.robot, "root_view", None) or u.robot.root_physx_view
            mats = view.get_material_properties()
            if not isinstance(mats, torch.Tensor):
                import warp as wp
                mats = wp.to_torch(mats)
            w_mu = mats[:, 0, 1].to(dev)
        if medley:  # start pose, defender parked, then the scripted route (see MEDLEY in field_terrain.py)
            from frc_swerve.tasks.field_terrain import MEDLEY

            o = u.spawn_origins[0, :2]
            ids0 = torch.arange(N, device=dev)
            root = u.robot.data.default_root_pose.torch.clone()
            root[:, :2] = o + torch.tensor(MEDLEY["start"], device=dev)
            root[:, 2] = u.spawn_origins[:, 2] + u.spawn_heights + 0.002
            root[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev)
            dp = u.defender.data.default_root_pose.torch.clone()
            dp[:, :2] = o + torch.tensor(MEDLEY["defender_park"], device=dev)
            dp[:, 2] = u.spawn_origins[0, 2] + 0.22
            with torch.inference_mode():
                u.robot.write_root_pose_to_sim_index(root_pose=root, env_ids=ids0)
                u.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev), env_ids=ids0)
                u.defender.write_root_pose_to_sim_index(root_pose=dp, env_ids=ids0)
                u.defender.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev), env_ids=ids0)
                for _ in range(25):
                    u.cmd_timer[:] = 1.0e9
                    u.cmd_target[:] = 0.0
                    u._def_timer[:] = 1.0e9
                    u._def_mode[:] = 0
                    env.step(zeros)
            post = torch.tensor(MEDLEY["post"], device=dev)

            def through_post(cur):  # aim 1.6 m beyond the post, on the line from here: a head-on ram
                d = post - cur
                return post + d / torch.linalg.norm(d) * 1.6

            def away_from_defender(cur):  # 2 m directly away from the defender
                dfd = u.defender.data.root_link_pos_w.torch[0, :2] - o
                d = cur - dfd
                return cur + d / torch.linalg.norm(d).clamp_min(1e-3) * 2.0

            route = [  # label, target (tile coords or fn of current position), speed, yaw rate, time limit, defense
                ("2023 cable protector, spinning", (-1.6, -5.2), 2.0, 2.0, 4.0, False),
                ("2026 tower lip (0.25 in), spinning", (1.0, -5.2), 2.0, 2.0, 3.0, False),
                ("2026 BUMP (6.5 in ridge)", (4.2, -5.2), 2.0, 1.0, 4.0, False),
                ("sliding along the wall (sail cloth on polycarbonate)", (8.5, 1.0), 2.0, 0.0, 4.5, False),
                ("ramming a 12 in truss leg", through_post, 2.2, 0.0, 3.5, False),
                ("backing off", (1.5, 4.6), 1.5, 0.0, 3.0, False),
                ("defense: rammed, then pushed, while spinning", (-4.0, 4.6), 2.0, 2.5, 4.5, True),
                ("breaking away from the defender", away_from_defender, 2.5, 0.0, 2.5, False),
                ("driving around the truss leg", (-1.5, 0.8), 2.0, 0.0, 4.0, False),
                ("lining up for the charge station", (-5.0, 2.0), 2.0, 0.0, 4.0, False),
                ("2023 charge station (9.1 in platform)", (-5.0, -3.6), 2.6, 0.0, 6.0, False),
                ("stopped", None, 0.0, 0.0, 2.0, False),
            ]
            seg_i, seg_t, seg_target, medley_done = 0, 0.0, None, False
        # the training dome light (2000) washes the charcoal carpet out to white on camera
        import isaaclab.sim as sim_utils
        stage = sim_utils.get_current_stage()
        stage.GetPrimAtPath("/World/Light").GetAttribute("inputs:intensity").Set(args_cli.light)
        if args_cli.sun > 0:  # low sun from the side: ramps, edges and wall faces get shading and shadows
            sun = sim_utils.DistantLightCfg(intensity=args_cli.sun, angle=1.0, color=(1.0, 0.97, 0.92))
            # (x, y, z, w): Rz(30 deg) * Rx(55 deg) -> light 35 deg above the horizon, from the side
            sun.func("/World/Sun", sun, orientation=(0.4460, 0.1195, 0.2296, 0.8568))
        if not args_cli.plain:
            from frc_swerve.tasks.field_terrain import apply_field_colors
            print(f"[rec] per-element field colors: {apply_field_colors(stage)}")
        ghost_x = u._single_spec.bumper_length_x
        ghost_y = u._single_spec.bumper_width_y
        markers = {m: make_markers(m, MODES[m][1], ghost_x, ghost_y) for m in MODES}
        truth_markers = make_markers("truth", (1.0, 1.0, 1.0), ghost_x, ghost_y)

        def true_pose():
            p = u.robot.data.root_link_pos_w.torch
            return p[:, 0], p[:, 1], p[:, 2], yaw_of(u.robot.data.root_link_quat_w.torch)

        x0, y0, _, yaw0 = true_pose()
        bias = u.gyro_bias[:, 2].clone()
        t_now = u._t - 1
        odo = WpilibOdometry(u.module_pos_b, u.wheel_r_est, cr, x0, y0, yaw0, u.sig_drive.read(t_now)[..., 0],
                             u.sig_cancoder.read(t_now)[..., 0])
        lx, ly, lyaw = x0.clone(), y0.clone(), yaw0.clone()

        cands = list(range(min(args_cli.candidates, N)))
        cam_dir = np.array([0.0, -0.80, 0.60]) if lane else np.array([0.0, -0.62, 0.78])  # lane: lower side view
        W, H = args_cli.width, args_cli.height
        cam_path = "/OmniverseKit_Persp"
        rp = rep.create.render_product(cam_path, (W, H))
        annot = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        annot.attach([rp])
        out = Path(args_cli.out)
        tmp = out / "candidates"
        tmp.mkdir(parents=True, exist_ok=True)
        writers = {(c, m): imageio.get_writer(tmp / f"env{c}_{m}.mp4", fps=args_cli.fps, quality=8, macro_block_size=8)
                   for c in cands for m in MODES}
        cam = {(c, m): None for c in cands for m in MODES}
        trail = {"truth": [], "wpilib": [], "learned": []}
        err_hist = {m: {c: [] for c in cands} for m in MODES}
        contact_time = torch.zeros(N, device=dev)
        uneven_time = torch.zeros(N, device=dev)
        crossings = torch.zeros(N, device=dev)
        was_up = torch.zeros(N, dtype=torch.bool, device=dev)
        every = max(1, round(1.0 / (args_cli.fps * dt)))
        T = int(args_cli.seconds / dt)
        alive = torch.ones(N, dtype=torch.bool, device=dev)

        def grab():
            for _ in range(3):  # the annotator returns the previous frame until the pipeline catches up
                omni.kit.app.get_app().update()
            data = annot.get_data()
            if isinstance(data, dict):
                data = data.get("data")
            data = np.asarray(data, dtype=np.uint8)
            return data.reshape(H, W, -1)[:, :, :3] if data.size else np.zeros((H, W, 3), np.uint8)

        n_frames = 0
        with torch.inference_mode():
            for i in range(T):
                label = ""
                if lane:  # forward over both obstacles, stop, back over both, stop
                    xr = (u.robot.data.root_link_pos_w.torch[0, 0] - lane_x0[0]).item()
                    v = args_cli.lane_speed
                    if phase == 0 and xr > LANE["stop"]:
                        phase, hold = 1, 0.0
                    elif phase == 1:
                        hold += dt
                        if hold > 0.8:
                            phase = 2
                    elif phase == 2 and xr < LANE["start"] + 0.6:
                        phase = 3
                    vx = {0: v, 1: 0.0, 2: -v, 3: 0.0}[phase]
                    u.cmd_timer[:] = 1.0e9
                    u.cmd_field_rel[:] = True
                    u.cmd_ramped[:] = True
                    u.cmd_accel[:] = 4.0
                    u.cmd_target[:] = torch.tensor([vx, 0.0, 0.0], device=dev)
                    half = ghost_x / 2
                    cab = 7.0 * IN / 2 + half
                    bmp = 44.4 * IN / 2 + half
                    if abs(xr - LANE["cable"]) < cab:
                        label = "2023 cable protector (0.875 in)"
                    elif abs(xr - LANE["bump"]) < bmp:
                        label = "2026 BUMP (6.5 in ridge)"
                if medley:
                    cur = u.robot.data.root_link_pos_w.torch[0, :2] - o
                    lab_s, tgt, v_s, w_s, t_max, defend = route[seg_i]
                    if seg_target is None:
                        seg_target = cur.clone() if tgt is None else (tgt(cur) if callable(tgt) else torch.tensor(tgt, device=dev))
                    d = seg_target - cur
                    dist_s = float(torch.linalg.norm(d))
                    if (tgt is not None and dist_s < 0.35) or seg_t > t_max:
                        print(f"[rec] medley leg {seg_i} '{lab_s}': {'reached' if seg_t <= t_max else 'TIMED OUT'} "
                              f"after {seg_t:.1f} s at ({cur[0]:.2f}, {cur[1]:.2f}), {dist_s:.2f} m from target", flush=True)
                        seg_i, seg_t, seg_target = seg_i + 1, 0.0, None
                        if seg_i == len(route):
                            medley_done = True
                            seg_i = len(route) - 1
                        lab_s, tgt, v_s, w_s, t_max, defend = route[seg_i]
                        seg_target = cur.clone() if tgt is None else (tgt(cur) if callable(tgt) else torch.tensor(tgt, device=dev))
                        d = seg_target - cur
                        dist_s = float(torch.linalg.norm(d))
                    vel = d / max(dist_s, 1e-6) * v_s if (tgt is not None and dist_s > 1e-3) else torch.zeros(2, device=dev)
                    u.cmd_timer[:] = 1.0e9
                    u.cmd_field_rel[:] = True
                    u.cmd_ramped[:] = True
                    u.cmd_accel[:] = 4.0
                    u.cmd_target[:] = torch.cat((vel, torch.tensor([w_s], device=dev)))[None]
                    u._def_timer[:] = 1.0e9
                    u._def_mode[:] = (1 if seg_t < 1.5 else 2) if defend else 0
                    u._def_speed[:] = 2.5
                    label = lab_s
                    seg_t += dt
                if wall:
                    t_now_s = (i + 1) * dt
                    pushing = (w_contact < 0) | (t_now_s < w_contact + 3.5)
                    u.cmd_timer[:] = 1.0e9
                    u.cmd_field_rel[:] = True
                    u.cmd_ramped[:] = True
                    u.cmd_accel[:] = 4.0
                    u.cmd_target[:] = torch.where(pushing[:, None], w_cmd, torch.zeros_like(w_cmd))
                _, _, term, trunc, _ = env.step(zeros)
                if wall:
                    w_contact = torch.where((w_contact < 0) & u.extras["events"]["contact"],
                                            torch.full_like(w_contact, (i + 1) * dt), w_contact)
                alive &= ~(term | trunc)
                e = u.extras["estimator"]
                y_est, h = step_estimator(est, e, h)
                tx, ty, tz, tyaw = true_pose()
                t_el = (i + 1) * dt
                gyro = tyaw + bias * t_el
                t_now = u._t - 1
                odo.update(gyro, u.sig_drive.read(t_now)[..., 0], u.sig_cancoder.read(t_now)[..., 0])
                lx, ly = pose_exp(lx, ly, lyaw, y_est[:, 0] * dt, y_est[:, 1] * dt, wrap(gyro - lyaw))
                lyaw = gyro.clone()
                if "events" in u.extras:
                    contact_time += u.extras["events"]["contact"].float() * dt
                    dz = u.robot.data.root_link_pos_w.torch[:, 2] - u.spawn_origins[:, 2] - u.spawn_heights
                    up = dz > 0.01
                    uneven_time += up.float() * dt
                    crossings += (up & ~was_up).float()
                    was_up = up
                if i % every:
                    continue
                poses = {"wpilib": (odo.x, odo.y), "learned": (lx, ly)}
                z_g = tz - u.spawn_heights + 0.12
                ids = torch.tensor(cands, device=dev)
                if (i // every) % 2 == 0:
                    zt = (tz - u.spawn_heights)[ids]
                    trail["truth"].append(torch.stack((tx[ids], ty[ids], zt + 0.03), 1))
                    for m, (px, py) in poses.items():
                        trail[m].append(torch.stack((px[ids], py[ids], zt + 0.05), 1))
                tt = torch.cat(trail["truth"])
                truth_markers.visualize(tt, yaw_quat(torch.zeros(len(tt), device=dev)),
                                        marker_indices=torch.full((len(tt),), 2, device=dev))
                g = gyro[ids]
                cg, sg = torch.cos(g), torch.sin(g)
                hx, hy = ghost_x / 2, ghost_y / 2
                for m, (px, py) in poses.items():
                    parts, kinds = [], []
                    # bars in the body frame: (offset x, offset y, prototype), then the nose at the front
                    for ox, oy, k in ((0, hy, 0), (0, -hy, 0), (hx, 0, 1), (-hx, 0, 1), (hx + 0.05, 0, 3)):
                        parts.append(torch.stack((px[ids] + ox * cg - oy * sg, py[ids] + ox * sg + oy * cg, z_g[ids]), 1))
                        kinds.append(torch.full((len(ids),), float(k), device=dev))
                    tr = torch.cat(trail[m])
                    pos = torch.cat(parts + [tr])
                    q = torch.cat([yaw_quat(g)] * 5 + [yaw_quat(torch.zeros(len(tr), device=dev))])
                    idx = torch.cat(kinds + [torch.full((len(tr),), 2.0, device=dev)]).long()
                    markers[m].set_visibility(True)
                    markers[m].visualize(pos, q, marker_indices=idx)
                for m, (px, py) in poses.items():
                    for mm in MODES:
                        markers[mm].set_visibility(mm == m)
                    for c in cands:
                        gx, gy = px[c].item(), py[c].item()
                        rx, ry = tx[c].item(), ty[c].item()
                        err = math.hypot(gx - rx, gy - ry)
                        err_hist[m][c].append(err)
                        # follow the midpoint of robot and ghost, zoom out to keep both in view
                        look = np.array([(gx + rx) / 2, (gy + ry) / 2, 0.0])
                        dist = float(np.clip(5.5 + 1.5 * err, 5.5, 30.0))
                        if cam[(c, m)] is None:
                            cam[(c, m)] = (look, dist)
                        pl, pd = cam[(c, m)]
                        look, dist = 0.85 * pl + 0.15 * look, 0.9 * pd + 0.1 * dist
                        cam[(c, m)] = (look, dist)
                        if lane:
                            look[2] = 0.1
                        eye = look + dist * cam_dir
                        ViewportManager.set_camera_view(cam_path, eye=eye.tolist(), target=look.tolist())
                        frame = grab()
                        other = err_hist["learned" if m == "wpilib" else "wpilib"][c]
                        lab = label
                        if wall and bool(u.extras["events"]["contact"][c]):
                            vmag = torch.linalg.norm(u.robot.data.root_link_lin_vel_b.torch[c, :2]).item()
                            lab = (f"{'sliding along' if vmag > 0.2 else 'pinned on'} the wall "
                                   f"(sail cloth on polycarbonate, mu {w_mu[c]:.2f})")
                        writers[(c, m)].append_data(overlay(frame, MODES[m][0], MODES[m][1], t_el, err,
                                                            err_hist[m][c], other, lab))
                n_frames += 1
                if n_frames % 50 == 0:
                    print(f"[rec] {n_frames} frames ({t_el:.1f} s)", flush=True)
                if args_cli.max_frames and n_frames >= args_cli.max_frames:
                    break
                if lane and phase == 3 and torch.linalg.norm(u.robot.data.root_link_lin_vel_b.torch[0, :2]) < 0.05:
                    break  # back at the start and stopped
                if wall and bool((w_contact >= 0).all()) and (i + 1) * dt > float(w_contact.max()) + 5.0:
                    break  # every robot has slid and stopped
                if medley and medley_done:
                    break
        for w in writers.values():
            w.close()

        # choose by WPILib drift + contact only (never by the learned estimator's result):
        #   worst   = most WPILib drift + contact; typical = median WPILib drift
        print("[rec] candidates (final position error; bumper contact time; time on obstacles):")
        ok = []
        for c in cands:
            ew, el = err_hist["wpilib"][c][-1], err_hist["learned"][c][-1]
            few = (uneven_time[c] < args_cli.min_obstacle_s) | (crossings[c] < args_cli.min_crossings)
            print(f"  env {c}: wpilib {ew:.2f} m, learned {el:.2f} m, contact {contact_time[c]:.1f} s, "
                  f"on obstacles {uneven_time[c]:.1f} s, {int(crossings[c])} climbs{' (reset mid-run: skipped)' if not alive[c] else ''}"
                  f"{' (too few obstacles: skipped)' if few and alive[c] else ''}")
            if alive[c] and not few:
                ok.append(c)
        ok = ok or cands
        worst = max(ok, key=lambda c: err_hist["wpilib"][c][-1] + 0.5 * contact_time[c].item())
        by_drift = sorted(ok, key=lambda c: err_hist["wpilib"][c][-1])
        typical = by_drift[len(by_drift) // 2]
        pre = {"dynamic": "dynamic_", "wall": "wall_"}.get(args_cli.scenario, "")
        picks = ((pre + "worst", worst), (pre + "typical", typical))
        if wall:  # also the run the learned estimator does worst on (shows the remaining failure)
            picks += ((pre + "learned_worst", max(ok, key=lambda c: err_hist["learned"][c][-1])),)
        if medley:
            picks = (("medley", cands[0]),)
        for tag, c in ((("obstacles", cands[0]),) if lane else picks):
            for m in MODES:
                shutil.copy(tmp / f"env{c}_{m}.mp4", out / f"course_{tag}_{m}.mp4")
            ra = imageio.get_reader(out / f"course_{tag}_wpilib.mp4")
            rb = imageio.get_reader(out / f"course_{tag}_learned.mp4")
            ws = imageio.get_writer(out / f"course_{tag}_side_by_side.mp4", fps=args_cli.fps, quality=8, macro_block_size=8)
            for fa, fb in zip(ra, rb):
                ws.append_data(np.concatenate((fa, fb), axis=1))
            ws.close()
            print(f"[rec] {tag}: env {c}, wpilib {err_hist['wpilib'][c][-1]:.2f} m, learned "
                  f"{err_hist['learned'][c][-1]:.2f} m, contact {contact_time[c]:.1f} s, on obstacles "
                  f"{uneven_time[c]:.1f} s -> {out}/course_{tag}_*.mp4")
        env.close()


if __name__ == "__main__":
    main()
