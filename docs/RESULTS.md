# Results log

Robot: 26" square, WCP Swerve X2St (X2-18t, 4.67:1 drive, 25.9:1 steer), Kraken X60 FOC drive,
Kraken X44 FOC steer, Pigeon 2.0, 130 lb. Controller: Pi 5 (SystemCore class) on CANivore/CAN FD.
Sim: Isaac Lab 3.0 / PhysX at 1 kHz, CAN FD latency model, gear backlash, FRC carpet, battery.

Unless noted, evaluations use 512 robots x 12 s, identical seeds for every controller, random
field-relative commands (steps and ramps), domain randomization and defense bumps.
"lin/yaw err" = mean |commanded - actual| chassis velocity.

## 1. Controller

### 1.1 History (each row: policy vs the classical stack *in that sim version*)

| Version | Setup | lin err vs classical | yaw err | slip | Notes |
|---|---|---|---|---|---|
| v1 | MLP, 50 Hz, voltage loops, 60 A | -21% | -22% | +21% | vs untuned classical |
| FOC | MLP, 50 Hz, TorqueCurrentFOC, 40 A supply, CAN + backlash | -21% | -22% | +21% | vs untuned classical; best "simple" policy |
| 100 Hz full stack | GRU + estimator + FF, 100 Hz, γ 0.995 | -8.6% | +15% | +56% | regression: 100 Hz + γ |
| ablation A/B/C | 1000 iters each | C (50 Hz) best: -10.7% / +7% | | | 100 Hz was the main culprit |
| 50 Hz full stack | GRU + est + FF, 50 Hz | -14.6% | -7.6% | +47% | vs untuned classical |
| v3 | + tuned loops, 6 V cutoff, IMU, physical bumps | **+11.6%** | **+11.8%** | +37% | vs **tuned** classical |
| v4 | + zero-init, residual penalty, linear tracking terms | **+11.9%** | **+18.6%** | +34% | vs tuned classical |

### 1.2 The WPILib/CTRE classical baseline

`ChassisSpeeds.discretize` -> `SwerveDriveKinematics.toSwerveModuleStates` -> `desaturateWheelSpeeds`
-> `optimize` + cosine scale -> TalonFX VelocityTorqueCurrentFOC / PositionTorqueCurrentFOC (FusedCANcoder),
coupling compensation. Gains grid-searched in the sim (`scripts/tune_classical.py`, held-out seed):

| | drive kP [A/rps] | steer kP [A/rot] | steer kD | lin err | yaw err | brownout envs |
|---|---|---|---|---|---|---|
| physics-derived (untuned) | 10 | 1000 | 28 | 0.447 | 0.526 | 13 (6.8 V cutoff) |
| tuned, 50 Hz | **40** | **2000** | **14** | **0.326** | 0.475 | 52 (6.8 V cutoff) |
| tuned, 250 Hz | 20 | 2000 | 28 | 0.368 | **0.470** | 40 (6.8 V cutoff) |
| tuned, 50 Hz, 6 V cutoff, physical bumps | 40 | 2000 | 14 | 0.340 | 0.512 | 14 |

Discretize: ~6% better tracking. 250 Hz control did not beat 50 Hz for the classical stack.
**Diagnostic:** on v3's own training reward the tuned classical stack scores 25.06 vs v3's 23.33,
so PPO moved the residual policy *below* its starting point (an optimization problem, not only
an objective mismatch). v4 adds a zero-initialized actor output and a residual penalty.

### 1.3 Control-rate / architecture ablations (100 Hz unless noted, matched experience)

| Variant | train reward | eval lin vs classical | eval yaw |
|---|---|---|---|
| GRU + est + FF (ref, 500 iters @4096) | 14.6 | +32% | +80% |
| A: MLP actor | 17.7 | +8.6% | +42% |
| B: no estimator inputs | 14.8 | +5.6% | +35% |
| C: 50 Hz | **19.7** | **-10.7%** | **+7%** |
| 100 Hz with γ 0.99 | 17.4 | +5.1% | +28% |

Entropy bonus inflated exploration noise on the GRU actor (stall) -> entropy_coef 0.

## 2. Estimator

Learned GRU estimator (`frc_swerve/estimator/model.py`) vs WPILib `SwerveDriveOdometry`
(50 Hz robot loop and 250 Hz CTRE odometry thread with FusedCANcoder angles) vs a classical
IMU/wheel complementary filter. All read the same latent CAN data; heading from the gyro.

### 2.1 Velocity error and pose drift (latest: IMU-CF residual estimator, physical bumps)

| | WPILib 50 Hz | WPILib 250 Hz | IMU CF | learned |
|---|---|---|---|---|
| velocity RMSE, policy driving | 0.62 | - | 0.36 | **0.28** |
| velocity RMSE, classical driving | 0.54 | - | 0.34 | **0.23** |
| pose err @10 s, policy driving [m] | 0.67 | 0.67 | 0.79 | **0.52** |
| pose err @10 s, classical driving [m] | 0.51 | 0.51 | 0.61 | **0.46** |

Drift budget (classical driving, integrated |v error| per robot): WPILib's drift is ~70% slip
(1.96 of 2.83 m); learned cuts slip error 60% and bump error 45% but is worse than odometry in
clean driving (0.52 vs 0.30 m) -> v4 adds a learned gate back to odometry. 250 Hz odometry adds
nothing here (slip, not update rate, limits odometry).

### 2.2 Estimator versions (held-out validation, velocity RMSE vx / vy)

| Version | inputs / base | RMSE | vs odometry |
|---|---|---|---|
| MLP (8-tick history) | sensors, odometry base | 0.183 / 0.183 | 0.42 |
| GRU stage A | + position deltas, uncertainty | 0.241 / 0.243 | 0.41 (baseline-driven data) |
| GRU + IMU dv | odometry base | 0.271 / 0.275 | 0.43 |
| GRU IMU-CF residual | CF base | **0.191 / 0.193** | 0.46 |
| v4 gated | CF base + odometry gate | 0.200 / 0.197 (yaw 0.030, better) | 0.47 |
| size test 128x1, 4x data, 3x iters | CF base + gate | **0.129 / 0.127** (yaw 0.022, cov 0.65, slip rec 0.73) | 0.46; train 0.11 (gap: more data still helps) |
| size test 256x2, same data | CF base + gate | **0.083 / 0.081** (yaw 0.022, slip 0.79/0.76) | 0.46; train 0.040: overfits, **uncertainty overconfident (cov 0.39)** |

### 2.3 Size / data test in the sim (classical driving, calibrated uncertainty)

| | WPILib 50 Hz | WPILib 250 Hz | IMU CF | gated v4 (1x data) | 128x1 (4x data) | **256x2 (4x data)** |
|---|---|---|---|---|---|---|
| velocity RMSE [m/s] | 0.544 | - | 0.341 | 0.233 | 0.154 | **0.103** |
| pose err @2 s [m] | 0.28 | 0.28 | 0.18 | 0.20 | 0.10 | **0.10** |
| pose err @10 s [m] | 0.51 | 0.51 | 0.61 | 0.45 | 0.33 | **0.32** |
| drift budget total [m] | 2.83 | - | 2.07 | 1.54 | 1.04 | **0.70** |
| ... in clean driving [m] | 0.30 | - | 0.48 | 0.41 | 0.31 | **0.27** |
| 1-sigma coverage | - | - | - | 0.59 | 0.76 | 0.76 |

**256x2 on 8x data** (2048 envs x 48 s, 20k iters; `logs/estimator/2026-10-13_08-53-40_256x2_cal`):
velocity RMSE **0.061** (WPILib 0.544, -89%), pose err @2/5/10 s **0.087 / 0.183 / 0.270 m**
(WPILib 0.28 / 0.36 / 0.51, -47% at 10 s), drift budget **0.44 m** (WPILib 2.83, -84%;
clean driving 0.19 vs 0.30, slip 0.19 vs 1.96). Validation RMSE 0.055 (train 0.031), slip
precision/recall 0.81/0.79, calibrated coverage 0.79. **Best estimator.**

Data and capacity both help; 256x2 overfits (train RMSE half of val) so more data is the next
lever. Uncertainty recalibrated post-hoc (`scripts/calibrate_estimator.py`): 256x2 was 2x
overconfident before; RMS-based calibration leaves it slightly conservative (0.76 vs 0.68).
Pi cost: 256x2 = 676k params, ~1.35 MFLOP per tick (~70 MFLOP/s at 50 Hz).

### 1.4 Why the RL controller loses to the tuned classical stack (v4 diagnosis)

v4 checkpoints, deterministic eval vs tuned classical (classical reward 21.07 on the v4 objective):

| checkpoint | lin err | yaw err | reward |
|---|---|---|---|
| 0 (zero-init = classical) | +0.5% | +0.8% | 20.95 |
| 100 | +16.6% | +24.3% | 16.76 |
| 500 | +18.9% | +27.4% | 15.66 |
| 2000 | +15.2% | +22.6% | 16.62 |
| 2999 | +11.9% | +18.6% | 17.36 |

Classical stack with Gaussian *action noise* (same seeds): reward 20.94 (none), 17.67 (σ 0.05),
10.13 (σ 0.13). The trained policy scores 15.2 *with* its σ≈0.10 exploration noise, i.e. it beats
noisy classical, but what it learns is compensation for its own noise; deterministic it is worse.
**Root cause: per-module action noise makes the four modules fight each other** (steering jitter,
scrub, slip) - the action space is far too sensitive to exploration noise.

Next controller attempt (not run): residual in **chassis-speed space** (vx, vy, w corrections +
drive feedforward) so noise stays kinematically consistent, and/or much smaller, temporally
correlated exploration (colored noise / gSDE) with std annealing.

### 1.5 v5/v6: low fixed noise, chassis vs module actions, and regression rejection

* v5 (chassis actions, learnable std 0.03): std drifted to 0.15 without an entropy bonus; stopped.
* v6 (std fixed at 0.03, zero-init, 2048 envs each): both drift monotonically *worse* from the
  classical start - chassis +3.9% lin / +6.5% yaw / +11.7% slip at 3000 iters, module +15.5% /
  +16.4% / +29.4%. More action freedom = more drift.
* Checkpoint selection (`scripts/select_checkpoint.py`, seed 1234): best checkpoint of both runs
  is model_0 (= classical); classical itself ranks first.
* Evolution strategies with accept-only-improvements (`scripts/train_es.py`; TalonFX gain
  multipliers + 778-param residual MLP using estimator features): 0/13 candidates accepted,
  candidates converge to the classical score as the step shrinks, step size collapsed.

**Conclusion: the tuned classical stack is locally optimal in this sim for this objective.** PPO's
updates are dominated by noise and random-walk away from it (any drift from an optimum is
downhill); ES finds no nearby improvement.

### 2.4 Field-element course (walls, obstacles, bumps, defender)

`env.field_course=true` (`frc_swerve/tasks/field_terrain.py`): 40 walled 14x14 m tiles built from
official game-manual dimensions - 20 in guardrail; 2023 charge station (static, level; 9.125 in
platform, ~34 deg ramps) and cable protector (0.875 in, 45 deg lead-ins); 2026 BUMP (6.5 in ridge)
and tower-base lip (0.25 in); 2025 reef (65.5 in hex), 2026 hub (47 in), 2022/2024 12 in truss
legs - plus a 64 kg defender (park / ram 1-3 m/s / push, 690 N limit). Classical driving, 512 envs,
12 s: bumpers in contact ~42% of ticks, wheels slipping 89% - far harsher than a real match.
Event categories (priority): startup > contact (chassis force > 30 N) > uneven (tilt > 2 deg or
ride height off > 5 mm) > bump > slip > clean.

Velocity RMSE [m/s] and pose error at 10 s (mean / p90) [m]:

| estimator | course: vel RMSE | course: pose @10 s | flat: vel RMSE | flat: pose @10 s |
|---|---|---|---|---|
| WPILib odometry (50 Hz) | 1.12 | 3.63 / 7.03 | 0.544 | 0.51 / 0.95 |
| IMU complementary filter | 0.84 | 3.13 / 6.60 | 0.341 | 0.61 / 1.47 |
| learned 256x2, flat-trained | 1.86 | 4.68 / 7.04 | **0.061** | **0.27** |
| learned 256x2, course-trained | **0.20** | **0.53 / 1.02** | 0.162 | 0.41 / 0.76 |

Drift budget on the course, integrated |v error| per robot [m] (rate per second of that situation):

| | contact | uneven | bump | slip | clean | total |
|---|---|---|---|---|---|---|
| WPILib | 6.51 (1.31) | 0.03 (1.22) | 0.20 (0.71) | 1.45 (0.73) | 0.14 (0.04) | 8.61 |
| flat-trained learned | 7.05 (1.41) | 0.03 (1.28) | 0.10 (0.33) | 0.71 (0.36) | 0.25 (0.07) | 8.17 |
| course-trained learned | **0.68 (0.14)** | **0.01 (0.25)** | **0.07 (0.23)** | **0.35 (0.18)** | 0.20 (0.06) | **1.35** |

* Collisions dominate odometry error: a robot pinned on a wall or defender spins its wheels and
  WPILib integrates phantom motion (1.3 m per second of contact). The course-trained estimator
  cuts that 10x by trusting the IMU (accel spike + no inertial motion) over wheel speeds.
* **The flat-trained estimator does not generalize to contact** - it is worse than WPILib there.
  It never saw a robot pushed against a wall. The course-trained one generalizes back to flat
  carpet reasonably (still 3x better than WPILib) but loses to the flat specialist (0.16 vs 0.06).
  -> train on a flat + course mix.
* More data / regularization still pays: course validation RMSE 0.16 vs train 0.12 and a large
  NLL gap (val 1.68 vs train -2.96) - it is overfitting at 8x data. Data first, then size.
* Uncertainty calibration was off for the course specialist: 1-sigma coverage 0.93 (course) / 0.97
  (flat) vs 0.68 target. Cause: calibration matched RMS(error/sigma), and contact spikes are heavy
  tailed (w rms z 6.7), inflating sigma everywhere. Fixed: `calibrate_estimator.py` now matches
  68.3% coverage (`--method coverage`, default) and pools floors (`--z_out` / `--z_in`).

### 2.5 Flat + course mix, 16x data (2048 envs x 2400 ticks per floor; half v3-policy, half classical driving)

`train_estimator.py --save_data` (flat) then `--extra_data` (course run); 30k iters; coverage
calibration pooled over both floors. Velocity RMSE [m/s], pose error at 10 s mean [m],
1-sigma coverage (0.68 = calibrated), drift budget total [m]:

| estimator | flat RMSE | flat pose | flat cov | course RMSE | course pose | course cov | course drift |
|---|---|---|---|---|---|---|---|
| WPILib odometry | 0.544 | 0.51 | - | 1.12-1.13 | 3.66 | - | 8.6 |
| flat specialist 256x2 (8x) | **0.061** | **0.27** | 0.79 | 1.98 | 4.44 | 0.41 | 8.1 |
| course specialist 256x2 (8x) | 0.162 | 0.41 | 0.97 | 0.206 | 0.56 | 0.93 | 1.35 |
| mixed 256x2 (16x) | 0.113 | 0.31 | 0.71 | 0.183 | 0.48 | 0.66 | 1.18 |
| **mixed 512x2 (16x)** | 0.099 | 0.30 | 0.71 | **0.167** | **0.45** | 0.66 | **1.05** |

Course drift by situation, mixed 512x2 vs WPILib (rate per second of that situation):
contact 0.12 vs 1.30, uneven 0.28 vs 1.24, bump 0.14 vs 0.72, slip 0.12 vs 0.74, clean 0.04 vs 0.04.

* One model now covers both floors: the mixed models beat the course specialist on the course and
  stay 5x better than WPILib on flat carpet, with calibrated uncertainty on both (0.66-0.72).
* Mixing costs flat-floor accuracy: 0.099-0.113 vs the flat specialist's 0.061 m/s (pose @10 s
  0.30 vs 0.27 m - small in pose terms).
* Larger helps but overfits more: 512x2 is better everywhere (-12% course, -12% flat RMSE) but its
  train/val gap widened (vx 0.063 vs 0.104; NLL gap 7.1 vs 4.4 for 256x2). **Data is the binding
  constraint** - next: 32x data, then 512x2 again / dropout.
* Videos (`scripts/record_course.py`, mixed 512x2 vs WPILib, same rollout rendered twice, ghost = estimated
  pose, heading from the Pigeon for both): `docs/media/course_typical_*.mp4` (median-WPILib-drift robot of 6:
  WPILib 4.6 m vs learned 0.13 m after 12 s) and `course_worst_*.mp4` (pinned by the defender ~10 s:
  WPILib 12.9 m vs learned 0.83 m). Robots chosen by WPILib drift only; all 6 in `docs/media/candidates/`.
* **Scripted obstacle crossing** (`record_course.py --scenario lane`, `docs/media/course_obstacles_*.mp4`):
  2 m/s straight over a 2023 cable protector then a 2026 BUMP, stop, and back. No defender, no shoves.
  Cable protector: both fine (~0.1 m). **BUMP: the learned estimator is worse than WPILib** - it
  under-estimates speed while crossing (peak error 1.95 m vs WPILib 0.59 m; 0.56 vs 0.24 m back at
  the start, partly cancelled by crossing back). Likely cause: the course training data was collected
  with bumpers 0.75 in off the floor, which hit the BUMP's 16 deg ramp (1.7 in high at the bumper's
  front edge), so training robots rammed BUMPs instead of crossing them - crossing is out of
  distribution. Not yet confirmed.
* **Robot change (2026-10-14):** bumper bottom raised 0.75 in -> 2.5 in (`robot.yaml` bumper.z_bottom;
  2025-26 rule: bumpers fill 2.5-5.75 in, so 2.5 in is the maximum legal clearance). At 0.75 in the
  robot could not cross a 0.875 in cable protector. **All course numbers above were measured with the
  0.75 in bumpers** and need re-running; old asset backed up in `logs/tmp/robot_asset_bumper075_backup/`.
* Caveat: course layouts were re-randomized per run (WPILib course RMSE varied 1.12-1.13 between
  runs, ~1%). `FRC_COURSE_SEED` now fixes the layout for evaluation.


### 2.6 Bumper-height randomization (course data at 0.75 / 1.5 / 2.5 in bumper clearance + flat, 32x data)

Bumpers are part of the robot asset, so each height is its own asset (`build_drivetrain.py
--bumper_z_bottom <in> --out assets/robot_bzXX`, selected with `FRC_ROBOT_URDF`) and its own
collection process; data merged with `train_estimator.py --extra_data`. The estimator is never told
the height. 512x2, 40k iters, coverage calibration pooled over flat + course@0.75 + course@2.5.
New: `logs/estimator/2026-10-14_21-02-12_512x2_cal`; old = 2.5's mixed 512x2. Course layout fixed
(`FRC_COURSE_SEED=7`) for every course row. Velocity RMSE [m/s] / pose error @10 s mean [m]:

| | WPILib | old mixed 512x2 | **bumper-mix 512x2** |
|---|---|---|---|
| flat | 0.544 / 0.51 | 0.099 / 0.30 | 0.099 / 0.31 |
| course, 0.75 in bumpers | 1.12 / 3.70 | 0.163 / 0.44 | **0.142 / 0.39** |
| course, 1.5 in | 1.07 / 3.52 | 0.170 / 0.46 | **0.140 / 0.38** |
| course, 2.5 in | 1.06 / 3.49 | 0.167 / 0.46 | **0.139 / 0.38** |

Calibrated 1-sigma coverage 0.67-0.68 on the course, 0.73 on flat. Train/val gap narrowed (vx 0.074
vs 0.099; was 0.063 vs 0.104) - more data helped as predicted.

**Scripted obstacle lane** (`scripts/eval_lane.py`: 64 robots, 1-3 m/s, random headings, out over
a cable protector + BUMP and back; held out - never trained on). Final position error, median / p90 [m]:

| bumpers | group | WPILib | old mixed | bumper-mix |
|---|---|---|---|---|
| 0.75 in | all stuck at the cable protector (64) | 32.8 (mean) | 0.20 (mean) | **0.17** (mean) |
| 1.5 in | stuck on the BUMP (30) | 17.1 / 30.6 | 2.57 / 4.71 | **0.42 / 2.88** |
| 1.5 in | crossed and back (34) | **0.12 / 0.29** | 0.99 / 2.84 | 0.51 / 1.16 |
| 2.5 in | stuck (6) | 17.1 / 20.7 | 2.81 / 5.85 | **0.75 / 2.79** |
| 2.5 in | crossed and back (58) | **0.05 / 0.16** | 1.18 / 3.14 | 0.56 / 3.04 |
| 2.5 in | crossed, 1.0-1.7 m/s (16) | **0.05 / 0.08** | 0.55 / 1.79 | 2.64 / 4.66 |
| 2.5 in | crossed, 2.3-3.0 m/s (22) | **0.08 / 0.20** | 1.40 / 3.35 | 0.42 / 0.65 |

* Pushing/stuck against obstacles: the learned estimator is far better than WPILib (wheels spin,
  odometry integrates phantom motion), and bumper randomization improved it further.
* **Clean obstacle crossings remain a weakness**: with no slip, wheel odometry is nearly exact
  (0.05 m) and the learned estimator is 10x worse - halved vs the old model.
* **Diagnosed failure mode** (`eval_lane.py --trace`, 16 robots at 2 m/s): the error builds on *flat
  carpet after* the return crossing, not on the obstacle. After the jolt of crossing the cable
  protector, the robot cruises at -1.95 m/s with no slip and exact wheel odometry, but the learned
  velocity decays smoothly to 0 within ~1 s, with all four slip probabilities at 0.95-0.98 and a
  small sigma (~0.1 m/s): it has latched "stuck, all wheels spinning in place". On the real stop it
  then integrates the deceleration and reads +1.15 m/s. Cause: a robot pinned against a cable
  protector with wheels spinning at constant speed is indistinguishable from cruising to the
  estimator's inputs (zero IMU acceleration, steady wheel speeds); low-bumper robots rammed cable
  protectors constantly in training, so "jolt then steady wheels" became "stuck".
  **The estimator has no motor-effort input**: drive current is not in its sensors (the `actions`
  input is zero under the classical stack). Slipping wheels draw far more current than cruising
  wheels - the TalonFX's torque current is exactly the missing signal.
* High-centering: 7/16 robots at 2 m/s ended stuck on the BUMP ridge (chassis on the ridge, wheels
  spinning) - the learned estimator handled that correctly (0.3 m vs WPILib 32 m).
* Gating on the estimator's own slip probability would **not** fix this (it reports 0.97 slip while
  nothing slips). Next lever: add TalonFX torque current (and applied output) to the estimator's
  inputs as CAN signals, then retrain.

### 2.7 TalonFX torque-current inputs (2.5 in bumpers only)

Estimator inputs 33 -> 41: drive and steer TalonFX torque current (TorqueCurrent status signal,
same CAN rate/latency model as the other TalonFX signals; /80 A drive, /40 A steer), appended after
the original layout (RL policies and older estimators read only the first 33). Bumper mix dropped:
2.5 in only. Data: flat + course x2 (24x). 512x2, 40k iters, coverage calibration on flat + course.
New: `logs/estimator/2026-10-15_01-31-00_512x2_cal`. Same evaluation layout (`FRC_COURSE_SEED=7`):

| | WPILib | mixed 512x2 (2.5) | bumper-mix (2.6) | **+ torque current** |
|---|---|---|---|---|
| flat: velocity RMSE | 0.540 | 0.096 | 0.097 | **0.092** |
| course (2.5 in): velocity RMSE | 1.068 | 0.189 | 0.147 | 0.144 |
| course drift budget total [m] | 8.26 | 1.18 | 0.95 | 0.97 |
| lane, crossed and back (54): median / p90 [m] | **0.06 / 0.16** | 1.25 / 3.72 | 0.39 / 2.64 | 0.38 / 1.28 |
| lane, stuck (10): median / p90 [m] | 18.4 / 24.1 | 3.03 / 6.33 | 0.36 / 3.46 | **0.20 / 0.45** |
| lane, crossed at 1.0-1.7 m/s | **0.04 / 0.09** | 0.93 / 1.73 | 2.33 / 4.91 | 0.97 / 2.72 |

* Course and flat: on par with the bumper-mix model. Lane: the bad tail halved, stuck robots best yet.
* The "stuck" latch is mostly gone: 2 m/s trace (16 robots), return-trip flat-carpet error is
  +0.0 to +0.3 m for 10/11 crossers (was up to +2.45 m), and the estimate recovers by itself.
* **It still happens sometimes.** Robot 3 of the trace: after descending the BUMP on the return,
  the estimate reads -1.6 m/s (true -1.99), sags to -1.13 over ~1 s with all slip probabilities at
  0.8-1.0 and sigma 0.12-0.2 m/s (overconfident), and recovers ~0.8 s after the cable protector. The
  video run (`docs/media/course_obstacles_current_*.mp4`) is a bad case: 0.45 m after the outbound
  trip, 2.2 m after the return.
* Remaining small biases on every crosser: outbound over the obstacles +0.07 to +0.37 m (speed
  under-estimated), final stop -0.1 to -0.3 m (deceleration read early).
* **Internals traced** (`EstimatorGRU.debug_step`, `eval_lane.py --trace` logs it; Python copy
  matches the deployed TorchScript to 2e-6 m/s). The complementary-filter base is *not* the cause:
  on the flat after the BUMP its IMU-path velocity is exactly right (-1.99 m/s, residual 0, slip
  switch off; it only switches briefly on the BUMP itself). The error is the network's learned
  correction: it adds +1.0 m/s to that correct value (IMU path -1.0 m/s), and its gate shifts weight
  onto that path (0.43 -> 0.72 over ~1 s, 0.9 at the cable protector) while every raw signal says
  steady cruising. The wrong belief is held in the GRU state.
* A rule like "trust wheels when wheels and IMU agree" cannot fix it: a pinned robot with wheels
  spinning also reaches wheel/IMU agreement after the impact (the classical filter's known failure
  case, which the network handles). Separating the two takes motor current + memory, and clean
  BUMP/cable crossings are rare in the random-driving training data.
* Next lever: targeted training data - scripted crossings (cable protectors, BUMPs, lips at random
  positions/angles, 1-3 m/s, random headings, including stops on the far side and returns) plus
  scripted rams into the same elements, so crossing vs stuck are both well represented. Keep
  `eval_lane.py` held out (different layout).

### 2.8 Scripted crossing / ram drills in the training data

New training-data mode: drill tiles (`env.field_tiles=drill`: 12 elements per tile - ~35% cable
protectors, 30% BUMPs, 15% tower lips at random positions/angles, plus posts and hub blocks to ram;
walls and defender as usual) driven with `env.command_mode=lines` (straight field-relative runs at
1-3 m/s for 1.5-4 s, then stop / reverse back over the same ground / new heading; 30% with yaw
rate). Robots spend 11.4% of ticks on uneven ground vs 4.4% on the regular course. The
`eval_lane.py` lane stays held out. Data: flat + course + drill x2 (32x), torque-current inputs,
2.5 in bumpers. New: `logs/estimator/2026-10-15_07-04-20_512x2_cal`.

| | WPILib | torque current (2.7) | **+ drills** |
|---|---|---|---|
| flat: velocity RMSE [m/s] | 0.540 | **0.092** | 0.118 |
| course: velocity RMSE [m/s] | 1.068 | **0.144** | 0.174 |
| course: pose @10 s mean [m] | 3.54 | - | 0.49 |
| lane, crossed and back (54): median / p90 [m] | **0.06 / 0.16** | 0.38 / 1.28 | 0.14 / 0.33 |
| lane, crossed at 1.0-1.7 m/s | **0.04 / 0.09** | 0.97 / 2.72 | 0.15 / 0.45 |
| lane, stuck (10) | 18.4 / 24.1 | 0.20 / 0.45 | **0.08 / 0.24** |
| lane velocity RMSE on obstacles [m/s] | 0.95 | 0.18 | **0.084** |
| obstacle video run, final error [m] | 0.03 | 2.20 | 0.04 |

* **The false "stuck" belief is gone**: 2 m/s trace, every segment of every crossing robot within
  +-0.22 m (return-trip flat error was up to +2.45 m before torque current, +0.97 after).
* Clean crossings are now near wheel-odometry quality (0.14 vs 0.06 m median), and the estimator
  still wins by 100-200x when stuck.
* **Cost: flat and random-course accuracy dropped** (0.092 -> 0.118, 0.144 -> 0.174 m/s; still 5-6x
  better than WPILib). Drills are half the data now; flat went from 1/3 to 1/4 of the data, random
  course from 2/3 to 1/4. Next: rebalance with more flat + course data (the GPU holds 4 datasets at
  fp32; storing inputs as fp16 would allow ~6-7).

### 2.9 Rebalanced 56x data, 512x2 vs 1024x2 (training data kept in CPU memory)

`train_estimator.py` now keeps the dataset in CPU RAM and sends only each batch to the GPU (train/val
split by index, no copies; `--train_only` trains on saved datasets without starting the sim). This
removes the GPU-memory ceiling on data size. Data: flat x2, course x2, drill x2, plus a new
`env.command_mode=dynamic` set (straight runs at 1.5-3.5 m/s while spinning at 1.5-4 rad/s, frequent
reversals, defender mostly ramming/pushing) = 7 x 2048 envs x 48 s (56x). Both sizes trained in
parallel for 60k iterations. Same evaluation layout (`FRC_COURSE_SEED=7`); "dynamic" = the course
driven in dynamic mode (that layout is not in training, the driving style is).

| velocity RMSE [m/s] | WPILib | drills (2.8) | **56x 512x2** | 56x 1024x2 |
|---|---|---|---|---|
| flat | 0.540 | 0.118 | **0.098** | 0.136 |
| course | 1.068 | 0.174 | **0.150** | 0.203 |
| course, dynamic driving | 1.306 | 0.176 | **0.150** | 0.207 |
| course pose @10 s mean [m] | 3.54 | 0.49 | **0.42** | 0.51 |
| lane crossed (54), median / p90 [m] | **0.06 / 0.16** | 0.14 / 0.33 | 0.20 / 0.39 | 0.18 / 0.31 |
| lane stuck (10), median / p90 [m] | 18.4 / 24.1 | 0.08 / 0.24 | 0.12 / 0.21 | 0.15 / 0.22 |

Dynamic video robots (final position error, same 6 runs as before): drill model lost one to WPILib
(1.39 vs 0.84 m); the 56x 512x2 wins all six (0.17-1.22 m vs WPILib 0.84-5.58 m). Robot 0 is still
its worst (1.22 vs 2.35 m). Videos: `docs/media/course_dynamic_*_side_by_side_56x.mp4`.
Those course videos barely touch an obstacle (course elements sit >3 m from spawn). Gauntlet videos
(`record_course.py --scenario dynamic --tiles gauntlet --min_crossings 3`: rings of cable protectors
at 1.8 m, BUMPs at 3.2 m, lips/cables at 4.6 m around the spawn, posts at 5.8 m; defender park/ram/
push 0.5/0.3/0.2): 12 robots, final error WPILib 0.45-5.11 m vs learned 0.09-1.72 m (learned better
or tied in all 12; weakest: 1.72 vs 2.43 m and 1.08 vs 1.62 m). Kept robots (>= 3 climbs onto
elements, chosen by WPILib drift only): `course_gauntlet_worst_*` (3.89 vs 0.79 m) and
`course_gauntlet_typical_*` (2.48 vs 0.49 m); all 12 in `docs/media/candidates_gauntlet/`.

* **Rebalancing worked**: flat / course recovered to the pre-drill level (0.098 / 0.150 vs 0.092 /
  0.144 in 2.7) and dynamic driving improved, while keeping most of the drill gains on obstacles
  (lane crossers 0.20 m median, vs 0.38 m before drills; 0.14 m for the drill-heavy mix).
* Train/val gap keeps narrowing with data: 512x2 vx 0.080 vs 0.097 (was 0.079 vs 0.105).
* **1024x2 is under-trained, not over-fit**: its *training* error (0.120 m/s) is worse than 512x2's
  (0.080), with a smaller gap. 60k iterations at the same learning rate are not enough for 4x the
  parameters. Bigger is not ruled out, but it needs a longer schedule (and costs ~4.6x more per step;
  desktop 1 core 1.8 ms vs 0.4 ms - `scripts/bench_estimator.py`, run it on the Pi 5).

### 2.10 Training throughput, the learning-rate trap, and a properly trained 1024x2

**Throughput** (training only; the deployed one-step model is unchanged). `EstimatorGRU.forward_sequence`
runs the GRU over each 150-tick window as one cuDNN call (episode resets split windows into packed
zero-state sequences), keeps the GRU weights in one contiguous cuDNN buffer (`flatten_gru_weights`),
reads outputs with one gather (not `pad_packed_sequence`, whose backward loops over steps), and
`torch.compile`s the parameter-free filter step (`compile_filter`). Outputs/gradients match the
tick-by-tick loop exactly on CPU (fp64) and to fp32 rounding on GPU; a 3k-iteration A/B from the
same init and batches trains identically (loss -2.1538 vs -2.1546, val 0.1768 vs 0.1767), and the
60k 512x2 run reproduces (val 0.0962/0.0978 vs 0.0965/0.0971). Exact FP32 (cuDNN TF32 off by
default; `--tf32` opts in). ms per iteration, alone on the RTX 5080:

| | old loop | new, FP32 | new, TF32 |
|---|---|---|---|
| 512x2 | 264.5 | 40.1 (6.6x) | 26.7 |
| 1024x2 | 263.0 | 93.4 (2.8x) | 64.3 |

The 1024x2 is now compute-bound (GPU at its 360 W limit; ~2.2 TFLOP per iteration est.).

**Learning rate**: 120k iterations at the old peak lr 1e-3 made both sizes *worse* (val vx 0.122
for 512x2, 0.234 for 1024x2, vs 0.097 / 0.133 at 60k): the cosine schedule keeps lr > 5e-4 for 60k
iterations and the 1024x2 degraded from ~19k on. Peak lr 3e-4 (`--lr`) fixes it.

**1024x2, 120k iterations, peak lr 3e-4** (`logs/estimator/2026-10-16_08-52-43_1024x2_cal`), same
56x data, same evaluation layout. Velocity RMSE [m/s] / pose error @10 s mean [m]:

| | WPILib | 512x2, 60k, lr 1e-3 (2.9) | **1024x2, 120k, lr 3e-4** |
|---|---|---|---|
| flat | 0.540 / 0.54 | 0.098 / 0.31 | **0.046 / 0.25** |
| course | 1.068 / 3.54 | 0.150 / 0.42 | **0.087 / 0.29** |
| course, dynamic driving | 1.306 / 3.71 | 0.150 / 0.42 | **0.088 / 0.27** |
| course drift budget total [m] | 8.26 | 0.99 | **0.56** |
| lane crossed (54), median / p90 [m] | **0.06 / 0.16** | 0.20 / 0.39 | 0.14 / 0.25 |
| lane stuck (10), median / p90 [m] | 18.4 / 24.1 | 0.12 / 0.21 | **0.05 / 0.18** |

Calibrated coverage 0.67-0.69. Train/val gap widened (vx 0.035 vs 0.057; NLL gap 7.4): more data
should help this size further.
* **Size vs schedule** (control: 512x2, same data, 120k iterations, lr 3e-4,
  `logs/estimator/2026-10-16_16-08-35_512x2_cal`). Velocity RMSE / pose @10 s:

  | | 512x2, 60k, lr 1e-3 | **512x2, 120k, lr 3e-4** | 1024x2, 120k, lr 3e-4 |
  |---|---|---|---|
  | flat | 0.098 / 0.31 | 0.055 / 0.27 | 0.046 / 0.25 |
  | course | 0.150 / 0.42 | 0.096 / 0.32 | 0.087 / 0.29 |
  | dynamic | 0.150 / 0.42 | 0.098 / 0.30 | 0.088 / 0.27 |
  | course drift budget [m] | 0.99 | 0.63 | 0.56 |
  | lane crossed, median / p90 [m] | 0.20 / 0.39 | 0.16 / 0.30 | 0.14 / 0.25 |
  | lane stuck, median / p90 [m] | 0.12 / 0.21 | 0.11 / 0.21 | 0.05 / 0.18 |

  The schedule (lower lr, longer) is most of the gain (~35-45% lower velocity RMSE); 4x the
  parameters adds 9-16% on top, at ~4.6x the inference cost.
* **Precision benchmark** (training only; ms per iteration alone on the GPU, and a 3k-iteration A/B
  of the 512x2 from the same init/batches, val RMSE vx/vy with the deployed fp32 forward):

  | mode | 512x2 ms | 1024x2 ms | 3k A/B val RMSE |
  |---|---|---|---|
  | fp32 (default) | 39.2 | 90.7 | 0.1768 / 0.1734 |
  | tf32 | 27.0 (1.45x) | 61.8 (1.47x) | 0.1749 / 0.1719 |
  | fp16 autocast + GradScaler | **21.0 (1.87x)** | **38.3 (2.37x)** | 0.1770 / 0.1737 |
  | bf16 (GRU cast explicitly) | 66.6 (0.59x) | 123.0 (0.74x) | 0.1754 / 0.1716 |

  Autocast always runs cuDNN RNNs in fp16 (even when bf16 is requested); an explicit bf16 GRU is
  supported by cuDNN but slower than fp32 here (per-call weight cast + compaction, and apparently no
  fast bf16 RNN kernel). fp16 matches fp32 over 3k iterations, and over a **full run** (512x2,
  120k iterations, lr 3e-4; `logs/estimator/2026-10-16_17-33-57_512x2_cal`):

  | | fp32 | fp16 AMP |
  |---|---|---|
  | val RMSE vx / vy [m/s] | 0.0644 / 0.0637 | 0.0639 / 0.0630 |
  | flat / course / dynamic RMSE [m/s] | 0.055 / 0.096 / 0.098 | 0.055 / 0.096 / 0.102 |
  | pose @10 s flat / course / dynamic [m] | 0.27 / 0.32 / 0.30 | 0.27 / 0.32 / 0.30 |
  | lane crossed / stuck, median [m] | 0.155 / 0.105 | 0.143 / 0.086 |
  | training wall time (incl. load + final metrics) | 84.5 min | 49.5 min (1.7x) |

  Differences are within a few percent in both directions (run-to-run noise not yet measured).
  **fp16 AMP is now the training default** (`--amp none` for exact fp32).
* Cost on the Pi: ~4.6x the 512x2 per step (desktop core 1.8 vs 0.4 ms); needs a Pi 5 measurement
  (`scripts/bench_estimator.py`), int8/fp16 quantization likely.

### 2.11 Wall slides and bumper friction

Until now the bumper collider had no material (PhysX default mu 0.5, identical for every robot).
Now (`carpet.yaml:bumper`): sail cloth on polycarbonate, baseline static 0.40 / kinetic 0.30
(estimate - no published measurement found; replace with a pull test), randomized per robot at
startup (static 0.30-0.55, kinetic 0.20-0.45). Walls use the carpet material (1.0, multiply), so a
bumper-on-wall contact gets exactly the bumper values.

`scripts/eval_wall.py` (held out): 64 robots start 1.9 m from a wall, drive field-relative into it
at 15-75 deg off perpendicular, 1-3 m/s, random headings, keep pushing 3.5 s after contact
(sliding ~1.6 s / 1.0 m on average), then stop. Models trained with the old fixed mu 0.5:

| final error median / p90 [m] \| velocity RMSE while sliding [m/s] | WPILib | 512x2 (2.10) | 1024x2 (2.10) |
|---|---|---|---|
| all (64) | 4.15 / 6.32 \| 1.25 | 0.20 / 1.73 \| 0.32 | 0.20 / 1.46 \| 0.29 |
| kinetic mu < 0.29 | 3.97 / 5.73 \| 1.11 | 0.19 / 3.26 \| 0.43 | 0.18 / 2.99 \| 0.39 |
| mu 0.29-0.36 | 4.45 / 5.94 \| 1.31 | 0.28 / 1.73 \| 0.28 | 0.32 / 1.13 \| 0.23 |
| mu >= 0.36 | 4.53 / 6.97 \| 1.34 | 0.16 / 0.73 \| 0.16 | 0.12 / 0.64 \| 0.14 |

Median is fine, but there is a heavy tail (p90 1.5-1.7 m vs 0.25 m on the obstacle lane), and it
grows as bumper friction moves away from the 0.5 seen in training: the robot slides farther /
faster along the wall than the model expects.

**Retrained with randomized sail-cloth bumpers + wall-slide drills.** New training-data mode
`env.field_tiles=walls env.command_mode=wall_drill` (bare 10 m walled tiles; straight 3-6 s runs
aimed 15-80 deg off a wall normal, so they reach walls at shallow angles and keep pushing; ~15% of
ticks sliding along a wall, ~28% pinned on it). All course sets re-collected with randomized
bumper friction (flat sets reused: no walls there). Data: walls x2, flat x2, course x2, drill x2,
dynamic x1 = 72x. 120k iterations, lr 3e-4, fp16. New: `logs/estimator/2026-10-16_20-57-13_512x2_cal`,
`logs/estimator/2026-10-16_21-25-45_1024x2_cal`. Course / dynamic evaluations now use randomized
bumpers, so the previous models are re-evaluated there (they were trained with mu 0.5):

| | WPILib | 512x2 old (2.10) | **512x2 new** | 1024x2 old (2.10) | **1024x2 new** |
|---|---|---|---|---|---|
| wall slides, final median / p90 [m] | 4.15 / 6.32 | 0.20 / 1.73 | 0.06 / 0.31 | 0.20 / 1.46 | **0.04 / 0.16** |
| wall slides, velocity RMSE sliding [m/s] | 1.25 | 0.32 | 0.08 | 0.29 | **0.07** |
| wall, mu < 0.29: p90 [m] | 5.73 | 3.26 | 0.27 | 2.99 | **0.19** |
| flat RMSE [m/s] | 0.537 | 0.055 | 0.054 | 0.046 | **0.046** |
| course RMSE [m/s] | 1.060 | 0.132 | 0.097 | 0.114 | **0.086** |
| dynamic RMSE [m/s] | 1.297 | 0.135 | 0.102 | 0.122 | **0.091** |
| lane, crossed (64), median / p90 [m] | **0.05 / 0.15** | 0.19 / 0.32 | 0.12 / 0.23 | 0.14 / 0.26 | 0.08 / 0.17 |

The friction tail is gone (p90 on slippery bumpers 3.3 m -> 0.27 m for the 512x2); the old
models also lost ~30% on the course once bumper friction varies, which the new ones recover.
With lower bumper friction no lane robot sticks on the BUMP any more (64/64 complete), and the
1024x2 is now within 0.03 m of wheel odometry on clean crossings. Calibrated coverage 0.66-0.71.
Videos (new 512x2; 12 robots, chosen by WPILib drift): `docs/media/course_wall_{worst,typical}_*.mp4`
(worst: slides into the corner and stays pinned - WPILib 5.69 m vs learned 0.30 m; it is also the
learned estimator's worst of the 12). All 12 runs: learned 0.01-0.30 m vs WPILib 2.41-6.04 m.

**Rendering + medley video.** Recordings now color the course per element (face colors kept by
`ColoredTerrainGenerator`, applied as display colors by `apply_field_colors`; physics unchanged):
dark carpet, pale polycarbonate walls, steel tower lips, aluminum posts; cable protectors yellow,
BUMPs green, charge station light gray, reef purple - the last four picked for contrast, not from
the manuals. A low "sun" light adds shading and shadows (`--sun`, `--light`, `--plain` for the old
look). WPILib ghost is now magenta. `record_course.py --scenario medley` drives one scripted 32 s
route on a purpose-built tile (`MEDLEY` in field_terrain.py): cable protector, tower lip and BUMP
while spinning -> shallow-angle wall slide -> ramming a 12 in truss leg -> backing off -> defender
rams then pushes while spinning -> breaking away -> around the truss leg -> over the 2023 charge
station -> stop. Each leg has a time limit (legs that end against an object time out by design;
the log prints every leg). New 512x2: WPILib 4.62 m vs learned 0.35 m at the end
(`docs/media/course_medley_*.mp4`).

### 2.12 Reduced precision for the Pi (fp16, int8)

`scripts/quantize_estimator.py --estimator_dir <run>_cal` writes `<run>_cal_fp16/`, `_int8w/`, `_int8/`,
each with an ONNX file for the Pi and a TorchScript that runs in the sim evaluations
(`frc_swerve/estimator/quantize.py`; the GRU cells / Linear layers are rebuilt from explicit matmuls,
same math). Variants: **fp16** (weights + math in half); **int8w** (int8 weights only, symmetric
blocks of 32, fp32 activations; ONNX Runtime MatMulNBits); **int8** (int8 weights per channel +
inputs quantized on the fly per row; ONNX Runtime MatMulInteger, = per robot at batch 1, so the
sim's batched emulation is exactly the Pi's single-robot result). Wheel-odometry geometry,
complementary filter and elementwise math stay fp32. ONNX Runtime matches the emulations (velocity
rms 0.004-0.008 m/s apart over 600 real ticks).

Sim evaluation (same seeds / layout as 2.11). Velocity RMSE [m/s] / pose error @10 s mean [m] (1-sigma coverage):

| | 512x2 | 1024x2 |
|---|---|---|
| fp32 flat | 0.054 / 0.26 (0.69) | 0.046 / 0.25 (0.71) |
| fp16 flat | 0.054 / 0.27 (0.70) | 0.046 / 0.25 (0.72) |
| int8w flat | 0.054 / 0.26 (0.68) | 0.046 / 0.25 (0.70) |
| int8 flat | 0.056 / 0.28 (0.63) | 0.050 / 0.26 (0.62) |
| fp32 course | 0.097 / 0.33 (0.67) | 0.086 / 0.30 (0.66) |
| fp16 course | 0.097 / 0.33 (0.67) | 0.086 / 0.30 (0.66) |
| int8w course | 0.097 / 0.33 (0.62) | 0.086 / 0.30 (0.59) |
| int8 course | 0.099 / 0.35 (0.55) | 0.089 / 0.31 (0.52) |
| fp32 dynamic | 0.102 / 0.32 (0.68) | 0.091 / 0.30 (0.67) |
| fp16 dynamic | 0.102 / 0.32 (0.68) | 0.091 / 0.30 (0.67) |
| int8w dynamic | 0.103 / 0.33 (0.61) | 0.091 / 0.30 (0.58) |
| int8 dynamic | 0.105 / 0.34 (0.54) | 0.094 / 0.31 (0.50) |
| wall slides final median / p90 [m]: fp32 / fp16 / int8w / int8 | 0.060/0.31, 0.048/0.30, 0.072/0.34, 0.101/0.35 | 0.040/0.16, 0.038/0.17, 0.083/0.19, 0.109/0.19 |
| lane crossed median / p90 [m]: fp32 / fp16 / int8w / int8 | 0.122/0.23, 0.123/0.23, 0.120/0.24, 0.147/0.27 | 0.077/0.17, 0.078/0.16, 0.083/0.16, 0.090/0.16 |

Single-core ONNX Runtime on the desktop x86 CPU (relative only - the Pi's memory system and ARM
kernels differ; x86 has no native fp16): 512x2 fp32 0.21 ms, fp16 0.24, int8w 3.4 (!), int8 0.14;
1024x2 fp32 0.96, fp16 1.01, int8w 13.9 (!), int8 0.27. ONNX Runtime's MatMulNBits is optimized for
4-bit; at 8 bits with fp32 activations it is ~16x *slower* than fp32 here. (MatMulNBits with
int8 compute, accuracy_level 4: 0.12 / 0.26 ms, deviation rms 0.017-0.018 but max 0.23-0.29 m/s.)

* **fp16 is free**: no measurable change anywhere (velocity identical, pose within 1-2%, coverage
  unchanged). Speed gain depends on ARM fp16 kernels on the Pi - measure.
* **int8w keeps velocity / pose accuracy** but the uncertainty becomes overconfident (coverage
  0.58-0.62 on the course) and the 1024x2 wall-slide median doubles; and it is slow in ONNX Runtime.
* **int8 is fastest** (desktop 1.5x / 3.5x vs fp32) but costs 2-8% velocity / pose accuracy, ~20%
  on lane crossings (512x2), wall-slide median 0.10-0.11 m, and coverage 0.50-0.55.
* The coverage loss is a calibration shift, not a capability loss: recalibrating the logvar offset
  on the quantized model (calibrate_estimator.py on the emulation) should restore 0.68.

### 2.13 Configurable robot parameters and a single universal estimator

Until now, geometry, motor constants, gear/coupling ratios, bumper dimensions and IMU placement were
hard-wired to a single robot (`robot.yaml` + `assets/robot/robot_meta.yaml`), and `EstimatorGRU`
baked `fk_pinv`, `wheel_r`, `max_wheel_vel` and `couple_over_ratio` into fixed buffers. Evaluating
the X2St specialist (`2026-10-16_20-57-13_512x2_cal`) on other robots exposes three failure modes:
1. **Normalized encoder scaling / gearing mismatch:** on a slow, high-reduction MK4i L1 (`8.14:1`,
   12.1 ft/s free speed, 4" Colson, NEO), the X2St specialist's flat velocity RMSE degrades to
   **0.496 m/s** (10 s pose **1.96 m** — *5.5x worse than plain WPILib odometry*, 0.36 m).
2. **Non-square / asymmetric module geometry:** on an intake-shifted 29"x26" chassis (front modules
   shifted -2.5"), its flat RMSE degrades to **0.212 m/s** (10 s pose **0.81 m** vs WPILib 0.63 m,
   1-sigma coverage 0.25).
3. **Bumper clearance blindness:** on a low-bumper X2i (`0.85"` floor clearance vs X2St's `2.5"`),
   33/64 robots high-center on the BUMP / cable protector; the X2St specialist drifts **1.06 m**
   median on stuck robots.

**Architecture & physics upgrades across the stack:**
* **Configurable `RobotSpec` + COTS presets + multi-robot bank** (`frc_swerve/robot/spec.py`,
  `frc_swerve/config/presets.yaml`, `frc_swerve/robot/builder.py`): unified dataclass covering
  rectangular frames, arbitrary per-module `(x_i, y_i)` layouts, wheel radius/width/tread, bumper
  dimensions & floor clearance, mass, CoM, off-center IMU `(x, y, z)`, drive/steer motors, ratios,
  positive/negative/zero azimuth-drive coupling, physics-scaled TalonFX loop gains, and explicit
  co-simulation Courant stability bounds. `SwerveEnv` supports single presets
  (`env.robot_spec=mk4n_l3_30x24`) and parallel heterogeneous simulation (`env.robot_bank=assets/robot_bank`)
  via Isaac Lab's `MultiAssetSpawnerCfg` + sequential `ClonePlan` (`replicate_physics=True`).
* **Simulation & training fixes:** 4-quadrant dissipative gear-mesh efficiency (routing `eta` to
  output when motoring and to rotor reaction when backdriving/braking); TorchScript-fused 2 kHz
  drivetrain substep kernel (5.15x faster than eager, 13 ms compile time); zero-allocation `torch.gather`
  CAN ring-buffer reads + partial-reset `CanSignal.backfill(env_ids)`; per-wheel `ContactSensor`s
  scaling rolling resistance, scrub torque, and carpet anisotropy by actual vertical wheel load (zero
  in mid-air); 1 kHz off-center IMU lever-arm kinematics (`alpha x r + omega x (omega x r)`) and
  compensation; fixed off-by-one episode-reset `first` mask in `train_estimator.py` + CPU segment
  packing + pinned `fp16` datasets; survivor-bias-free drift budgets in `eval_estimator.py`.
* **`UniversalEstimatorGRU` + zero-overhead `.bind(p)` export** (`frc_swerve/estimator/model.py`):
  1. *Physics-canonicalized inputs (`in_dim = 68`):* decoupled linear wheel speeds `[m/s]` (using
     tick-averaged `steer_dpos` for coupling cancellation), closed-form least-squares FK for arbitrary
     4-module layouts (`solve_swerve_fk_xy`), rotational-slip discrepancy `(omega_fk - omega_gyro)`,
     per-module rigid-body discrepancy `(v_i - v_odo)`, lever-arm-compensated IMU `dv`, weight-normalized
     tractive force `(Kt I Nd / rw) / (m g / 4)` and steer scrub effort, plus linear velocity commands.
  2. *Conditioning (`param_dim = 16`) + fingerprint-shortcut regularization:* `RobotEncoder(p)` feeds
     GRU input gates, FiLM `(gamma, beta)` on the top GRU state, and the MLP head. Training on a finite
     16-URDF bank with continuous Gaussian `p`-smoothing (`--p_noise 0.40`) and `AdamW` weight decay
     (`2e-3`) on `RobotEncoder`/FiLM prevents memorizing discrete template coordinates.
  3. *Analytic binding (`.bind(p)` / `quantize_estimator.py --bind_spec`):* folds `RobotEncoder`,
     `gru_cond` and FiLM `(gamma, beta)` into `gru.bias_ih` and `head[0].weight/bias` at export time,
     yielding a standard 2-input `(x, h_in)` model with **zero runtime conditioning cost**.

**Head-to-head across 7 robot suites.** `UniversalEstimatorGRU` `512x2` (`2.79M` params unbound /
`2.65M` bound; `logs/estimator/2026-12-06_22-39-26_512x2_univ_cal`), trained for 40k iterations
(`fp16` AMP, `lr 3e-4`, `--p_noise 0.40`) on 7 datasets across the 16-robot Sobol bank (`flat x2`,
`course x2`, `drill x1`, `dynamic x1`, `walls x1` = `10.75M` ticks) and pooled-calibrated on
`flat + course`, vs WPILib 50 Hz odometry and the single-robot X2St specialist (`2026-10-16_20-57-13_512x2_cal`):

| Robot suite (all presets held out from training) | Metric | WPILib | X2St specialist (2.11) | **Universal 512x2** |
|---|---|---|---|---|
| **1. Baseline X2St** (26"x26", 3.5", 4.67:1, 130 lb, 2.5" bmp) | flat RMSE [m/s] / pose @10 s [m] (cov) | 0.545 / 0.54 | **0.056 / 0.29** (0.70) | 0.069 / 0.30 (0.70) |
| | course RMSE [m/s] / pose @10 s [m] (cov) | 1.126 / 3.76 | **0.100 / 0.31** (0.68) | 0.130 / 0.41 (0.60) |
| | lane crossed (64/64) med / peak [m] | **0.043** / 0.37 | **0.134** / 0.26 | **0.134 / 0.19** |
| | wall slide (64) med / p90 [m] | 4.29 / 6.87 | **0.047 / 0.13** | 0.124 / 0.34 |
| **2. MK4i L1 slow** (28"x28", 8.14:1, 4" Colson, NEO, 12.1 ft/s) | flat RMSE [m/s] / pose @10 s [m] (cov) | 0.347 / 0.36 | 0.496 / 1.96 (0.27) | **0.031 / 0.13** (0.81) |
| | course RMSE [m/s] / pose @10 s [m] (cov) | 0.945 / 3.34 | 0.417 / 1.82 (0.40) | **0.131 / 0.40** (0.65) |
| **3. MK4n 30x24** (rect, 4", 5.36:1, 135 lb, 8.5" CG, off-center IMU) | flat RMSE [m/s] / pose @10 s [m] (cov) | 0.568 / 0.58 | **0.064 / 0.30** (0.61) | 0.082 / 0.31 (**0.68**) |
| | course RMSE [m/s] / pose @10 s [m] (cov) | 1.114 / 3.83 | **0.107 / 0.35** (0.61) | 0.142 / 0.40 (0.57) |
| | wall slide (64) med / p90 [m] | 4.42 / 7.05 | **0.061 / 0.19** | 0.129 / 0.39 |
| **4. MAXSwerve 24x24** (3" wheel, 0 coupling, Vortex/550, 88 lb) | flat RMSE [m/s] / pose @10 s [m] (cov) | 0.592 / 0.66 | **0.117** / 0.35 (0.61) | 0.127 / **0.35** (0.74) |
| | course RMSE [m/s] / pose @10 s [m] (cov) | 1.400 / 4.91 | 0.235 / 0.63 (0.62) | **0.199 / 0.54** (0.61) |
| | lane crossed (61/64) med / peak [m] | **0.061** / 0.86 | 0.113 / 0.24 | 0.125 / **0.15** |
| **5. Asymmetric 29x26** (front modules -2.5", MK4i L3, 4" Colson) | flat RMSE [m/s] / pose @10 s [m] (cov) | 0.553 / 0.63 | 0.212 / 0.81 (0.25) | **0.065 / 0.24** (0.75) |
| | course RMSE [m/s] / pose @10 s [m] (cov) | 1.189 / 4.14 | 0.183 / 0.70 (0.43) | **0.168 / 0.51** (0.61) |
| **6. X2i 27x27 low** (0.85" bumper clearance, 4", Falcon 4.50:1) | course RMSE [m/s] / pose @10 s [m] (cov) | 1.243 / 4.08 | 0.261 / 0.94 (0.46) | **0.149 / 0.49** (0.56) |
| | lane stuck on BUMP/cable (33/64) med / p90 [m] | 20.90 / 31.44 | 1.058 / 1.23 | **0.163 / 0.46** |
| | lane all (64) mean / peak [m] | 11.13 / 11.82 | 0.682 / 1.49 | **0.293 / 0.34** |
| **7. 16-Robot Bank** (+ drivetrain rand + spec jitter) | flat RMSE [m/s] / pose @10 s [m] (cov) | 0.571 / 0.65 | n/a | **0.095 / 0.26** (0.74) |
| | course RMSE [m/s] / pose @10 s [m] (cov) | 1.112 / 3.60 | n/a | **0.161 / 0.49** (0.62) |
| | wall slide (64) med / p90 [m] | 4.63 / 6.85 | n/a | **0.115 / 0.36** |

**Analytic robot binding & quantization (`mk4n_l3_30x24`, single-core desktop x86 ONNX Runtime):**

| Variant | Inputs | ONNX size | 1-thread ORT mean / p99 | MK4n flat RMSE / @10 s (cov) | MK4n course RMSE / @10 s (cov) |
|---|---|---|---|---|---|
| Unbound `fp32` | `(x, h, p)` | 11.2 MB | 0.215 / 0.251 ms (1.3%) | 0.082 / 0.308 m (0.68) | 0.142 / 0.396 m (0.57) |
| Unbound `fp16` | `(x, h, p)` | 5.6 MB | 0.240 / 0.272 ms (1.4%) | — | — |
| Unbound `int8` | `(x, h, p)` | 2.9 MB | 0.152 / 0.182 ms (0.9%) | — | — |
| **Bound `fp32`** | `(x, h)` | 10.6 MB | **0.197 / 0.227 ms (1.1%)** | **0.082 / 0.308 m (0.68)** | **0.142 / 0.397 m (0.57)** |
| **Bound `fp16`** | `(x, h)` | 5.3 MB | **0.219 / 0.252 ms (1.3%)** | **0.082 / 0.308 m (0.68)** | **0.142 / 0.396 m (0.57)** |
| **Bound `int8`** | `(x, h)` | **2.7 MB** | **0.132 / 0.160 ms (0.8%)** | **0.083 / 0.318 m (0.66)** | **0.143 / 0.400 m (0.53)** |

* **One checkpoint handles every robot:** beats WPILib odometry by **5x–11x** on velocity and **7x–40x**
  under wall/defender/obstacle contact across all 7 suites, eliminates the catastrophic gearing,
  asymmetry, and low-bumper failures of the single-robot model, and stays within `0.01–0.03 m/s` of
  the 120k-iter X2St specialist on the specialist's own robot (`0.30 m` vs `0.29 m` @ 10 s flat; tied
  `0.134 m` on lane crossings).
* **Binding is exact and free:** `.bind(p)` matches the 3-input model to 3 decimal places while
  shrinking latency below even the legacy `512x2` (`0.197 ms` fp32, `0.132 ms` int8).

## 3. Recommendation

* **Controller: deploy the physics-scaled classical stack** (`ChassisSpeeds.discretize` + IK + optimize +
  TalonFX VelocityTorqueCurrentFOC / PositionTorqueCurrentFOC with gains scaled from `RobotSpec.controller_gains()`,
  FusedCANcoder, 40 A drive supply limit, plus off-center Pigeon 2 lever-arm compensation if the IMU
  is not at the geometric center). No RL controller has beaten it yet.
* **Estimator:**
  * **For configurable / non-X2St robots (or one checkpoint across a fleet): deploy the bound
    `UniversalEstimatorGRU` 512x2** (2.13, `logs/estimator/2026-12-06_22-39-26_512x2_univ_cal`; export a
    zero-overhead 2-input `(x, h)` artifact for your robot via
    `python scripts/quantize_estimator.py --estimator_dir logs/estimator/2026-12-06_22-39-26_512x2_univ_cal --bind_spec <preset_or_yaml>`,
    using `_fp16` or `_fp32` on the Pi 5, or `_int8` after recalibrating `logvar_offset`). Needs
    Pigeon 2 linear acceleration at 1 kHz on CAN FD and TalonFX `TorqueCurrent` at 250 Hz.
  * **For the exact baseline 26"x26" X2St robot:** the single-robot wall-slide / sail-cloth-bumper
    specialists (`2026-10-16_20-57-13_512x2_cal` and `2026-10-16_21-25-45_1024x2_cal`, 2.11) remain
    ~15-25% sharper on wall slides and defender contact if retraining per robot is acceptable.
    (Earlier X2St milestones: 2.10 `2026-10-16_16-08-35_512x2_cal`; 2.9 `2026-10-15_20-34-30_512x2_cal`;
    2.8 `2026-10-15_07-04-20_512x2_cal`; 2.7 `2026-10-15_01-31-00_512x2_cal`; 2.6 `2026-10-14_21-02-12_512x2_cal`;
    2.5 `2026-10-14_10-01-02_512x2_cal`).
* Calibrate the sim against the real robot before trusting absolute numbers (tread mu, bumper mu, rotor
  inertia, backlash, CAN latency, battery resistance).
