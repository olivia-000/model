"""Isaac Sim control loop: HIMLoco locomotion policy + ViPlanner visual navigation, driving the
Go2 articulation at /World/go2 toward a world-space goal point, inside an already-running,
already-rendering Kit app (this is NOT a standalone SimulationApp script -- it's meant to be
awaited from another --exec script, e.g. open_scene.py, after the stage/dog/goal are set up).

Physics/observation timing is NOT an exact reproduction of the original Isaac Gym env's
sim_dt=0.005/decimation=4 (50Hz) control loop -- this drives control off the Kit app's own
render-tied update loop instead (since a live GUI process must let Kit own stepping, see
World.step()'s own docstring warning against manual render=True stepping in an extension/exec
context). Close enough for a live visual demo; not a numeric match to the training env.
"""

#目標點在 /home/itri/Desktop/viplanner2/sim_launch/scenes/open_scene_stair_usd.py 第 149~154 行的 waypoints 列表：

#      waypoints = [
#         (3.4, FLIGHT_LEN + 1.25, LANDING_Z + 0.35),        # 1. 平台 1      (3.4, 4.49, 2.69)
#         (2.2, -1.32, SECOND_FLOOR_Z + 0.35),               # 2. 2F 中間     (2.2, -1.32, 5.03)
#         (3.4, FLIGHT_LEN + 1.25, 3 * LANDING_Z + 0.35),    # 3. 平台 2      (3.4, 4.49, 7.37)
#         (2.2, -1.0, THIRD_FLOOR_Z + 0.35),                 # 4. 3F 中間     (2.2, -1.0, 9.71)
#      ]

# 每一點是 (x, y, z)，單位是公尺。狗會照順序一個一個走過去，最後一個就是最終目標，場景裡只有最終目標會畫出藍色的球。

# 要改的話請注意這幾點：

# 1. z 要設在「那層地板高度 + 0.35」，0.35 大約是狗站著時身體的高度。各層地板的 z：1F = 0、平台 1 = 2.34、2F =
#    4.68、平台 2 = 7.02、3F = 9.36。程式裡已經有對應的常數可以直接用，例如 SECOND_FLOOR_Z + 0.35。
# 2. 只想改最終目標，就改最後一行。前面幾個點是讓狗在平台和 2F 轉彎用的。如果最終目標改到 2F，就把第 3、4 行刪掉。
# 3. 各層可以走的範圍（x, y）：
#    - 1F：x 0~4.4，y -2~5.2。y < -2 和 x > 4.4 那兩側沒有牆也沒有地板，太靠近會掉出場景。
#    - 2F：x 0~4.4，y -2.6~0
#    - 3F：x 0~4.4，y -2~0。y = -2 那一側也沒有牆。
# 4. 目標點不要放在離樓梯 1.5 m 以內。控制程式會把它當成「樓梯口目標」，走法會不一樣。
# 5. 平台上的轉彎點 x 要放 3.4（樓梯正前方），不要放 2.2（平台中間）。放中間的話，狗會斜切過去，卡在欄杆末端。

# 改完要重新啟動 Isaac Sim 才會生效：

# cd ~/Desktop/viplanner2/sim_launch && ./run_stair_usd.sh

# 另外提醒兩件事：

# - 狗的出生點也在同一個檔案，第 39~40 行的 DOG_START_XY（位置）和 DOG_START_YAW_DEG（朝向）。
# - 現在正在收集訓練資料，用的是目前這組目標點。改檔案不會影響已經在跑的收集，但如果收集還沒結束，請不要另外啟動 Isaac
#   Sim。兩個 container 都叫 isaac-sim，名稱衝突，新的會啟動失敗。



import asyncio
import math
import sys
import time
from collections import deque

import numpy as np
import torch

CONTAINER_HOME = "/home/isaacsim"
VIPLANNER2_ROOT = f"{CONTAINER_HOME}/viplanner2"
# gait/locomotion policy weight -- sourced directly from the viplanner2 project, not borrowed
# from a separate HIMLoco checkout (the earlier layout kept the driver scripts under the Isaac
# Sim docker home and only reached into viplanner2 for this one file; everything driver-side now
# lives in viplanner2/isaac_sim_bridge instead, so this is a same-project reference, not a hop).
GAIT_POLICY_CKPT = f"{VIPLANNER2_ROOT}/0908/policy_0430_134538_6340.pt"
# Fine-tuned on this exact stairs scene (2026-09-11): 30 rollout episodes (21,732 samples) collected
# via viplanner_control.py's own collect_data_dir mode, cost map built from the scene's exact AABB
# geometry with wall-class collision cost patched from the shared default (2.0) to 20.0 per explicit
# request (walls -- and persons, tagged the same class here -- must never be an acceptable path).
# See training_data/{build_cloud,build_costmap,train_stairs}.py. Falls back to the original
# multi-scene checkpoint if the fine-tuned one isn't present (e.g. a fresh checkout without having
# run the training scripts yet).
# v2 (2026-09-15): re-fine-tuned from the original base checkpoint with two fixes the v1 run above
# never had -- TrajCost.robot_width set to Go2's real width (0.28m, was defaulting to ANYmal's
# 0.6m) so the training loss actually samples obstacle cost across the robot's true footprint, and
# both cost-map sigma_smooth values raised to 6.0 cells (~0.3m, matching Go2's own ~0.354m
# half-diagonal) so the wall clearance gradient the network learns from is sized for this robot
# instead of a generic default. Trained 80 epochs total (30 + a 50-epoch continuation), val loss
# 11.85 -> 8.86 -> 8.78, confirmed converged (last 4 epochs at the scheduler's lowest LR produced
# no further improvement). Kept (not deleted) per explicit user request, as a reference/fallback
# alongside the original base checkpoint.
# v3 (2026-09-16): retrained on data recollected AFTER fixing the exposed-stair-back-face-
# mislabeled-as-walkable bug in open_scene_stairs.py -- v2's entire pipeline (cloud.ply/aabbs.json/
# collected rollout episodes) predated that fix (captured 2026-09-11), so v2 never actually learned
# from the corrected semantics despite the live scene having it. Also fixed a real data-integrity
# bug found while rebuilding this: camera_extrinsic.txt is written append-only, so a killed/
# restarted collection run left stale rows misaligned against the (cleanly overwritten) depth/
# semantic files -- see viplanner_control.py's own collection-setup comment. Trained 60 epochs
# total (30 + a 30-epoch continuation), val loss 12.59 -> 10.48 -> 10.14, confirmed converged (last
# 9 epochs of the continuation produced no further improvement, a flatter plateau than v2 showed at
# the same decision point).
_FINETUNED_MODEL_DIR = f"{VIPLANNER2_ROOT}/training_data/models/plannernet_envstairs_scene_ep30_inputDepSem_costSem_optimSGD_stairs_finetune_v3"
import os as _os_check
# diagnostic toggle: VIPLANNER_USE_ORIGINAL_MODEL=1 forces the original multi-scene checkpoint even
# when the fine-tuned one is present -- for comparing reliability across many episodes without
# touching either checkpoint's files. Multi-episode testing (2026-09-11, against v1 of the
# fine-tune above) found the fine-tuned checkpoint completed 2/4 episodes cleanly but got
# completely stuck on waypoint 1 (13000+ steps, never even entering the stair corridor) the other
# 2/4 -- worth re-checking whether v2's robot_width/sigma_smooth fix changed that reliability
# picture before trusting it over the original checkpoint again.
_use_original = _os_check.environ.get("VIPLANNER_USE_ORIGINAL_MODEL") == "1"
VIPLANNER_MODEL_DIR = (
    f"{CONTAINER_HOME}/viplanner_ckpt" if _use_original
    else (_FINETUNED_MODEL_DIR if _os_check.path.isdir(_FINETUNED_MODEL_DIR) else f"{CONTAINER_HOME}/viplanner_ckpt")
)
# VIPLANNER_MODEL_NAME: a model directory name under training_data/models/ (e.g. the stair_usd_geo_v7
# run) to load instead of the default v3 -- for comparing checkpoints without editing this file
if _os_check.environ.get("VIPLANNER_MODEL_NAME"):
    VIPLANNER_MODEL_DIR = f"{VIPLANNER2_ROOT}/training_data/models/{_os_check.environ['VIPLANNER_MODEL_NAME']}"

if f"{VIPLANNER2_ROOT}/viplanner_core" not in sys.path:
    sys.path.insert(0, f"{VIPLANNER2_ROOT}/viplanner_core")

JOINT_NAMES = [
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
]
DEFAULT_ANGLES = np.array(
    [0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5], dtype=np.float32
)
KP, KD = 40.0, 1.0
ACTION_SCALE = 0.25

# Explicit user request ("好，先做腿部里程計"): Go2's own real, fixed mechanical dimensions, read
# directly from its URDF (/home/itri/fire_dog/go2_new/go2.urdf) -- a real deployment hard-codes
# these exact same numbers too (they're the robot's physical geometry, not simulator-privileged
# state), used below for forward-kinematics-based leg odometry instead of base_pos[2].
_LEG_HIP_ORIGIN = {  # hip joint's own origin, in body frame (xyz, meters)
    "FL": np.array([0.1934, 0.0465, 0.0], dtype=np.float32),
    "FR": np.array([0.1934, -0.0465, 0.0], dtype=np.float32),
    "RL": np.array([-0.1934, 0.0465, 0.0], dtype=np.float32),
    "RR": np.array([-0.1934, -0.0465, 0.0], dtype=np.float32),
}
_LEG_THIGH_Y_SIGN = {"FL": 1.0, "FR": -1.0, "RL": 1.0, "RR": -1.0}  # hip-to-thigh offset direction
_LEG_THIGH_OFFSET = 0.0955  # hip-to-thigh joint offset magnitude, meters
_LEG_LINK_LENGTH = 0.213  # thigh length == calf length for this robot, meters
_LEG_ORDER = ["FL", "FR", "RL", "RR"]  # matches JOINT_NAMES' own leg grouping order


def go2_foot_positions_body_frame(dof_pos):
    """Explicit user request: standard forward kinematics for a Unitree-style leg (hip rotates
    about the leg's own local +X / ab-ad, thigh and calf about local +Y / pitch -- confirmed from
    the URDF's own <axis> tags, not assumed), building the chain as explicit rotation matrices
    rather than a memorized closed-form formula to avoid a sign-convention mistake. dof_pos: (12,)
    in JOINT_NAMES order. Returns (4,3) foot positions in BODY frame, ordered per _LEG_ORDER --
    exactly what a real robot computes from its own joint encoders + known link lengths, no
    simulator-privileged world pose involved anywhere in this function."""
    def _rot_x(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)

    def _rot_y(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)

    feet = np.zeros((4, 3), dtype=np.float32)
    for i, leg in enumerate(_LEG_ORDER):
        q_hip, q_thigh, q_calf = dof_pos[i * 3], dof_pos[i * 3 + 1], dof_pos[i * 3 + 2]
        p_calf_to_foot = np.array([0.0, 0.0, -_LEG_LINK_LENGTH], dtype=np.float32)
        p_thigh_to_calf = np.array([0.0, 0.0, -_LEG_LINK_LENGTH], dtype=np.float32) + _rot_y(q_calf) @ p_calf_to_foot
        p_hip_to_thigh = (
            np.array([0.0, _LEG_THIGH_Y_SIGN[leg] * _LEG_THIGH_OFFSET, 0.0], dtype=np.float32)
            + _rot_y(q_thigh) @ p_thigh_to_calf
        )
        feet[i] = _LEG_HIP_ORIGIN[leg] + _rot_x(q_hip) @ p_hip_to_thigh
    return feet

LIN_VEL_SCALE, ANG_VEL_SCALE, DOF_VEL_SCALE = 2.0, 0.25, 0.05
COMMANDS_SCALE = np.array([LIN_VEL_SCALE, LIN_VEL_SCALE, ANG_VEL_SCALE], dtype=np.float32)
OBS_HISTORY_LEN = 6

# RViz visualization is intentionally throttled to keep the control loop responsive while still
# showing the depth/RGB/segmentation + route/point cloud views the user wants. The control loop
# typically replans every 8 steps; publishing each replan tick is much heavier than the actual
# navigation compute and leads to visible lag in RViz when the route + point cloud are enabled.
RVIZ_PUB_EVERY_N_STEPS = 3

REPLAN_EVERY_N_STEPS = 8  # history (all per explicit user request): 5 -> 8 -> 4 -> 5 -> 4 -> back
# to 8. 8/8 (this setting, paired with COMMAND_HOLD_STEPS below) is the best-tested combination so
# far -- 6/7 success over a real multi-episode run, no FPS concerns (~53fps). Camera capture +
# semantic classify + ViPlanner inference is the single most expensive block each cycle; less
# frequent replanning is the highest-leverage knob for overall smoothness if a faster value is
# tried again later.
# 100 (~1.6s of holding the same heading) was tuned for the wide-open lab scene; in the stairs
# scene's narrow corridors (walls close on both sides), holding a heading that long at the higher
# MIN_VX_SCALE speed runs it straight into a wall before the next correction ever happens. Down
# to 20 (~0.33s) so it re-aims far more often -- steering reactivity, not speed, is what actually
# keeps it off the walls in a tight corridor.
# History (all per explicit user request): 20 -> 5 -> 10 -> 8 -> 5 -> 4 -> back to 8. Originally, a
# 20-step hold against REPLAN_EVERY_N_STEPS=8 meant the drawn path could visibly update up to 2.5x
# before the robot's actual command caught up to it -- watching the viewport, the plan visibly
# changed well before the dog reacted. Kept equal to REPLAN_EVERY_N_STEPS at every value tried
# since, so every replan tick immediately updates the command with no mismatch between the two
# cadences. 8/8 (this setting) is the best-tested combination so far -- 6/7 success over a real
# multi-episode run. Paired with a faster HEADING_SMOOTH_RATE below (still smoothed, not instant,
# to keep the noisy per-replan raw heading from directly jerking the gait).
COMMAND_HOLD_STEPS = 8
LOOKAHEAD_IDX = 15
MAX_SPEED = 0.6
# was 2.0 -- combined with noisy per-replan heading readings (confirmed via diagnostics: the same
# stretch of corridor could read -41 -> +126 -> +98 degrees across consecutive replans), this
# translated every small wobble in the raw heading estimate into a big, visible turn -- looked like
# the dog "kept looking left and right" while otherwise walking a reasonable average path. Lower
# gain = same noise produces a gentler turn command.
YAW_GAIN = 1.2
MAX_YAW_RATE = 0.9
YAW_DEADZONE_RAD = math.radians(15.0)
FEAR_THRESHOLD = 0.5
REACH_THRESHOLD = 0.5

CAMERA_RES = (256, 144)  # W, H -- was (320, 180), lowered again for smoothness. Captured smaller
# than the ViPlanner model's own img_input_size
# (360x640) on purpose: VIPlannerAlgo._resize() bilinear-upsamples to the model's expected size
# internally, and capturing+classifying 1/4 the pixels each replan step removes the periodic
# stutter that came from running semantic AABB classification over the full 640x360 image on
# every replan (every REPLAN_EVERY_N_STEPS physics steps).
CAMERA_HFOV_DEG = 87.0
# Explicit user request (2026-10-02, option "B"): the camera never set a clipping range, so it
# rendered with Isaac Sim's default 1.0m near plane -- everything closer than 1m came back pinned at
# ~1.0m (confirmed with a controlled flat-floor render), i.e. a 1m blind zone in front of the dog.
# 0.2m is close to a real RealSense-class depth camera's minimum range. Data collected before this
# (v3/v5/v6 training sets) was rendered with the 1.0m near plane.
CAMERA_NEAR_CLIP = 0.2
# geometric_semantic_v2: depth at/below this is invalid. Just above CAMERA_NEAR_CLIP: with the camera at
# the URDF front_camera mount (head front) nothing of the robot is in view, and 0.2-0.35m returns are
# real terrain -- the next tread right in front while climbing (0.35 here, needed for the old behind-
# the-head mount, blanked those out: 35% of frames had >20% of pixels below 0.35m).
GEO_V2_MIN_RANGE = 0.21
GHOST_BASE_HEIGHT = 0.30  # m, VIPLANNER_GHOST base height above the ground (Go2 standing, as measured)
GO2_FOOT_RADIUS = 0.022  # m, FK gives the foot sphere's center; the sole is this much lower
# Explicit user request (2026-10-02): moved to the Go2 URDF's own front_camera_joint origin
# (0908/go2.urdf: xyz 0.32715 -0.00003 0.04297 from base), keeping the 8.6 deg downward tilt.
# The old (0.15, 0, 0.15) mount sat BEHIND the head: once CAMERA_NEAR_CLIP dropped to 0.2m the
# head itself filled the bottom of the depth image at ~0.3m (9% of frames >40% occluded). Data /
# models from before this (v3..v6_cont) used the old mount.
CAMERA_LOCAL_POS = np.array([0.32715, 0.0, 0.04297], dtype=np.float32)
CHASE_DIST = 1.0  # meters behind the dog, third-person viewport follow camera -- was 1.8, closer per request
CHASE_HEIGHT = 0.55  # meters above the dog's base -- was 0.9, scaled down with CHASE_DIST
_HALF_TILT = 0.075  # CAMERA_TILT/2
CAMERA_LOCAL_QUAT_WXYZ = np.array([math.cos(_HALF_TILT), 0.0, math.sin(_HALF_TILT), 0.0], dtype=np.float32)

# --- robot profile -------------------------------------------------------------------------------
# VIPLANNER_ROBOT selects the body + gait policy. Everything above is the Go2 profile (the default,
# so every existing scene script is unchanged). Explicit user request (2026-10-13): "leo", from the
# user's own files in viplanner2/1013 -- leo_description.urdf (converted to USD by
# training_data/tools/urdf_to_usd.py), policy_3800.pt and its env_config.json:
#   - same HIMLoco layout as Go2: 45x6 = 270 obs (commands, ang vel, gravity, dof pos, dof vel,
#     actions), 12 actions, dof order FL, FR, RL, RR x (hip, thigh, calf) -- per the leo deployment
#     config (rl_sar policy/leo/himloco/config.yaml), so JOINT_NAMES is shared
#   - control.stiffness 970, damping 26.2162, action_scale 0.25 with hip_reduction 0.5 on the hip
#     joints, default_joint_angles as below (right-side thigh/calf axes are mirrored in this URDF)
#   - rewards.base_height_target 0.58 m
ROBOT = _os_check.environ.get("VIPLANNER_ROBOT") or "go2"
# VIPLANNER_GUIDANCE (explicit user request, 2026-10-13): how much of the stairs guidance steers.
# In Stair.usdc seeking_stairs is True for the whole run, so with "full" the heading never comes
# from ViPlanner's own path and swapping models changes almost nothing -- these modes exist t
# evaluate the model itself.
#   full          (default) unchanged: stairs sub-goal + heading straight at that sub-goal
#   planner_steer ViPlanner is still GIVEN the stairs sub-goal, but the heading is its own path's
#   off           no sub-goal either: ViPlanner gets the real goal and steers by its own path
#   hybrid        (user request 2026-11-03) planner_steer on flat ground -- ViPlanner's own path keeps it on
#                 a walkway -- and full on the stairs and within 1.5 m of the stairs sub-goal: with
#                 planner_steer it circled at the foot of the unrailed U-scene flight and slid off its sides
# Wall repulsion, virtual edge strips, centerline assist, fear slowdown and the stall watchdog
# stay on in every mode.
GUIDANCE = _os_check.environ.get("VIPLANNER_GUIDANCE") or "full"
# "perception" (2026-10-14): the stairs sub-goal comes from stair_perception.py -- the semantic image's
# stairs pixels + depth -- instead of the scene's aabbs; steering goes to that sub-goal as in "full".
# Still read from aabbs in this mode: wall / edge repulsion and the stall watchdog (safety net only).
if GUIDANCE not in ("full", "planner_steer", "off", "perception", "hybrid"):
    raise ValueError(f"unknown VIPLANNER_GUIDANCE {GUIDANCE!r} (expected full / planner_steer / off / perception / hybrid)")
# VIPLANNER_SCENE_SRC=perception (user 2026-12-04: "導航不用 aabb"): navigation never reads the scene's aabbs.
# The stair map and a height grid run in their own process (scene_perception_node.py) over ROS: stairs
# sub-goal from /perception/stairs, walls / drops from /perception/height. Navigation sees an empty aabb
# list (no wall boxes, stair boxes, edge strips, centreline flights); the aabbs stay for what is not
# navigation: ground-truth semantics, the chase camera, rviz outlines. Needs GUIDANCE=perception and M2F=ros.
SCENE_SRC = _os_check.environ.get("VIPLANNER_SCENE_SRC") or "aabb"
_SCENE_PERCEP = SCENE_SRC == "perception"
if SCENE_SRC not in ("aabb", "perception"):
    raise ValueError(f"unknown VIPLANNER_SCENE_SRC {SCENE_SRC!r} (expected aabb / perception)")
if _SCENE_PERCEP and GUIDANCE != "perception":
    raise ValueError("VIPLANNER_SCENE_SRC=perception needs VIPLANNER_GUIDANCE=perception")
# Narrower yaw deadzone than the 15 deg default (user 2026-11-04): with "full" the robot settled ~13 deg off
# the goal line, inside the deadzone, and walked a long curve instead of straight at the goal.
# SCENE_SRC=perception as hybrid (2026-12-08, user: "我希望它走得方式要跟aabb一樣")
YAW_DEADZONE_RAD = math.radians({"full": 5.0, "hybrid": 10.0}.get("hybrid" if _SCENE_PERCEP else GUIDANCE, 15.0))
CAMERA_FAR_CLIP = None                    # m; None keeps the camera prim's own far clipping distance
# Extra cameras used ONLY to find stairs (GUIDANCE=perception); ViPlanner itself still sees the main
# camera only. (name, local xyz, local rpy [rad, URDF order], horizontal FOV deg), 640 x 360 each.
EXTRA_CAMERAS = []
# the robot's URDF, read by leg_odometry.py for the leg chain; None = no URDF in the container (Go2
# keeps its old built-in estimate)
LEG_URDF = None
LEG_TORQUE_LIMIT = 120.0   # N m, joint effort limit (growin URDF) -- the drive cannot push harder
# m, the round foot's rolling radius for the leg odometry's horizontal position (POSE / MC_POSE=legodom):
# a planted foot rolls, so the FK point (its centre) moves forward by r * its rotation; 0 = not modelled
FOOT_ROLL_RADIUS = 0.0
# leg-odometry height from the feet's lowest mesh point (None = the foot link origin) and the ticks a
# foot must be planted before it corrects the height (see LegHeightOdometry)
LEG_FOOT_MESHES, LEG_SETTLE_TICKS = None, 1
# a foot counts as planted when it pushes the ground with more than this (N, from the joint torques) and moves
# less than LEG_STILL_VEL (m/s) vertically; 200 / 0.2 = LegHeightOdometry's defaults (fitted on growin)
LEG_CONTACT_FORCE, LEG_STILL_VEL = 200.0, 0.2
# leg odometry from the joint velocities (2026-12-03): feet's velocities = J @ qdot (motor velocity) at the
# contact point, base horizontal velocity = their median. Off by default in the sim: the articulation's
# joint velocity reading is instantaneous (one physics substep) -- on loaded, truly still feet the base
# vertical velocity from it was off by +0.07 m/s mean, 0.08-0.12 std, against 0.005 for the difference of
# the foot positions (offline, legodom up6/down4). For the real robot's motor velocity, test before use.
LEG_JVEL = _os_check.environ.get("VIPLANNER_LEG_JVEL", "0") == "1"
# s, no foot planted: the last horizontal velocity is carried this long, then 0 (2026-12-03). Walking, the
# gaps last <= 0.42 s (offline); carried for ever, a robot standing still ran off 13.8 m (up5) / 4 m
# (U-shape). "inf" = the old carry
LEG_CARRY_HOLD = float(_os_check.environ.get("VIPLANNER_LEG_CARRY_HOLD") or 0.5)
# horizontal leg-odometry step x this (stride calibration; 1 = none). VIPLANNER_LEG_XY_SCALE overrides the per-robot value
LEG_XY_SCALE = 1.0
# s, no foot planted: the carried horizontal velocity also decays with this time constant (None = carried unchanged
# until LEG_CARRY_HOLD, the old way)
LEG_CARRY_TAU = None
ROBOT_STAND_HEIGHT = 0.30               # m, base above the ground when standing
ROBOT_HALF_LENGTH, ROBOT_HALF_WIDTH = 0.325, 0.14
if ROBOT == "go2" and (_os_check.environ.get("VIPLANNER_POSE") == "legodom"
                       or _os_check.environ.get("VIPLANNER_MC_POSE") == "legodom"
                       or _os_check.environ.get("VIPLANNER_HEIGHT") == "odom"
                       or _os_check.environ.get("VIPLANNER_LEGODOM_DUMP")):
    # user 2026-12-09 ("狗換成 go2 然後一樣用腳步里程"): Go2's URDF for the leg odometry, only when it is asked
    # for (other Go2 runs unchanged). fire_dog/go2_new/go2.urdf = fire_dog/go2.usd's legs (hip 0.1934 / 0.0465,
    # thigh 0.0955, calf 0.213, foot 0.213, same joint names). Point feet: FOOT_ROLL_RADIUS / foot meshes not fitted.
    LEG_URDF = "/home/isaacsim/fire_dog/go2_new/go2.urdf"
    # Go2 (16 kg) planted feet push 25 / 71 / 117 N (p10/50/90): at 200 N no foot was ever planted. Offline on a
    # 3F climb (training_data/legodom/go2_up1_ep1, 25 m, +9.3 m): 50 N / 0.1 m/s -> xy 0.09 m (max 0.33), z +0.19 m;
    # 40 N 0.26 / +0.19, 80 N 0.54 / +0.26; the ball-foot roll (r 0.022) made xy worse (0.45-0.73), so 0.
    LEG_CONTACT_FORCE, LEG_STILL_VEL = 50.0, 0.1
    LEG_TORQUE_LIMIT = 45.4   # N m, Go2's knee motor (only used when the sim reports no joint effort)
    # Go2's estimate runs a steady 0.92-0.93 of the true distance along the track (median per 100 steps, all four
    # recordings: T3 flat walk t3fire_flat1, 3F climbs go2_up1 / go2_live1). In the T3 fire building it was 0.74 m
    # short at the U stair (7.5 m in) and the dog circled at a wall (user 2026-12-09). x1.08 offline: flat 0.77 ->
    # 0.15 m max, climbs 0.33 -> 0.46 / 0.33 -> 0.36 m max.
    LEG_XY_SCALE = 1.08
    # Its drift on stairs came from the gaps with no foot planted (stepping up: loaded feet fail the vertical-stillness
    # check), 56-74 % planted in those 100-step windows: the carried velocity ran the estimate 20-50 % past the true
    # path there. Decaying it (tau 0.15 s) offline, 7 recordings: mean max xy 0.49 -> 0.41 m, the T3 U-stair run
    # t3fire_go2_v7 0.44 -> 0.29 m (flat t3fire_flat1 0.15 -> 0.26); none planted -> loaded feet 0.40 but T3 0.46,
    # moving nothing in the gaps 0.83 (user 2026-12-09, landing-turn drift 0.8 m in run v8)
    LEG_CARRY_TAU = 0.15
LEG_XY_SCALE = float(_os_check.environ.get("VIPLANNER_LEG_XY_SCALE") or LEG_XY_SCALE)
if ROBOT == "leo":
    GAIT_POLICY_CKPT = f"{VIPLANNER2_ROOT}/1013/leo/policy_3800.pt"  # moved into 1013/leo by the user (2026-10-13)
    LEG_URDF = f"{VIPLANNER2_ROOT}/1013/leo/urdf/leo_description.urdf"
    DEFAULT_ANGLES = np.array(
        [0.0, 0.6, -1.3, 0.0, -0.6, 1.3, 0.0, 0.7, -1.3, 0.0, -0.7, 1.3], dtype=np.float32
    )
    KP, KD = 970.0, 26.2162
    ACTION_SCALE = np.array([0.125, 0.25, 0.25] * 4, dtype=np.float32)
    ROBOT_STAND_HEIGHT = 0.58
    ROBOT_HALF_LENGTH, ROBOT_HALF_WIDTH = 0.55, 0.27   # body x[-0.33, 0.51] y[+-0.23] + legs
    # leo's camera, per the user (2026-10-13): mounted at (0.51, 0.0, -0.08) from base, PORTRAIT
    # 600 x 960 (W x H) image, range 0.2 - 20 m, level (no downward tilt), FOV 78 deg horizontal x
    # 105 deg vertical (first read as landscape 960 x 600 / 105 x 78; the user corrected it). The
    # two agree with square pixels: 600 / (2 tan 39 deg) = 370.5 px -> 104.7 deg over 960 rows.
    CAMERA_LOCAL_POS = np.array([0.51, 0.0, -0.08], dtype=np.float32)
    CAMERA_LOCAL_QUAT_WXYZ = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    CAMERA_HFOV_DEG = 78.0
    CAMERA_RES = (600, 960)
    CAMERA_NEAR_CLIP, CAMERA_FAR_CLIP = 0.2, 20.0
    # viewport chase camera (watching only): leo is over twice Go2's size and filled the view at
    # Go2's 1.0 m / 0.55 m (explicit user request: "視角要後退一些它太大了")
    CHASE_DIST, CHASE_HEIGHT = 3.2, 1.8    # user 2026-11-03: further back and higher (was 2.0 / 1.05)
elif ROBOT == "growin":
    # Explicit user request (2026-10-13): second user-supplied robot, viplanner2/1013/growin_description
    # (urdf/growin.urdf -> USD by training_data/tools/urdf_to_usd.py; weight/policy_1001_111828_8940.pt
    # and its env_config.json). Same HIMLoco layout again (270 obs, 12 actions). The URDF lists the legs
    # FL, RL, FR, RR, but Isaac Gym orders sibling joints by name, so the policy's dof order is still
    # FL, FR, RL, RR = JOINT_NAMES (indices are looked up by name from the articulation anyway).
    #   - control.stiffness 1100, damping 25, action_scale 0.25 with hip_reduction 0.5
    #   - default_joint_angles: thigh -0.6 / +0.6 front, -0.7 / +0.7 rear (left / right: the thigh axes
    #     are mirrored), every calf -1.3
    #   - init_state.pos z 0.55, rewards.base_height_target 0.53
    GAIT_POLICY_CKPT = f"{VIPLANNER2_ROOT}/1013/growin_description/weight/policy_1001_111828_8940.pt"
    LEG_URDF = f"{VIPLANNER2_ROOT}/1013/growin_description/urdf/growin.urdf"
    # fitted on the growin legodom recordings (up5/up6, 2026-11-17): planted feet's centres move ~15% of the
    # base motion; r = 4.7-4.9 cm explains most of it, distance along travel 0.875 -> 0.997 of the truth
    FOOT_ROLL_RADIUS = float(_os_check.environ.get("VIPLANNER_FOOT_ROLL_R") or 0.048)
    # height: -0.61 / -1.34 m over 9 m up with the origin -> +0.05 / +0.18 m (offline, 2026-11-17)
    LEG_FOOT_MESHES = [f"{VIPLANNER2_ROOT}/1013/growin_description/meshes/{_l}_foot.STL" for _l in ("FL", "FR", "RL", "RR")]
    LEG_SETTLE_TICKS = 3
    DEFAULT_ANGLES = np.array(
        [0.0, -0.6, -1.3, 0.0, 0.6, -1.3, 0.0, -0.7, -1.3, 0.0, 0.7, -1.3], dtype=np.float32
    )
    KP, KD = 1100.0, 25.0
    ACTION_SCALE = np.array([0.125, 0.25, 0.25] * 4, dtype=np.float32)
    ROBOT_STAND_HEIGHT = 0.53
    ROBOT_HALF_LENGTH, ROBOT_HALF_WIDTH = 0.52, 0.30   # body x[-0.50, 0.50] y[+-0.14], legs out to y ~0.29
    # cam_front from the package's own xacro/cameras_real.xacro: xyz 0.49539 0 0.105, rpy 0 0 0,
    # 640 x 360, horizontal FOV 1.5184 rad (87 deg). Its min/max depth there are 0.52 / 6.0 m; NOT
    # applied yet -- a 0.52 m near plane makes anything closer transparent in the render (the
    # see-through-the-floor problem CAMERA_NEAR_CLIP=0.2 was set for), so this keeps 0.2 until the
    # user decides.
    CAMERA_LOCAL_POS = np.array([0.49539, 0.0, 0.105], dtype=np.float32)
    # VIPLANNER_CAM_TILT_DEG (CAM_TILT= in run_stair_usd.sh, user request 2026-11-03): tilt cam_front
    # this many degrees DOWN. Level, it looked over the first landing while climbing (body pitched up)
    # and lost the grass mat under its feet; 0 = the xacro's level mount.
    _cam_tilt = math.radians(float(_os_check.environ.get("VIPLANNER_CAM_TILT_DEG") or 0.0)) / 2.0
    if _os_check.environ.get("VIPLANNER_MULTICAM") == "1":
        _cam_tilt = 0.0   # MULTICAM: cam_front exactly as in "cameras 1.xacro" (level), see MULTICAM_CAMERAS
    CAMERA_LOCAL_QUAT_WXYZ = np.array([math.cos(_cam_tilt), 0.0, math.sin(_cam_tilt), 0.0], dtype=np.float32)
    CAMERA_HFOV_DEG = 87.0
    CAMERA_RES = (640, 360)
    CHASE_DIST, CHASE_HEIGHT = 3.2, 1.8    # user 2026-11-03: further back and higher (was 2.0 / 1.05)
    # the package's other four cameras (same xacro), user request 2026-10-14: the front camera alone
    # kept losing the next flight (it is usually beside or behind the robot in a switchback stairwell,
    # and a flight going DOWN is barely visible to a level camera)
    EXTRA_CAMERAS = [
        ("front_bottom", (0.485641, 0.0, 0.015), (0.0, 0.7854, 0.0), 87.0),
        ("left_bottom", (0.0, 0.121747, 0.015), (0.0, 0.7854, 1.5708), 87.0),
        ("right_bottom", (0.0, -0.121747, 0.015), (0.0, 0.7854, -1.5708), 87.0),
        ("rear", (-0.474, 0.0, 0.100), (0.0, 0.0, 3.1416), math.degrees(2.1013)),
    ]
    # VIPLANNER_MULTICAM=1 (MULTICAM=1 in run_stair_usd.sh, user request 2026-11-17): the four cameras of
    # viplanner2/"cameras 1.xacro" -- front, front-bottom, left-bottom, right-bottom -- for the multi-camera
    # 3D semantic fusion (Mask2Former per camera -> world points -> voxel map -> depth + semantics re-rendered
    # into cam_front for ViPlanner). cam_front is the main camera above (level); the other three are rendered
    # here. Per camera: name, xyz, rpy (URDF, about base), horizontal FOV (deg), valid depth range (m) -- the
    # xacro's min/max_depth, applied after rendering (pixels outside -> no depth, like the real sensor; the
    # render's own near clip stays at CAMERA_NEAR_CLIP so nothing closer turns see-through).
    # Intrinsics: the xacro's own, 640 x 360 at horizontal FOV 1.5184 rad (87 deg) for all four (user 2026-11-17,
    # after a try with the colour lenses' views -- D457 front 90 deg 640 x 400, D435 69.4 deg -- see
    # notes/multicam_camera_fusion.md). The robot carries one D457 (front) and three D435.
    MULTICAM_FRONT_RANGE = (0.52, 6.0)
    MULTICAM_FRONT_HFOV, MULTICAM_FRONT_RES = 87.0, (640, 360)
    MULTICAM_CAMERAS = [
        ("front_bottom", (0.485641, 0.0, 0.015), (0.0, 0.7854, 0.0), 87.0, (0.28, 3.0)),
        ("left_bottom", (0.0, 0.121747, 0.015), (0.0, 0.0, 1.3962), 87.0, (0.28, 3.0)),
        ("right_bottom", (0.0, -0.121747, 0.015), (0.0, 0.0, -1.3962), 87.0, (0.28, 3.0)),
    ]
    if _os_check.environ.get("VIPLANNER_MULTICAM") == "1":
        CAMERA_HFOV_DEG, CAMERA_RES = MULTICAM_FRONT_HFOV, MULTICAM_FRONT_RES
elif ROBOT != "go2":
    raise ValueError(f"unknown VIPLANNER_ROBOT {ROBOT!r} (expected 'go2', 'leo' or 'growin')")
# VIPLANNER_CHASE_DIST / VIPLANNER_CHASE_HEIGHT (CHASE_DIST= / CHASE_HEIGHT= in run_stair_usd.sh, user
# request 2026-11-11 in the fire scene: "視角幫我離機器狗更近"): override the robot's chase-camera
# distance behind / height above the base for this launch; unset keeps the per-robot values above.
CHASE_DIST = float(_os_check.environ.get("VIPLANNER_CHASE_DIST") or CHASE_DIST)
CHASE_HEIGHT = float(_os_check.environ.get("VIPLANNER_CHASE_HEIGHT") or CHASE_HEIGHT)
# The guidance logic's height tests (standing on a tread? topped out? climbable?) are all written for
# a base riding GHOST_BASE_HEIGHT (0.30 m, Go2) above what it stands on. A taller robot's base height
# is shifted down by this much before the logic sees it; the camera is put back at the true height.
ROBOT_LOGIC_Z_OFFSET = ROBOT_STAND_HEIGHT - 0.30


def quat_conj_wxyz(q):
    w, x, y, z = q
    return np.array([w, -x, -y, -z], dtype=np.float32)


def quat_mul_wxyz(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float32)


def quat_rotate_wxyz(q, v):
    w, x, y, z = q
    qvec = np.array([x, y, z], dtype=np.float32)
    uv = np.cross(qvec, v)
    uuv = np.cross(qvec, uv)
    return v + 2 * (w * uv + uuv)


def quat_rotate_inverse_wxyz(q, v):
    return quat_rotate_wxyz(quat_conj_wxyz(q), v)


def wxyz_to_xyzw(q):
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float32)


def reproject_depth_to_camera_local(depth: np.ndarray, hfov_deg: float = 87.0) -> np.ndarray:
    """Explicit user request ("用這個方式好了" -- real frame-to-frame visual odometry instead of the
    simulator's privileged base_pos[2] for height judgment): same pinhole math as
    camera_semantics_lab.reproject_depth_to_world, but stops BEFORE applying any camera pose --
    returns (H,W,3) points in the camera's own local frame (+X forward, +Y left, +Z up, matching
    that function's convention). This is exactly what a real depth sensor hands you directly, with
    no world-frame pose assumed at all -- the thing a real robot actually has."""
    H, W = depth.shape
    cx, cy = W / 2.0, H / 2.0
    hfov = np.radians(hfov_deg)
    fx = W / (2 * np.tan(hfov / 2))
    fy = fx
    us, vs = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    with np.errstate(invalid="ignore"):
        x = (us - cx) * depth / fx
        y = (vs - cy) * depth / fy
        p_cam = np.stack([depth, -x, -y], axis=-1)
    return p_cam


def icp_point_to_point(source, target, max_iterations=15, tol=1e-5, trim_fraction=0.3):
    """Pure-numpy point-to-point ICP (Kabsch/SVD solve each iteration), with trimmed-ICP style
    outlier rejection -- after each nearest-neighbor correspondence pass, only the closest
    `1-trim_fraction` fraction of matches are used to solve for the rigid transform. This matters
    specifically because smoke-degraded depth (_apply_smoke_degradation) injects spurious random-
    depth dropout points that would otherwise corrupt the alignment; without trimming, a single bad
    correspondence pass can drag the whole solved transform off. source/target: (N,3)/(M,3) arrays,
    already filtered to finite values. Returns (R (3,3), t (3,)) such that for a source point p,
    R @ p + t lands at its corresponding point in target's own frame -- i.e. the rigid transform
    mapping the source cloud's frame into the target cloud's frame (used here as: source = this
    tick's camera-local points, target = last tick's -- so t is the camera's own displacement,
    expressed in last tick's camera-local frame)."""
    src = source.copy()
    R_total = np.eye(3, dtype=np.float32)
    t_total = np.zeros(3, dtype=np.float32)
    prev_error = None
    n_keep = max(10, int(len(src) * (1.0 - trim_fraction)))
    for _ in range(max_iterations):
        dists = np.linalg.norm(src[:, None, :] - target[None, :, :], axis=-1)
        nn_idx = np.argmin(dists, axis=1)
        nn_dist = dists[np.arange(len(src)), nn_idx]
        keep = np.argsort(nn_dist)[:n_keep]
        matched = target[nn_idx[keep]]
        src_keep = src[keep]
        mean_error = float(nn_dist[keep].mean())
        src_centroid = src_keep.mean(axis=0)
        tgt_centroid = matched.mean(axis=0)
        src_c = src_keep - src_centroid
        tgt_c = matched - tgt_centroid
        H = src_c.T @ tgt_c
        U, S, Vt = np.linalg.svd(H)
        d = np.sign(np.linalg.det(Vt.T @ U.T))
        D = np.diag([1.0, 1.0, float(d)]).astype(np.float32)
        R = (Vt.T @ D @ U.T).astype(np.float32)
        t = (tgt_centroid - R @ src_centroid).astype(np.float32)
        src = (R @ src.T).T + t
        R_total = R @ R_total
        t_total = (R @ t_total) + t
        if prev_error is not None and abs(prev_error - mean_error) < tol:
            break
        prev_error = mean_error
    return R_total, t_total


def make_pointcloud2(points_xyz, frame_id="world", stamp=None):
    """points_xyz: (N,3) float array, world frame. Returns a sensor_msgs/PointCloud2 message."""
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import Header

    pts = np.asarray(points_xyz, dtype=np.float32)
    finite = np.isfinite(pts).all(axis=1)
    pts = pts[finite]

    msg = PointCloud2()
    msg.header = Header()
    if stamp is not None:
        msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = pts.shape[0]
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = True
    msg.data = pts.tobytes()
    return msg


def make_image_msg(rgb_hwc, frame_id="camera", stamp=None):
    """rgb_hwc: (H,W,3) uint8. Returns a sensor_msgs/Image (rgb8). Downsampled 2x2 to stay well
    under this network's CycloneDDS MaxMessageSize=65500B (320x180 full-size would be 172800B)."""
    from sensor_msgs.msg import Image
    from std_msgs.msg import Header

    img = np.asarray(rgb_hwc, dtype=np.uint8)[::2, ::2]
    msg = Image()
    msg.header = Header()
    if stamp is not None:
        msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = img.shape[0]
    msg.width = img.shape[1]
    msg.encoding = "rgb8"
    msg.is_bigendian = 0
    msg.step = img.shape[1] * 3
    msg.data = img.tobytes()
    return msg


_SEM_LABEL = {}   # lazily filled: ViPlanner colour (r, g, b) -> class name, plus the font


def annotate_semantic_view(sem, label_src=None):
    """RViz-only copy of the semantic image (user request 2026-11-05) with each region's ViPlanner class
    name written on it; `sem` itself (ViPlanner's input) is not touched. Regions and names come from
    `label_src` (default `sem`): with Mask2Former, its raw output, so the names are what it saw while the
    colours are after the traversability policy (2026-11-06). Drawn at the half resolution
    make_image_msg publishes, then repeated 2x so its [::2, ::2] gives back the crisp labels."""
    from PIL import Image as _PImg, ImageDraw, ImageFont
    from scipy import ndimage

    if not _SEM_LABEL:
        from viplanner.config.viplanner_sem_meta import VIPLANNER_SEM_META
        _SEM_LABEL["names"] = {tuple(int(c) for c in d["color"]): d["name"] for d in VIPLANNER_SEM_META}
        try:
            _SEM_LABEL["font"] = ImageFont.truetype("/isaac-sim/kit/resources/fonts/NVIDIASans_Md.ttf", 11)
        except OSError:
            _SEM_LABEL["font"] = ImageFont.load_default()
    small = np.ascontiguousarray(np.asarray(sem, dtype=np.uint8)[::2, ::2])
    lab = small if label_src is None else np.asarray(label_src, dtype=np.uint8)[::2, ::2]
    h, w = small.shape[:2]
    key = (lab[..., 0].astype(np.int32) << 16) | (lab[..., 1].astype(np.int32) << 8) | lab[..., 2]
    img = _PImg.fromarray(small)
    draw = ImageDraw.Draw(img)
    for k in np.unique(key):
        rgb = (int(k) >> 16, (int(k) >> 8) & 255, int(k) & 255)
        name = _SEM_LABEL["names"].get(rgb, "?")
        comp, n = ndimage.label(key == k)
        if n == 0:
            continue
        sizes = np.bincount(comp.ravel())[1:]
        for i in np.nonzero(sizes >= 0.01 * h * w)[0]:   # regions >= 1 % of the image
            ys, xs = np.nonzero(comp == i + 1)
            j = np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2)   # region pixel nearest its centroid
            draw.text((int(xs[j]), int(ys[j])), name, font=_SEM_LABEL["font"], fill=(255, 255, 255),
                      stroke_width=2, stroke_fill=(0, 0, 0), anchor="mm")
    return np.repeat(np.repeat(np.asarray(img), 2, axis=0), 2, axis=1)


def make_depth_image_msg(depth, near, far, frame_id="camera", stride=2):
    """depth: (H,W) float metres. Returns a grayscale (explicit user request) rgb8 sensor_msgs/Image:
    near = white ... far = dark grey, invalid (non-finite / outside near..far) = black. `stride`
    subsamples for a lighter message."""
    d = np.asarray(depth, dtype=np.float32)[::stride, ::stride]
    valid = np.isfinite(d) & (d >= near) & (d <= far)
    t = np.clip((np.where(valid, d, far) - near) / max(far - near, 1e-6), 0.0, 1.0) ** 0.5  # sqrt: more contrast up close
    g = (255.0 - 215.0 * t).astype(np.uint8)  # 255 at near .. 40 at far, so far stays distinct from invalid
    g[~valid] = 0
    rgb = np.repeat(g[..., None], 3, axis=2)
    return make_image_msg(np.repeat(np.repeat(rgb, 2, axis=0), 2, axis=1), frame_id=frame_id)


def _route_marker(ns, mid, mtype, scale, rgba=(1.0, 1.0, 1.0, 1.0), points=None, colors=None, pos=None, action=0):
    """One visualization_msgs/Marker in the world frame (LINE_STRIP=4, LINE_LIST=5, SPHERE=2; action 3 = DELETEALL)."""
    from geometry_msgs.msg import Point
    from std_msgs.msg import ColorRGBA
    from visualization_msgs.msg import Marker

    m = Marker()
    m.header.frame_id = "world"
    m.ns, m.id, m.type, m.action = ns, int(mid), int(mtype), int(action)
    m.pose.orientation.w = 1.0
    if pos is not None:
        m.pose.position.x, m.pose.position.y, m.pose.position.z = float(pos[0]), float(pos[1]), float(pos[2])
    sx, sy, sz = scale if isinstance(scale, (tuple, list)) else (scale, scale, scale)
    m.scale.x, m.scale.y, m.scale.z = float(sx), float(sy), float(sz)
    m.color = ColorRGBA(r=float(rgba[0]), g=float(rgba[1]), b=float(rgba[2]), a=float(rgba[3]))
    if points is not None:
        m.points = [Point(x=float(q[0]), y=float(q[1]), z=float(q[2])) for q in points]
    if colors is not None:
        m.colors = [ColorRGBA(r=float(c[0]), g=float(c[1]), b=float(c[2]), a=1.0) for c in colors]
    return m


_ROUTE_Z_ANCHORS = np.array([[0.27, 0.0, 0.33], [0.23, 0.32, 0.55], [0.13, 0.57, 0.55], [0.37, 0.79, 0.38], [0.99, 0.91, 0.14]])


def _route_height_colors(z, z_lo, z_hi):
    """Same idea as plot_ghost_paths.py: path colored by height (purple = low ... yellow = high)."""
    t = np.clip((np.asarray(z, dtype=np.float64) - z_lo) / max(z_hi - z_lo, 1e-6), 0.0, 1.0) * (len(_ROUTE_Z_ANCHORS) - 1)
    i0 = np.minimum(t.astype(np.int64), len(_ROUTE_Z_ANCHORS) - 2)
    return _ROUTE_Z_ANCHORS[i0] + (_ROUTE_Z_ANCHORS[i0 + 1] - _ROUTE_Z_ANCHORS[i0]) * (t - i0)[:, None]


async def run_walk(stage, app, dog_prim_path, goal_pos, obstacle_boxes, floor_box, max_steps=13000, precomputed_aabbs=None,
                    guardrail_boxes=None, collect_data_dir=None, collect_episodes=0, smoke_zone_z_min=None,
                    block_first_flight_after_wp=3):
    """block_first_flight_after_wp: waypoint index (0-based) from which "Stair A" -- the first
    stairs flight, identified as every stairs box sharing the first box's y-center -- is relabelled
    WALL so the robot doesn't head back to it (open_scene_stairs.py's two-flight layout, where Stair
    A runs along X). None disables that relabelling (and the matching _stair_a_cleared latch)
    entirely. Explicit user request (2026-10-02): Stair.usdc's flights all run along Y, so the y-center
    match instead picked the first tread of Flight1/Flight3 and the top tread of Flight2/Flight4 and,
    on the last leg (wp_idx 3), turned Flight4's top step into a wall in both ViPlanner's semantic
    input and the stairs logic -- open_scene_stair_usd.py passes None.

    collect_data_dir/collect_episodes: when collect_data_dir is set, saves every replan tick's
    depth+semantic image and camera pose in the exact directory layout viplanner_core's own
    PlannerDataGenerator expects (depth/N.npy, semantics/N.png, camera_extrinsic.txt,
    intrinsics.txt), for offline fine-tuning on this scene. Stops after collect_episodes full
    episodes (goal reached or timeout either way -- a timed-out episode's early/mid-route samples
    are still valid training data, just not a full successful trajectory).

    smoke_zone_z_min: explicit user request to simulate smoke on the destination floor and see it
    actually affect navigation, not just look hazy in a render. Real IR depth sensors (this
    project's own camera, and the physical Go2's) get scattered by smoke/fog particles in the air:
    range readings get noisier the further the beam travels through the haze, and some fraction of
    pixels return a short, spurious distance instead of the true one (backscatter off nearby
    particles rather than the real surface). When set (a world Z height), once the robot's own base
    z reaches or exceeds it, every replan's depth frame gets this same kind of degradation applied
    BEFORE it reaches ViPlanner -- see _apply_smoke_degradation and its call site below -- so the
    network is actually reasoning from corrupted depth, the same as it would need to in real smoke,
    rather than a cosmetic-only particle effect that never reaches the input the robot decides
    from (this project's model uses depth+semantic, not RGB, so a purely visual effect would
    change nothing about its behavior)."""
    from pxr import UsdPhysics
    import omni.timeline
    from isaacsim.core.prims import Articulation
    from isaacsim.sensors.camera import Camera
    from isaacsim.util.debug_draw import _debug_draw
    from isaacsim.core.utils.viewports import set_camera_view
    draw_iface = _debug_draw.acquire_debug_draw_interface()

    # VIPLANNER_FREE_CAMERA=1 skips the chase-cam viewport override below, so a user can freely
    # orbit/pan the viewport themselves while the control loop runs. Off by default to keep the
    # existing chase-view behavior for callers that rely on it (e.g. the stairs scene pipeline).
    _free_camera = _os_check.environ.get("VIPLANNER_FREE_CAMERA") == "1"
    _HEADLESS = _os_check.environ.get("VIPLANNER_HEADLESS") == "1"  # HEADLESS=1: Isaac Sim with --no-window
    _HIDE_GOALS = _os_check.environ.get("VIPLANNER_HIDE_GOALS", "").split(",")  # HIDE_GOALS=1[,2..]: waypoints not drawn on /go2/route

    # IMPORTANT: PhysX must claim its own CUDA/GPU context before PyTorch touches CUDA at all --
    # creating a CUDA tensor (even a bare torch.zeros(..., device="cuda")) before timeline.play()
    # makes the very first physics step hang indefinitely (confirmed by isolated testing this
    # session: reproducible 100%-CPU, zero-log-output hang). So: physics scene setup + play +
    # warm-up happens FIRST, and only THEN do we import/touch anything that initializes CUDA via
    # torch (the policy checkpoint, ViPlanner model, or even torch.cuda.is_available()).

    # --- physics scene ---
    has_scene = any(p.IsA(UsdPhysics.Scene) for p in stage.Traverse())
    if not has_scene:
        print("[viplanner] no PhysicsScene found -> creating /World/PhysicsScene")
        UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    else:
        print("[viplanner] PhysicsScene already present in stage")
    # VIPLANNER_PHYSICS_HZ: physics steps per second. Unset = PhysX default 60 Hz, one step per control
    # step -- the gait was trained at 500 Hz (dt 0.002, decimation 10), and at 60 Hz the feet of
    # growin slid so much that only ~1.2 of 4 were ever still (found by leg odometry, 2026-10-15)
    _physics_hz = _os_check.environ.get("VIPLANNER_PHYSICS_HZ")
    try:
        from pxr import PhysxSchema
        for _p in stage.Traverse():
            if _p.IsA(UsdPhysics.Scene):
                if _physics_hz:
                    PhysxSchema.PhysxSceneAPI.Apply(_p).CreateTimeStepsPerSecondAttr().Set(int(_physics_hz))
                _a = PhysxSchema.PhysxSceneAPI(_p).GetTimeStepsPerSecondAttr()
                print(f"[viplanner] physics scene {_p.GetPath()}: timeStepsPerSecond="
                      f"{_a.Get() if _a and _a.HasAuthoredValue() else 'default'}")
    except Exception as _e:
        print("[viplanner] physics rate check failed:", repr(_e))

    # VIPLANNER_CONTROL_HZ (default 50): the gait runs once per app update, and each update advanced
    # the sim 1/60 s (Kit's default) -- the gait was trained at 50 Hz (user: "步態改回50Hz",
    # 2026-10-16). Same calls as SimulationContext.set_simulation_dt(rendering_dt=...): each update
    # now advances exactly 1/CONTROL_HZ s (10 physics steps at PHYSICS_HZ=500). "0" keeps Kit's own.
    # Step-count timings (REPLAN_EVERY_N_STEPS, COMMAND_HOLD_STEPS, stair-map ticks) stretch by 60/50.
    _control_hz = float(_os_check.environ.get("VIPLANNER_CONTROL_HZ", "50") or 0)
    if _control_hz > 0:
        try:
            import carb
            import omni.kit.loop._loop as _omni_loop
            from pxr import Usd
            _settings = carb.settings.get_settings()
            _tl = omni.timeline.get_timeline_interface()
            if _settings.get("/app/runLoops/main/rateLimitEnabled"):
                _settings.set("/app/runLoops/main/rateLimitFrequency", int(_control_hz))
                _tl.set_target_framerate(_control_hz)
            with Usd.EditContext(stage, stage.GetRootLayer()):
                stage.SetTimeCodesPerSecond(_control_hz)
            _tl.set_time_codes_per_second(_control_hz)
            _loop = _omni_loop.acquire_loop_interface()
            _loop.set_manual_step_size(1.0 / _control_hz)
            _loop.set_manual_mode(True)
            print(f"[viplanner] control rate: each app update advances {1.0 / _control_hz:.4f} s ({_control_hz:.0f} Hz)")
        except Exception as _e:
            print("[viplanner] control rate setup failed:", repr(_e))

    # Explicit user request ("好" -> real contact sensing for leg odometry, then "改用更底層的
    # PhysX 接觸 API 再試一次" after FOUR straight failures on isaacsim.core.prims.RigidPrim's
    # tensor-based contact view -- every combination tried (construction timing relative to
    # timeline.play(), schema-application timing, empty vs non-empty contact_filter_prim_paths_expr,
    # max_contact_count=0 vs 4) hit the exact same internal AttributeError (`sensor_count` on a None
    # physics_view), pointing at something about this API/build combination rather than any of our
    # own parameters. Switched to the older, prim-based `isaacsim.sensors.physics.ContactSensor` --
    # creates one real IsaacContactSensor prim per foot (via the same
    # "IsaacSensorCreateContactSensor" kit command countless existing Isaac Sim robot examples use),
    # queried per-step via get_current_frame()["in_contact"]/["force"] instead of a batched tensor
    # view -- structurally simpler, and isaacsim.sensors.physics is already a loaded extension in
    # this app (isaacsim.exp.base.kit's own dependency list), so no extra extension-enabling risk.
    # Created before timeline.play(), same schema-before-PhysX-parse lesson as everything else in
    # this function.
    from isaacsim.sensors.physics import ContactSensor
    foot_contact_sensors = {}
    for _leg in _LEG_ORDER:
        foot_contact_sensors[_leg] = ContactSensor(
            prim_path=f"{dog_prim_path}/{_leg}_foot/Contact_Sensor",
            name=f"{_leg}_contact_sensor",
            min_threshold=0,
            max_threshold=1000000,
            radius=-1,  # -1: whole collision shape, not a sub-region
        )
    print("[viplanner] created 4 foot ContactSensor prims (pre-play)")

    # isaacsim.exp.full.kit starts with async rendering on (throttling enable_async = true) and the
    # throttling extension turns it off from inside the PLAY event. With growin in the box-built L / U
    # scenes that set spun forever in libomni.usd during the first app update (py-spy, 2026-10-21;
    # every render thread asleep). Turn it off here, timeline still stopped, so PLAY has nothing to switch.
    try:
        import carb
        _settings = carb.settings.get_settings()
        _settings.set("/exts/isaacsim.core.throttling/enable_async", False)
        _settings.set("/app/asyncRendering", False)
        _settings.set("/app/asyncRenderingLowLatency", False)
        for _ in range(2):
            await app.next_update_async()
        print("[viplanner] async rendering off before play")
    except Exception as _e:
        print("[viplanner] async rendering setup failed:", repr(_e))

    print("[viplanner] calling timeline.play() ...")
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    print("[viplanner] timeline.play() returned, doing 5 app updates ...")
    for i in range(5):
        await app.next_update_async()
        print("[viplanner]   app update", i + 1, "/5 done")

    print("[viplanner] constructing Articulation view ...")
    dog_art = Articulation(prim_paths_expr=dog_prim_path, name="go2_articulation")
    print("[viplanner] calling dog_art.initialize() ...")
    dog_art.initialize()
    print("[viplanner] articulation dof_names:", dog_art.dof_names)
    # DOF indices of JOINT_NAMES, taken from dof_names. Passing joint_names= instead resolves indices
    # over ALL joints, fixed ones included: fine for go2.usd, but the leo USD keeps its fixed joints
    # (feet, base_joint, imu) and some revolute joints then got an index >= 12 ("index 12 is out of
    # bounds for axis 1 with size 12").
    _JOINT_IDX = np.array([list(dog_art.dof_names).index(n) for n in JOINT_NAMES], dtype=np.int64)

    for _leg, _cs in foot_contact_sensors.items():
        _cs.initialize()
    print("[viplanner] foot ContactSensor prims initialized")
    # true foot world positions, recorded only with VIPLANNER_LEGODOM_DUMP to check the URDF leg
    # kinematics against the simulated robot
    _foot_view = None
    if _os_check.environ.get("VIPLANNER_LEGODOM_DUMP"):
        try:
            from isaacsim.core.prims import XFormPrim
            _foot_view = XFormPrim([f"{dog_prim_path}/{_leg}_foot" for _leg in _LEG_ORDER], name="feet_truth")
            print("[viplanner] foot truth view:", _foot_view.count)
        except Exception as _e:
            print("[viplanner] WARNING: foot truth view unavailable:", repr(_e))

    dog_art.set_joint_positions(DEFAULT_ANGLES[None, :], joint_indices=_JOINT_IDX)
    dog_art.set_joint_position_targets(DEFAULT_ANGLES[None, :], joint_indices=_JOINT_IDX)
    dog_art.set_gains(
        kps=np.full((1, 12), KP, dtype=np.float32),
        kds=np.full((1, 12), KD, dtype=np.float32),
        joint_indices=_JOINT_IDX,
    )
    for _ in range(10):
        await app.next_update_async()

    # --- camera ---
    camera = Camera(prim_path="/World/DogCamera", name="dog_camera", resolution=CAMERA_RES)
    camera.initialize()
    horizontal_aperture = 20.955
    focal_length = horizontal_aperture / (2 * math.tan(math.radians(CAMERA_HFOV_DEG) / 2))
    camera.set_horizontal_aperture(horizontal_aperture)
    camera.set_focal_length(focal_length)
    camera.set_clipping_range(near_distance=CAMERA_NEAR_CLIP, far_distance=CAMERA_FAR_CLIP)
    camera.add_distance_to_image_plane_to_frame()
    # VIPLANNER_ISAAC_SEM=1 (ISAAC_SEM=1, user request 2026-11-10): Isaac Sim's own semantic_segmentation
    # annotator on the dog camera (the scene's meshes carry class labels, open_scene_stair_usd.py
    # _label_semantics) -> /segmentation/gt for the rviz ground-truth view, instead of the AABB reprojection.
    # View only: ViPlanner / guidance keep the AABB semantics.
    _isaac_sem = _os_check.environ.get("VIPLANNER_ISAAC_SEM") == "1"
    if _isaac_sem:
        camera.add_semantic_segmentation_to_frame()
    # VIPLANNER_CHASE_VIEW=1 (CHASE_VIEW=1, on by itself with HEADLESS=1 in run_stair_usd.sh; user request
    # 2026-11-03: watch from rviz instead of the Isaac Sim window): a second, render-only camera at the
    # viewport's chase pose (CHASE_DIST behind, CHASE_HEIGHT above, looking at the dog), published as
    # /go2/chase_view. Watching only -- nothing reads it back.
    _chase_cam = None
    if _os_check.environ.get("VIPLANNER_CHASE_VIEW") == "1":
        # 480x270 (was 960x540, then 640x360: render + rclpy's Python copy cost ~35 ms a frame -- lag, 2026-11-03)
        _chase_cam = Camera(prim_path="/World/ChaseCamera", name="chase_camera", resolution=(480, 270))
        _chase_cam.initialize()
        _chase_cam.set_horizontal_aperture(horizontal_aperture)
        _chase_cam.set_focal_length(horizontal_aperture / (2 * math.tan(math.radians(70.0) / 2)))
        _chase_cam.set_clipping_range(near_distance=0.05, far_distance=100.0)
    # extra stair-finding cameras (see EXTRA_CAMERAS); VIPLANNER_EXTRA_CAMS=0 turns them off
    _extra_cams = []
    if (GUIDANCE == "perception" and EXTRA_CAMERAS and not _SCENE_PERCEP
            and _os_check.environ.get("VIPLANNER_EXTRA_CAMS", "1") != "0"):
        for _name, _xyz, _rpy, _hfov in EXTRA_CAMERAS:
            _cam = Camera(prim_path=f"/World/DogCam_{_name}", name=f"dog_cam_{_name}", resolution=(640, 360))
            _cam.initialize()
            _cam.set_horizontal_aperture(horizontal_aperture)
            _cam.set_focal_length(horizontal_aperture / (2 * math.tan(math.radians(_hfov) / 2)))
            _cam.set_clipping_range(near_distance=CAMERA_NEAR_CLIP, far_distance=CAMERA_FAR_CLIP or 20.0)
            _cam.add_distance_to_image_plane_to_frame()
            _r, _p, _y = _rpy  # URDF rpy -> wxyz, R = Rz(y) Ry(p) Rx(r)
            _q = quat_mul_wxyz(quat_mul_wxyz(
                np.array([math.cos(_y / 2), 0.0, 0.0, math.sin(_y / 2)], dtype=np.float32),
                np.array([math.cos(_p / 2), 0.0, math.sin(_p / 2), 0.0], dtype=np.float32)),
                np.array([math.cos(_r / 2), math.sin(_r / 2), 0.0, 0.0], dtype=np.float32))
            _extra_cams.append({"name": _name, "cam": _cam, "pos": np.array(_xyz, dtype=np.float32),
                                "quat": np.asarray(_q, dtype=np.float32), "hfov": _hfov})
        print(f"[viplanner] extra stair cameras: {[c['name'] for c in _extra_cams]}")
    _extra_obs = []  # latest (sem, world_xyz) per extra camera, flattened + subsampled
    # MULTICAM (see MULTICAM_CAMERAS): the three cameras besides cam_front, same setup as the extra cameras
    _MULTICAM = _os_check.environ.get("VIPLANNER_MULTICAM") == "1"
    _mc_cams = []
    import collections as _collections
    _mc_pose_hist = _collections.deque(maxlen=6)   # per control step: camera name -> (pos, quat wxyz), newest last
    # VIPLANNER_MC_POSE=legodom (MC_POSE=legodom, user 2026-11-17): camera poses for the fusion from the leg
    # odometry (needs PHYSICS_HZ=500) instead of the simulator's truth; ViPlanner / guidance keep the truth
    # VIPLANNER_POSE=legodom (POSE=legodom, user 2026-11-17): ViPlanner (goal / path in the camera frame)
    # and the guidance logic also use the leg-odometry base position (attitude stays the sim's = ideal IMU;
    # rendering, ground-truth semantics and the fall-out / tip-over checks stay at the truth); implies MC_POSE=legodom
    _POSE_ODOM = _os_check.environ.get("VIPLANNER_POSE") == "legodom"
    _MC_POSE_ODOM = _os_check.environ.get("VIPLANNER_MC_POSE") == "legodom" or _POSE_ODOM
    # ODOM_GHOST (POSE=legodom, user 2026-12-15 "更清楚直觀"): a magenta wireframe dog in the window at the leg
    # odometry's estimate, a red line from the real one to it; ODOM_GHOST=1 on (off by default: user 2026-12-15). Drawn as omni.ui.scene lines over
    # the viewport (UI only: the robot cameras never see them; as debug-draw lines they reached the cameras and the
    # dog, seeing an obstacle in front, stuck on the landing at fear 0.9, 2026-12-15). Moved every 3rd step.
    # STUCK_STEPS=N (user 2026-12-15 "卡太久就重新開始"): the episode ends (STUCK) and the next one starts when the
    # true base has stayed within STUCK_MOVE (default 0.5 m) of where it was over the last N steps; 0 / unset: off
    _STUCK_STEPS = int(_os_check.environ.get("VIPLANNER_STUCK_STEPS") or 0)
    _STUCK_MOVE = float(_os_check.environ.get("VIPLANNER_STUCK_MOVE") or 0.5)
    _ODOM_GHOST = _POSE_ODOM and _os_check.environ.get("VIPLANNER_ODOM_GHOST") == "1" and not _HEADLESS
    _ghost_ui = {}    # "lines": [(sc.Line, a, b) body frame], "err": sc.Line; "off": set up failed

    def _ghost_segs():
        hx, hy, hz = 0.22, 0.10, 0.06                       # Go2 trunk half extents (m)
        box = [np.array([sx * hx, sy * hy, sz * hz]) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
        hips = [np.array([sx * 0.19, sy * 0.12, -hz]) for sx in (-1, 1) for sy in (-1, 1)]
        return ([(box[a], box[b]) for a, b in edges] + [(p, p + np.array([0.0, 0.0, hz - ROBOT_STAND_HEIGHT + 0.03]))
                                                        for p in hips]
                + [(np.array([hx, 0.0, 0.0]), np.array([hx + 0.25, 0.0, 0.0]))])   # heading

    def _draw_odom_ghost(est, truth, quat):
        if "off" in _ghost_ui:
            return
        if not _ghost_ui:
            try:
                from omni.ui import color as cl
                from omni.ui import scene as sc
                from omni.kit.viewport.utility import get_active_viewport_window
                vw = get_active_viewport_window()
                with vw.get_frame("viplanner_odom_ghost"):
                    sv = sc.SceneView()
                    with sv.scene:
                        _ghost_ui["lines"] = [(sc.Line([0, 0, 0], [0, 0, 0], color=cl("#ff33ff"), thickness=3), a, b)
                                              for a, b in _ghost_segs()]
                        _ghost_ui["err"] = sc.Line([0, 0, 0], [0, 0, 0], color=cl("#ff1a1a"), thickness=5)
                vw.viewport_api.add_scene_view(sv)
                _ghost_ui["sv"] = sv
                print("[viplanner] ODOM_GHOST: leg-odometry ghost dog over the viewport (magenta; red = error)")
            except Exception as e:
                _ghost_ui.clear()
                _ghost_ui["off"] = True
                print("[viplanner] WARNING: ODOM_GHOST off, viewport overlay failed:", repr(e))
                return
        lift = np.array([0.0, 0.0, _logic_z_off or 0.0])
        c = np.asarray(est, dtype=np.float64) + lift
        for line, a, b in _ghost_ui["lines"]:
            line.start = (c + quat_rotate_wxyz(quat, a)).tolist()
            line.end = (c + quat_rotate_wxyz(quat, b)).tolist()
        _ghost_ui["err"].start = (np.asarray(truth, dtype=np.float64) + lift).tolist()
        _ghost_ui["err"].end = c.tolist()
    _MC_IMAGE_LAG = int(_os_check.environ.get("VIPLANNER_MC_IMAGE_LAG") or 3)   # control steps (3 measured 2026-11-17, CONTROL_HZ=50)
    if _MULTICAM:
        if ROBOT != "growin":
            raise ValueError("VIPLANNER_MULTICAM=1 needs ROBOT=growin (the cameras of 'cameras 1.xacro')")
        for _name, _xyz, _rpy, _hfov, _rng in MULTICAM_CAMERAS:
            _cam = Camera(prim_path=f"/World/DogMC_{_name}", name=f"dog_mc_{_name}", resolution=(640, 360))
            _cam.initialize()
            _cam.set_horizontal_aperture(horizontal_aperture)
            _cam.set_focal_length(horizontal_aperture / (2 * math.tan(math.radians(_hfov) / 2)))
            _cam.set_clipping_range(near_distance=CAMERA_NEAR_CLIP, far_distance=CAMERA_FAR_CLIP or 20.0)
            _cam.add_distance_to_image_plane_to_frame()
            _r, _p, _y = _rpy  # URDF rpy -> wxyz, R = Rz(y) Ry(p) Rx(r)
            _q = quat_mul_wxyz(quat_mul_wxyz(
                np.array([math.cos(_y / 2), 0.0, 0.0, math.sin(_y / 2)], dtype=np.float32),
                np.array([math.cos(_p / 2), 0.0, math.sin(_p / 2), 0.0], dtype=np.float32)),
                np.array([math.cos(_r / 2), math.sin(_r / 2), 0.0, 0.0], dtype=np.float32))
            _mc_cams.append({"name": _name, "cam": _cam, "pos": np.array(_xyz, dtype=np.float32),
                             "quat": np.asarray(_q, dtype=np.float32), "hfov": _hfov, "range": _rng})
        print(f"[viplanner] MULTICAM: cam_front (level, depth {MULTICAM_FRONT_RANGE[0]}-{MULTICAM_FRONT_RANGE[1]} m) "
              f"+ {[c['name'] for c in _mc_cams]}")
    for _ in range(10):
        await app.next_update_async()

    # --- data collection setup (for offline fine-tuning on this scene) ---
    collecting = collect_data_dir is not None and collect_episodes > 0
    if collecting:
        import os as _os
        from PIL import Image as _PILImage
        _depth_dir = _os.path.join(collect_data_dir, "depth")
        _sem_dir = _os.path.join(collect_data_dir, "semantics")
        _os.makedirs(_depth_dir, exist_ok=True)
        _os.makedirs(_sem_dir, exist_ok=True)
        # VIPLANNER_SAVE_RGB=1 (SAVE_RGB=1 in run_stair_usd.sh): also save the camera's colour image as
        # rgb/N.png (same index as depth/semantics) -- input for testing Mask2Former offline.
        _save_rgb = _os.environ.get("VIPLANNER_SAVE_RGB") == "1"
        _rgb_dir = _os.path.join(collect_data_dir, "rgb")
        if _save_rgb:
            _os.makedirs(_rgb_dir, exist_ok=True)
        _extrinsic_path = _os.path.join(collect_data_dir, "camera_extrinsic.txt")
        # Truncate up front instead of relying on the per-sample write below being append-only onto
        # an already-clean file. Confirmed via a real run: a killed/restarted collection run (e.g.
        # after fixing an unrelated bug mid-collection) leaves stale rows at the top of this file
        # from the aborted attempt, while depth/N.npy and semantics/N.png get cleanly overwritten
        # by the restart (same filenames, same _sample_idx starting back at 0) -- silently
        # misaligning every extrinsic row against the wrong image from then on, surfacing much
        # later as an opaque IndexError deep in PlannerDataGenerator during training, not here.
        open(_extrinsic_path, "w").close()
        _sample_idx = 0
        # proprio.npz (user 2026-11-25, offline depth-geometry check of Mask2Former with leg FK): per sample
        # the joint angles / torques, base orientation (the IMU) and the leg odometry's planted feet, same
        # index as depth/N.npy; base_pos is the truth, for scoring only. Rewritten every 25 samples.
        _proprio_path = _os.path.join(collect_data_dir, "proprio.npz")
        _proprio = {}
        # fx,fy,cx,cy match reproject_depth_to_world's own pinhole model exactly, so the training
        # pipeline's geometry (loaded from this file) is consistent with what generated the
        # semantic images in the first place. Two identical rows: depth_suffix=sem_suffix="" means
        # PlannerDataGenerator reads intrinsics for both from the same file, but it still expects
        # two rows (one per camera, even when they're the same physical camera here).
        _cx, _cy = CAMERA_RES[0] / 2.0, CAMERA_RES[1] / 2.0
        _fx = CAMERA_RES[0] / (2 * math.tan(math.radians(CAMERA_HFOV_DEG) / 2))
        _fy = _fx
        _p_row = f"{_fx},0,{_cx},0,0,{_fy},{_cy},0,0,0,1,0"
        with open(_os.path.join(collect_data_dir, "intrinsics.txt"), "w") as f:
            f.write(_p_row + "\n" + _p_row + "\n")
        print(f"[viplanner] DATA COLLECTION mode: saving to {collect_data_dir}, {collect_episodes} episodes")
    # MULTICAM collection (user 2026-11-17): every sample also keeps all four cameras' raw data, for the
    # offline Mask2Former + 3D fusion that builds the training set (training_data/tools/build_multicam_dataset.py):
    #   <collect_dir>/multicam/<cam>/rgb/N.png, depth/N.png (uint16 mm, 0 = no depth: outside the xacro range),
    #   sem_gt/N.png (ground-truth semantics, ViPlanner colours), poses.txt (world tx,ty,tz,qx,qy,qz,qw per N,
    #   camera axes +X forward / +Y left / +Z up); multicam/episodes.txt (N,episode); multicam/cameras.json.
    _mc_root = None
    if collecting and _MULTICAM:
        import json as _json
        _mc_root = _os.path.join(collect_data_dir, "multicam")
        _mc_meta = {"front": {"xyz": [float(v) for v in CAMERA_LOCAL_POS], "quat_wxyz": [float(v) for v in CAMERA_LOCAL_QUAT_WXYZ],
                              "hfov": CAMERA_HFOV_DEG, "range": list(MULTICAM_FRONT_RANGE), "res": list(CAMERA_RES)}}
        for _c in _mc_cams:
            _mc_meta[_c["name"]] = {"xyz": [float(v) for v in _c["pos"]], "quat_wxyz": [float(v) for v in _c["quat"]],
                                    "hfov": _c["hfov"], "range": list(_c["range"]), "res": [640, 360]}
        for _n in _mc_meta:
            for _sub in ("rgb", "depth", "sem_gt"):
                _os.makedirs(_os.path.join(_mc_root, _n, _sub), exist_ok=True)
            open(_os.path.join(_mc_root, _n, "poses.txt"), "w").close()   # truncate, as camera_extrinsic.txt
            open(_os.path.join(_mc_root, _n, "poses_lags.txt"), "w").close()
        open(_os.path.join(_mc_root, "episodes.txt"), "w").close()
        with open(_os.path.join(_mc_root, "cameras.json"), "w") as f:
            _json.dump(_mc_meta, f, indent=1)

    def _save_multicam_sample(idx, ep, front_depth, front_pos, front_quat_xyzw, front_sem_gt, gt_aabbs):
        def _lagged(name, k):
            h = _mc_pose_hist[max(0, len(_mc_pose_hist) - 1 - k)][name]
            return h[0], wxyz_to_xyzw(h[1])

        def _save(name, rgba, depth, pos, quat_xyzw, sem_gt):
            d = _os.path.join(_mc_root, name)
            # poses.txt: the pose VIPLANNER_MC_IMAGE_LAG control steps back (what the image shows);
            # poses_lags.txt: lags 0..5 side by side, to check that choice offline
            pos, quat_xyzw = _lagged(name, _MC_IMAGE_LAG)
            with open(_os.path.join(d, "poses_lags.txt"), "a") as f:
                f.write(",".join(",".join(f"{v}" for v in np.concatenate(_lagged(name, k))) for k in range(6)) + "\n")
            if rgba is not None and getattr(rgba, "ndim", 0) == 3:
                _PILImage.fromarray(np.asarray(rgba)[..., :3].astype(np.uint8)).save(_os.path.join(d, "rgb", f"{idx}.png"))
            mm = np.where(np.isfinite(depth), np.clip(depth * 1000.0, 0, 65535), 0).astype(np.uint16)
            _PILImage.fromarray(mm).save(_os.path.join(d, "depth", f"{idx}.png"))
            _PILImage.fromarray(sem_gt).save(_os.path.join(d, "sem_gt", f"{idx}.png"))
            with open(_os.path.join(d, "poses.txt"), "a") as f:
                f.write(f"{pos[0]},{pos[1]},{pos[2]},{quat_xyzw[0]},{quat_xyzw[1]},{quat_xyzw[2]},{quat_xyzw[3]}\n")
        try:
            _save("front", camera.get_rgba(), front_depth, front_pos, front_quat_xyzw, front_sem_gt)
            for c in _mc_cams:
                lo, hi = c["range"]
                dep = np.asarray(c["cam"].get_depth(), dtype=np.float32)
                dep = np.where((dep >= lo) & (dep <= hi), dep, np.inf).astype(np.float32)
                lp, lq = _lagged(c["name"], _MC_IMAGE_LAG)
                sem_gt, _ = semantic_color_image_with_points(dep, lp, lq, gt_aabbs, c["hfov"])
                _save(c["name"], c["cam"].get_rgba(), dep, lp, lq, sem_gt)
            with open(_os.path.join(_mc_root, "episodes.txt"), "a") as f:
                f.write(f"{idx},{ep}\n")
        except Exception as e:
            print("[viplanner] WARNING: multicam sample save failed:", repr(e))

    # --- NOW it's safe to touch CUDA/torch: PhysX already has the GPU ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("[viplanner] device:", device)

    from viplanner_bridge_isaacsim import VIPlannerAlgo
    from camera_semantics_lab import (
        build_lab_aabbs, semantic_color_image_with_points, reproject_depth_to_world, depth_from_aabbs,
        SEG_ID_WALL, SEG_ID_STAIRS, SEG_ID_FLOOR, SEG_ID_RAILING,
    )
    # Real-hardware feasibility test, per explicit user request ("我要它實機也可以" -> "好試試看"):
    # this is viplanner_core's OWN real-deployment path (see that module's docstring) -- a pure
    # depth-only floor/obstacle classifier with no scene ground truth and no learned model, meant
    # to drop straight into VIPlannerAlgo.plan_dual in place of the ground-truth semantic_camera
    # this sim otherwise uses. Toggled by env var so the existing ground-truth path (which all the
    # other control-loop logic below -- wall-repulsion, virtual edge walls, seeking_stairs -- still
    # uses regardless of this flag, since this test is only about whether the NETWORK can navigate
    # from this input, not yet about porting every safety net) stays the default.
    _USE_GEOMETRIC_SEMANTIC = _os_check.environ.get("VIPLANNER_USE_GEOMETRIC_SEMANTIC") == "1"
    # Phase 1/2 of the real-robot plan (explicit user request, 2026-10-02): depth-only floor / stairs /
    # obstacle semantics from geometric_semantic_v2.py (no aabbs), referenced to the feet via leg
    # forward kinematics. Replaces `sem` (ViPlanner's input + what data collection saves) only; the
    # control-loop guidance / safety logic still reads aabbs until phase 3.
    _USE_GEO_V2 = _os_check.environ.get("VIPLANNER_GEOMETRIC_SEMANTIC_V2") == "1"
    # VIPLANNER_M2F=1 (M2F=1 in run_stair_usd.sh): `sem` comes from Mask2Former on the camera's colour
    # image, via training_data/tools/m2f_server.py running on the host. Like GEO_V2 it replaces
    # ViPlanner's input (+ saved data + /go2/semantic_view) only; guidance / safety still read aabbs.
    # VIPLANNER_M2F=ros (M2F=ros, user request 2026-11-03): the same, but over ROS2 topics instead of
    # HTTP -- this loop publishes /camera/rgb (+ /camera/depth, /viplanner/waypoints), the host runs
    # m2f_worker.py + m2f_ros_bridge.py (-> /segmentation/raw) and semantic_traversability_filter.py
    # (traversability policy -> /segmentation/filtered), and the class-ID map coming back on
    # /segmentation/filtered is turned into ViPlanner colours here. Each replan tick waits for the
    # segmentation of its own frame (matched by header stamp), like the blocking HTTP call.
    _M2F_ROS = _os_check.environ.get("VIPLANNER_M2F") == "ros"
    # per-stage timing of a replan tick (user request 2026-11-03: where do the ~270 ms go?), printed
    # every 25 replans as mean ms per stage
    _prof = {"n": 0, "_t": 0.0}

    def _lap(name):
        _t = time.perf_counter()
        _prof[name] = _prof.get(name, 0.0) + _t - _prof["_t"]
        _prof["_t"] = _t

    def _prof_report(step):
        _prof["n"] += 1
        if _prof["n"] % 25 == 0:
            _parts = {k: v for k, v in _prof.items() if k not in ("n", "_t")}
            print(f"[viplanner] replan timing (mean ms over 25, step {step}): total {1000 * sum(_parts.values()) / 25:.0f} | "
                  + " ".join(f"{k} {1000 * v / 25:.0f}" for k, v in _parts.items()))
            for k in _parts:
                _prof[k] = 0.0

    _FEAR_STOP = float(_os_check.environ.get("VIPLANNER_FEAR_STOP") or 0.0)
    FEAR_STOP_CLEAR_TICKS = 10  # replans (~1.6 s) in a row without a stop reason before FEAR_STOP lets go
    _fear_stop_state = {"latched": False, "clear": 0, "scan": None}
    _POLICY_DEPTH_WALL = _M2F_ROS and _os_check.environ.get("VIPLANNER_POLICY_DEPTH_WALL") == "1"
    # VIPLANNER_M2F_ASYNC=1 (M2F_ASYNC=1, user request 2026-11-03: no hitch at every replan): publish the
    # frame and use the newest segmentation that has come back (normally the previous replan's frame,
    # ~0.16 s old) instead of waiting ~90 ms for this frame's -- runs are then no longer repeatable.
    _M2F_ASYNC = _M2F_ROS and _os_check.environ.get("VIPLANNER_M2F_ASYNC") == "1"
    # VIPLANNER_NAV_STACK=1 (NAV=1, route 1, user decision 2026-11-04): publish IMU / clock / gray /
    # depth / camera_info for the Jazzy nav stack (elevation_mapping_cupy + OpenVINS, see nav_ros_io.py)
    # and read back /vio/odom + /elevation/height. VIPLANNER_POSE=vio: the guidance logic uses the VIO
    # base pose instead of the sim's (the camera is still placed with the true pose -- it renders the
    # world, it does not estimate anything). Until VIO has initialised the true pose is used.
    _NAV_STACK = _os_check.environ.get("VIPLANNER_NAV_STACK") == "1"
    _POSE_VIO = _NAV_STACK and _os_check.environ.get("VIPLANNER_POSE") == "vio"
    # VIPLANNER_OBSTACLE=elevation: wall repulsion + edge safety from the elevation map, not the aabbs
    _OBST_ELEV = _NAV_STACK and _os_check.environ.get("VIPLANNER_OBSTACLE") == "elevation"
    # control steps: ~17 / ~8 Hz sim time at CONTROL_HZ=50 (was 2 / 4; lowered with PHYSICS_HZ 500 -> 200
    # when the sim ran at ~9 fps, user 2026-11-04)
    NAV_GRAY_EVERY, NAV_DEPTH_EVERY = 3, 6
    # OpenVINS' static init needs the robot to stand still for its init window and then start moving
    # (the jerk is the trigger). The robot turned on the spot from step 1, and OpenVINS initialised in
    # mid-turn with gravity wrong (z ran off at ~2 g, 2026-11-04) -> stand still this long first, like a
    # real robot standing after boot.
    # A fixed hold at the start was not enough: OpenVINS often had no features yet by its end, and
    # it cannot init while the robot keeps moving ("no accel jerk detected, platform moving too much").
    NAV_HOLD_STEPS = 150   # 3 s
    NAV_WAIT_MAX_STEPS = 2000   # give up waiting for VIO after this (pose falls back to the sim's)
    _nav_io = None
    _USE_M2F = _os_check.environ.get("VIPLANNER_M2F") == "1" or _M2F_ROS
    _m2f_url = _os_check.environ.get("VIPLANNER_M2F_URL") or "http://127.0.0.1:8765/seg"
    _m2f_stat = {"ok": 0, "fail": 0, "ms": 0.0}
    _m2f_ros = {}  # node, publishers, latest filtered message (set up with the rviz publishers below)
    if _SCENE_PERCEP and not _M2F_ROS:
        raise RuntimeError("VIPLANNER_SCENE_SRC=perception needs M2F=ros (scene_perception_node.py reads /segmentation/filtered)")
    if _M2F_ROS:
        from viplanner.config.viplanner_sem_meta import VIPLANNER_SEM_META as _VIP_META
        _m2f_ros["id_color"] = np.zeros((256, 3), dtype=np.uint8)  # unknown IDs -> black ("static")
        # obstacle classes (top loss): only pixels the policy turned INTO one of these count as denied --
        # a "relabel" to floor changes pixels too but must not get a fake wall (2026-11-04)
        _m2f_ros["is_obstacle"] = np.zeros(256, dtype=bool)
        _top_loss = max(_d["loss"] for _d in _VIP_META)
        for _i, _d in enumerate(_VIP_META):
            _m2f_ros["id_color"][_i] = _d["color"]
            _m2f_ros["is_obstacle"][_i] = _d["loss"] >= _top_loss
        # ground-truth colour -> ViPlanner ID for /segmentation/gt (unknown colours -> "static")
        _m2f_ros["color_id"] = {(int(_d["color"][0]) << 16) | (int(_d["color"][1]) << 8) | int(_d["color"][2]): _i
                                for _i, _d in enumerate(_VIP_META)}
        _m2f_ros["static_id"] = next(_i for _i, _d in enumerate(_VIP_META) if _d["name"] == "static")
        _m2f_ros["name_id"] = {_d["name"]: _i for _i, _d in enumerate(_VIP_META)}

    def _isaac_semantic_ids():
        """Isaac Sim semantic_segmentation of the dog camera -> ViPlanner class IDs (H x W uint8): each
        annotator ID's "class" label is a ViPlanner class name; unlabelled (the robot, the sky) and unknown
        names -> "background" (since the finer labels, "static" is a real class: small objects).
        None if the annotator has no frame yet."""
        _ss = camera.get_current_frame().get("semantic_segmentation")
        if not _ss or _ss.get("data") is None or np.asarray(_ss["data"]).ndim < 2:
            return None
        _d = np.asarray(_ss["data"])
        _d = _d[..., 0] if _d.ndim == 3 else _d
        _lut = np.full(int(_d.max()) + 1, _m2f_ros["name_id"]["background"], dtype=np.uint8)
        for _k, _v in (_ss.get("info", {}).get("idToLabels") or {}).items():
            _name = str(_v.get("class", "") if isinstance(_v, dict) else _v).split(",")[0].strip().lower()
            if int(_k) < len(_lut) and _name in _m2f_ros["name_id"]:
                _lut[int(_k)] = _m2f_ros["name_id"][_name]
        return _lut[_d.astype(np.int64)]

    def _m2f_segment_ros(fallback):
        """Publish the camera frame on /camera/rgb and wait for its /segmentation/filtered (ViPlanner
        class IDs) -> ViPlanner colour image; `fallback` if it does not come back in time."""
        import array as _array
        import time as _time
        import rclpy as _rclpy
        from sensor_msgs.msg import Image as _Image
        try:
            if "node" not in _m2f_ros:
                raise RuntimeError("ROS2 node not set up")
            _rgba = camera.get_rgba()
            if _rgba is None or getattr(_rgba, "ndim", 0) != 3:
                raise RuntimeError("no rgb frame yet")
            _rgb = np.ascontiguousarray(np.asarray(_rgba)[..., :3].astype(np.uint8))
            _h, _w = _rgb.shape[:2]
            _node = _m2f_ros["node"]
            _msg = _Image()
            _msg.header.stamp = _node.get_clock().now().to_msg()
            _msg.header.frame_id = "go2_camera"
            _msg.height, _msg.width, _msg.encoding, _msg.is_bigendian, _msg.step = _h, _w, "rgb8", 0, _w * 3
            _msg.data = _array.array("B", _rgb.tobytes())
            _stamp = (_msg.header.stamp.sec, _msg.header.stamp.nanosec)
            _t0 = _time.time()
            _m2f_ros["rgb_pub"].publish(_msg)
            _sync = _m2f_ros.get("sync")
            if _sync is not None and "pose_pub" in _m2f_ros:
                # /camera/pose (world, camera axes +X forward / +Y left / +Z up) + /camera/depth_sync
                # (32FC1, 2x2-subsampled, distance to the image plane) of this frame, same stamp as /camera/rgb
                from geometry_msgs.msg import PoseStamped as _PoseStampedMsg
                _d, _cp, _cq = _sync
                _pmsg = _PoseStampedMsg()
                _pmsg.header.stamp, _pmsg.header.frame_id = _msg.header.stamp, "world"
                _pmsg.pose.position.x, _pmsg.pose.position.y, _pmsg.pose.position.z = map(float, _cp[:3])
                (_pmsg.pose.orientation.w, _pmsg.pose.orientation.x,
                 _pmsg.pose.orientation.y, _pmsg.pose.orientation.z) = map(float, _cq[:4])
                _m2f_ros["pose_pub"].publish(_pmsg)
                if "pose_odom_pub" in _m2f_ros:
                    _po = _PoseStampedMsg()
                    _po.header, _po.pose.orientation = _pmsg.header, _pmsg.pose.orientation
                    _po.pose.position.x, _po.pose.position.y, _po.pose.position.z = map(float, _m2f_ros["cam_odom_pos"][:3])
                    _m2f_ros["pose_odom_pub"].publish(_po)
                _m2f_ros["last_stamp"] = _msg.header.stamp
                _dsub = np.ascontiguousarray(np.asarray(_d, dtype=np.float32)[::2, ::2])
                _dmsg = _Image()
                _dmsg.header = _msg.header
                _dmsg.height, _dmsg.width = _dsub.shape
                _dmsg.encoding, _dmsg.is_bigendian, _dmsg.step = "32FC1", 0, _dsub.shape[1] * 4
                _dmsg.data = _array.array("B", _dsub.tobytes())
                _m2f_ros["depth_sync_pub"].publish(_dmsg)
                if _m2f_ros.get("feet_height") is not None:
                    from geometry_msgs.msg import PointStamped as _PointStampedMsg
                    _fmsg = _PointStampedMsg()
                    _fmsg.header.stamp, _fmsg.header.frame_id = _msg.header.stamp, "go2_camera"
                    _fmsg.point.z = _m2f_ros["feet_height"]
                    _m2f_ros["feet_height_pub"].publish(_fmsg)
            if _sync is not None and "mc_rgb_pub" in _m2f_ros:
                from geometry_msgs.msg import Pose as _PoseMsg, PoseArray as _PoseArrayMsg
                _lag = _mc_pose_hist[max(0, len(_mc_pose_hist) - 1 - _MC_IMAGE_LAG)]
                _names = ["front"] + [c["name"] for c in _mc_cams]
                _rgbs, _deps = [_rgb], [np.asarray(_sync[0], dtype=np.float32)]
                for c in _mc_cams:
                    _ra = c["cam"].get_rgba()
                    _rgbs.append(np.asarray(_ra)[..., :3].astype(np.uint8) if _ra is not None and getattr(_ra, "ndim", 0) == 3
                                 else np.zeros_like(_rgb))
                    _dc = np.asarray(c["cam"].get_depth(), dtype=np.float32)
                    _deps.append(np.where((_dc >= c["range"][0]) & (_dc <= c["range"][1]), _dc, np.inf))
                _stack = np.ascontiguousarray(np.concatenate(_rgbs, axis=0))
                # layout of the stack (cameras differ: D457 640x400 @ 90 deg, D435 640x360 @ 69.4 deg), read by the node
                _layout = "multicam:" + ",".join(
                    f"{_nm}={r.shape[1]}x{r.shape[0]}@{_hf}" for _nm, r, _hf in
                    zip(_names, _rgbs, [CAMERA_HFOV_DEG] + [c["hfov"] for c in _mc_cams]))
                _rmsg = _Image()
                _rmsg.header.stamp, _rmsg.header.frame_id = _msg.header.stamp, _layout
                _rmsg.height, _rmsg.width, _rmsg.encoding, _rmsg.is_bigendian = _stack.shape[0], _stack.shape[1], "rgb8", 0
                _rmsg.step = _stack.shape[1] * 3
                _rmsg.data = _array.array("B", _stack.tobytes())
                _dstack = np.ascontiguousarray(np.concatenate([d[::2, ::2] for d in _deps], axis=0).astype(np.float32))
                _dm = _Image()
                _dm.header.stamp, _dm.header.frame_id = _msg.header.stamp, _layout
                _dm.height, _dm.width, _dm.encoding, _dm.is_bigendian = _dstack.shape[0], _dstack.shape[1], "32FC1", 0
                _dm.step = _dstack.shape[1] * 4
                _dm.data = _array.array("B", _dstack.tobytes())
                _pa = _PoseArrayMsg()
                _pa.header.stamp, _pa.header.frame_id = _msg.header.stamp, "world"
                for _nm in _names:
                    _pp, _qq = _lag[_nm]
                    _po = _PoseMsg()
                    _po.position.x, _po.position.y, _po.position.z = map(float, _pp[:3])
                    _po.orientation.w, _po.orientation.x, _po.orientation.y, _po.orientation.z = map(float, _qq[:4])
                    _pa.poses.append(_po)
                _m2f_ros["mc_pose_pub"].publish(_pa)
                _m2f_ros["mc_depth_pub"].publish(_dm)
                _m2f_ros["mc_rgb_pub"].publish(_rmsg)
            _gids = _isaac_semantic_ids() if _isaac_sem else None
            if "gt_pub" in _m2f_ros and _gids is not None:
                _gmsg = _Image()
                _gmsg.header = _msg.header
                _gmsg.height, _gmsg.width, _gmsg.encoding, _gmsg.is_bigendian = _gids.shape[0], _gids.shape[1], "mono8", 0
                _gmsg.step = _gids.shape[1]
                _gmsg.data = _array.array("B", _gids.tobytes())
                _m2f_ros["gt_pub"].publish(_gmsg)
            elif "gt_pub" in _m2f_ros and fallback is not None:
                # user 2026-11-10: the ground-truth semantics of the same frame (same stamp), as class IDs,
                # for seg_overlay_view.py's /go2/seg_overlay_gt next to the Swin-L / Swin-S views
                _g = np.asarray(fallback, dtype=np.uint8)[..., :3]
                if _g.shape[:2] != (_h, _w):
                    _g = _g[np.arange(_h) * _g.shape[0] // _h][:, np.arange(_w) * _g.shape[1] // _w]
                _key = (_g[..., 0].astype(np.int32) << 16) | (_g[..., 1].astype(np.int32) << 8) | _g[..., 2]
                _u, _inv = np.unique(_key, return_inverse=True)
                _lut = np.array([_m2f_ros["color_id"].get(int(_k), _m2f_ros["static_id"]) for _k in _u], dtype=np.uint8)
                _gmsg = _Image()
                _gmsg.header = _msg.header
                _gmsg.height, _gmsg.width, _gmsg.encoding, _gmsg.is_bigendian, _gmsg.step = _h, _w, "mono8", 0, _w
                _gmsg.data = _array.array("B", _lut[_inv.reshape(_h, _w)].tobytes())
                _m2f_ros["gt_pub"].publish(_gmsg)
            if _M2F_ASYNC:
                for _ in range(50):  # take whatever has arrived, don't wait
                    if not _rclpy.spin_once(_node, timeout_sec=0.0) and _m2f_ros.get("filtered") is not None:
                        break
                _f = _m2f_ros.get("filtered")
                if _f is None:
                    raise RuntimeError("no /segmentation/filtered yet")
                _stamp = (_f.header.stamp.sec, _f.header.stamp.nanosec)
            else:
                while _time.time() - _t0 < 5.0:
                    _rclpy.spin_once(_node, timeout_sec=0.01)
                    _f = _m2f_ros.get("filtered")
                    if _f is not None and (_f.header.stamp.sec, _f.header.stamp.nanosec) == _stamp:
                        break
                else:
                    raise TimeoutError("no /segmentation/filtered for this frame within 5 s")
            if (_f.height, _f.width, _f.encoding) != (_h, _w, "mono8"):
                raise RuntimeError(f"unexpected segmentation {_f.width}x{_f.height} {_f.encoding}")
            _ids = np.frombuffer(_f.data, dtype=np.uint8).reshape(_h, _f.step)[:, :_w]
            # share of the frame the traversability policy relabelled (raw vs filtered of the same frame;
            # the raw one goes out before the filter's) -- gates FEAR_STOP
            _r = _m2f_ros.get("raws", {}).get(_stamp)
            _m2f_ros["denied_frac"] = 0.0
            _m2f_ros["denied_mask"] = None
            _m2f_ros["raw_color"] = None
            if _r is not None:
                _raw_ids = np.frombuffer(_r.data, dtype=np.uint8).reshape(_h, _r.step)[:, :_w]
                _m2f_ros["raw_color"] = _m2f_ros["id_color"][_raw_ids]   # /go2/semantic_view: before the policy
                _m2f_ros["denied_mask"] = (_raw_ids != _ids) & _m2f_ros["is_obstacle"][_ids]
                _m2f_ros["denied_frac"] = float(_m2f_ros["denied_mask"].mean())
            _m2f_stat["ok"] += 1
            _m2f_stat["ms"] += (_time.time() - _t0) * 1000.0
            if _m2f_stat["ok"] % 200 == 0:
                print(f"[viplanner] m2f (ros): {_m2f_stat['ok']} frames, mean {_m2f_stat['ms'] / _m2f_stat['ok']:.0f} ms "
                      f"round trip, {_m2f_stat['fail']} failed")
            if "mc_rgb_pub" in _m2f_ros:
                # the fused depth goes out just before the fused classes, so it is normally here already
                _m2f_ros["fused_depth_now"] = None
                _t1 = _time.time()
                while _time.time() - _t1 < 0.5:
                    _fdm = _m2f_ros.get("fused_depths", {}).get(_stamp)
                    if _fdm is not None:
                        _m2f_ros["fused_depth_now"] = np.frombuffer(_fdm.data, dtype=np.float32).reshape(
                            _fdm.height, _fdm.step // 4)[:, :_fdm.width].copy()
                        break
                    _rclpy.spin_once(_node, timeout_sec=0.01)
                else:
                    print("[viplanner] WARNING: no /multicam/fused_depth for this frame, ViPlanner keeps cam_front's depth")
            return _m2f_ros["id_color"][_ids]
        except Exception as e:
            _m2f_stat["fail"] += 1
            if _m2f_stat["fail"] <= 3 or _m2f_stat["fail"] % 200 == 0:
                print(f"[viplanner] WARNING: m2f (ros) failed ({_m2f_stat['fail']}x), using ground-truth "
                      f"semantics for this frame:", repr(e))
            _m2f_ros["raw_color"] = None
            return fallback

    def _m2f_segment(fallback, cam=None):
        """Mask2Former semantic colour image for the current camera frame; `fallback` if unavailable."""
        import time as _time
        import urllib.request as _url
        if _M2F_ROS:
            # the ROS2 pipeline serves the main camera only (extra stair cameras: no Mask2Former)
            return _m2f_segment_ros(fallback) if cam is None else fallback
        try:
            _rgba = (cam or camera).get_rgba()
            if _rgba is None or getattr(_rgba, "ndim", 0) != 3:
                raise RuntimeError("no rgb frame yet")
            _rgb = np.ascontiguousarray(np.asarray(_rgba)[..., :3].astype(np.uint8))
            _h, _w = _rgb.shape[:2]
            _t0 = _time.time()
            _req = _url.Request(_m2f_url, data=_rgb.tobytes(), headers={"X-H": str(_h), "X-W": str(_w)})
            with _url.build_opener(_url.ProxyHandler({})).open(_req, timeout=5.0) as _r:
                _out = np.frombuffer(_r.read(), dtype=np.uint8).reshape(_h, _w, 3).copy()
            _m2f_stat["ok"] += 1
            _m2f_stat["ms"] += (_time.time() - _t0) * 1000.0
            if _m2f_stat["ok"] % 200 == 0:
                print(f"[viplanner] m2f: {_m2f_stat['ok']} frames, mean {_m2f_stat['ms'] / _m2f_stat['ok']:.0f} ms "
                      f"round trip, {_m2f_stat['fail']} failed")
            return _out
        except Exception as e:
            _m2f_stat["fail"] += 1
            if _m2f_stat["fail"] <= 3 or _m2f_stat["fail"] % 200 == 0:
                print(f"[viplanner] WARNING: m2f request failed ({_m2f_stat['fail']}x), using ground-truth "
                      f"semantics for this frame:", repr(e))
            return fallback

    if _M2F_ROS:
        print("[viplanner] semantics from Mask2Former over ROS2: /camera/rgb -> /segmentation/filtered")
    elif _USE_M2F:
        print("[viplanner] semantics from Mask2Former server:", _m2f_url)
    _leg_odom = None
    if LEG_URDF:
        try:
            from leg_odometry import LegHeightOdometry, rotation_vector
            _leg_odom = LegHeightOdometry(LEG_URDF, foot_meshes=LEG_FOOT_MESHES, settle_ticks=LEG_SETTLE_TICKS,
                                          contact_force=LEG_CONTACT_FORCE, still_vel=LEG_STILL_VEL)
            print("[viplanner] leg odometry from", LEG_URDF)
        except Exception as _e:
            print("[viplanner] WARNING: leg odometry unavailable:", repr(_e))
    # VIPLANNER_HEIGHT=odom: GUIDANCE=perception takes the feet height from leg odometry instead of
    # the simulator (what the real robot has to do); default "truth" until the estimate is trusted
    _HEIGHT_FROM_ODOM = _os_check.environ.get("VIPLANNER_HEIGHT", "truth") == "odom"
    _legodom_dump_path = None
    if _os_check.environ.get("VIPLANNER_LEGODOM_DUMP"):
        _legodom_dump_path = f"{CONTAINER_HOME}/training_data/legodom/{_os_check.environ['VIPLANNER_LEGODOM_DUMP']}"
        _os_check.makedirs(_os_check.path.dirname(_legodom_dump_path), exist_ok=True)
    if _HEIGHT_FROM_ODOM and _leg_odom is None:
        raise RuntimeError("VIPLANNER_HEIGHT=odom needs a leg URDF for this robot (LEG_URDF)")
    if GUIDANCE == "perception":
        # stair_map.StairMap (2026-10-14, user: "改成樓梯地圖"): every flight seen is kept in a map and
        # the next one is picked from it; stair_perception.StairSeeker (frame-by-frame) is the old one
        from stair_map import StairMap
        _stair_seeker = StairMap()
        _percep_state = "none"
        _PERCEP_CLIMB_GAP = 0.8  # m, goal this far above the feet = on another level -> look for stairs
        _PERCEP_ODOM_REL_ERR = 0.10  # leg odometry error per metre of height travelled (HEIGHT=odom)
        # VIPLANNER_PERCEP_DUMP=<dir name under training_data> saves frames for offline debugging
        _percep_dump_dir = _os_check.environ.get("VIPLANNER_PERCEP_DUMP")
        if _percep_dump_dir:
            _percep_dump_dir = f"{CONTAINER_HOME}/training_data/{_percep_dump_dir}"
            _os_check.makedirs(_percep_dump_dir, exist_ok=True)
        _PERCEP_DESCEND_MAX_VX = 0.3  # m/s cap while heading down a flight (gait threshold is ~0.24)
        _PERCEP_LEVEL_TICKS = 12  # replan ticks of level body needed before trusting "arrived on the goal's level"
    # VIPLANNER_PROXY_DEPTH=1 (2026-10-06, combine_without_BlendersWall scene): the visible geometry is a
    # NuRec Gaussian splat, which Isaac Sim 5.1 renders but leaves out of the depth output -- so depth is
    # ray-cast from the scene's collision-proxy aabbs instead of read from the camera.
    _USE_PROXY_DEPTH = _os_check.environ.get("VIPLANNER_PROXY_DEPTH") == "1"

    def _get_depth(cam_pos, cam_quat_wxyz):
        if _USE_PROXY_DEPTH:
            return depth_from_aabbs(CAMERA_RES[0], CAMERA_RES[1], cam_pos, wxyz_to_xyzw(cam_quat_wxyz), aabbs,
                                    CAMERA_HFOV_DEG, CAMERA_NEAR_CLIP)
        return camera.get_depth()
    # Explicit user request (2026-10-02): simulate real-robot sensor/compute rates instead of the
    # lock-step "grab depth, build semantics, plan" every REPLAN_EVERY_N_STEPS. VIPLANNER_RATES="d,s,p"
    # (Hz, SIMULATION time): depth frames at d, semantics at s (from the latest depth frame and the
    # pose it was captured at), ViPlanner at p using the latest depth + latest -- possibly older --
    # semantics, the way an asynchronous sensor / segmentation / planner pipeline sees them.
    # Unset -> unchanged lock-step behaviour. Not meant for data collection (a sample's semantics
    # would not match its depth).
    # Explicit user request (2026-10-02): "ghost dog" -- judge ViPlanner's paths without the gait as a
    # variable. Everything up to the final smoothed (vx, wz) command runs unchanged (ViPlanner, the
    # planning_goal guidance, wall push, stall recovery); instead of the gait policy executing that
    # command, the base is moved kinematically: yaw += wz*dt, xy += vx*dt along the heading, body kept
    # level, height = ground under it (physics raycast) + GHOST_BASE_HEIGHT, legs held in the default
    # stance. Actual path + every planned path are saved per episode to VIPLANNER_GHOST_LOG.
    _GHOST = _os_check.environ.get("VIPLANNER_GHOST") == "1"
    # explicit user request ("幽靈狗我們飄高一些"): float height above the ground is configurable
    _ghost_h = float(_os_check.environ.get("VIPLANNER_GHOST_HEIGHT") or ROBOT_STAND_HEIGHT)
    # how far the true base rides above the 0.30 m the guidance logic assumes (see ROBOT_LOGIC_Z_OFFSET)
    _logic_z_off = (_ghost_h if _GHOST else ROBOT_STAND_HEIGHT) - GHOST_BASE_HEIGHT
    _ghost_log_dir = None
    if _GHOST:
        import time as _time_mod
        import carb
        from omni.physx import get_physx_scene_query_interface
        _ghost_sq = get_physx_scene_query_interface()
        _ghost_log_dir = _os_check.environ.get("VIPLANNER_GHOST_LOG") or \
            f"/home/isaacsim/training_data/ghost_logs/{_time_mod.strftime('%Y%m%d_%H%M%S')}"
        _os_check.makedirs(_ghost_log_dir, exist_ok=True)
        print(f"[viplanner] VIPLANNER_GHOST=1 -- kinematic base {_ghost_h:.2f}m above ground, no gait; "
              f"paths -> {_ghost_log_dir}")

    def _ghost_ground_z(x, y, z_from):
        """Highest surface under (x, y) below z_from, ignoring the dog's own collision shapes."""
        best = [None]

        def _hit(h):
            if not str(h.collision).startswith(dog_prim_path) and (best[0] is None or h.distance < best[0]):
                best[0] = h.distance
            return True
        _ghost_sq.raycast_all(carb.Float3(float(x), float(y), float(z_from)), carb.Float3(0.0, 0.0, -1.0), 5.0, _hit)
        return None if best[0] is None else z_from - best[0]

    _RATES = None
    if _os_check.environ.get("VIPLANNER_RATES"):
        _RATES = tuple(float(v) for v in _os_check.environ["VIPLANNER_RATES"].split(","))
        print(f"[viplanner] VIPLANNER_RATES: depth {_RATES[0]} Hz, semantics {_RATES[1]} Hz, "
              f"planner {_RATES[2]} Hz (simulation time)")
    if _USE_GEO_V2:
        import geometric_semantic_v2 as _geo_v2
        print("[viplanner] VIPLANNER_GEOMETRIC_SEMANTIC_V2=1 -- ViPlanner semantics from depth only "
              "(geometric_semantic_v2), feet height from leg FK")
    # Explicit user request, for a Z-axis-only isolation test where the goal's X/Y deliberately
    # matches the robot's own start (only Z differs, and Z isn't reachable exactly at that X/Y once
    # actually on the destination floor -- e.g. Floor_2 doesn't extend back to the entrance's own Y):
    # the normal 3D dist_to_goal < REACH_THRESHOLD check would never fire, since XY distance stays
    # large even once the height gap is fully closed. VIPLANNER_STOP_ON_Z_MATCH=1 adds an
    # ADDITIONAL, Z-only reach condition -- stop as soon as height matches the goal's, regardless of
    # XY -- without changing the normal 3D-distance behavior for every other scenario. Off by
    # default.
    _STOP_ON_Z_MATCH = _os_check.environ.get("VIPLANNER_STOP_ON_Z_MATCH") == "1"
    _Z_MATCH_THRESHOLD = 0.15  # meters

    # Explicit user request: simulate smoke on the destination floor in a way that actually affects
    # navigation. VIPLANNER_SMOKE_SEVERITY in [0,1] (0 = off, default 0) scales both effects below;
    # a scene script opts a robot into this by passing smoke_zone_z_min to run_walk (see that
    # parameter's own docstring for why this degrades depth rather than just adding a render effect).
    _SMOKE_SEVERITY = float(_os_check.environ.get("VIPLANNER_SMOKE_SEVERITY", "0.0"))

    def _apply_smoke_degradation(depth_np, severity):
        """Two effects, both scaled by `severity` (0..1), mirroring how smoke/fog actually degrades
        a real IR depth sensor: (1) range noise that grows with the reading itself -- a beam
        travelling further through the haze picks up more scattering -- and (2) a fraction of
        pixels replaced with a short, spurious return (backscatter off nearby particles instead of
        the true, farther surface), which is the specific failure mode that makes smoke dangerous
        for depth-based navigation: real obstacles can read as clear while nearby haze reads as a
        wall. Applied to the raw depth array BEFORE it reaches ViPlanner's own processing, so every
        downstream consumer (the network's own plan, the published point cloud, fear estimation)
        sees exactly what a real depth sensor would report in smoke -- not a separate, cosmetic
        overlay that never reaches the actual decision-making input."""
        if severity <= 0.0:
            return depth_np
        noisy = depth_np + np.random.normal(0.0, severity * 0.15, size=depth_np.shape).astype(np.float32) * depth_np
        dropout_mask = np.random.random(depth_np.shape) < (severity * 0.35)
        spurious = np.random.uniform(0.3, 1.2, size=depth_np.shape).astype(np.float32)
        noisy = np.where(dropout_mask, spurious, noisy)
        return np.clip(noisy, 0.05, None).astype(np.float32)

    if _USE_GEOMETRIC_SEMANTIC:
        from viplanner.utils.geometric_semantic import compute_geometric_semantic
        print("[viplanner] VIPLANNER_USE_GEOMETRIC_SEMANTIC=1 -- feeding ViPlanner depth-only "
              "geometric floor/obstacle classification instead of ground-truth AABB semantics "
              "(control-loop safety nets below still use ground truth for this first test)")

    # --- semantic AABBs for this scene ---
    if precomputed_aabbs is not None:
        aabbs = precomputed_aabbs
        print("[viplanner] using", len(aabbs), "precomputed semantic AABBs (caller-provided)")
    else:
        aabbs = build_lab_aabbs(obstacle_boxes, floor_box)
        print("[viplanner] built", len(aabbs), "semantic AABBs (walls+floor) for the lab scene")
    # what navigation may read of them (SCENE_SRC=perception: nothing)
    _nav_aabbs = [] if _SCENE_PERCEP else aabbs
    if _SCENE_PERCEP:
        print("[viplanner] SCENE_SRC=perception: navigation reads no aabbs (stairs / walls from scene_perception_node.py)")

    # --- wall-proximity safety margin: independent of ViPlanner's own (much slower-to-update)
    # avoidance, this checks EVERY control step how close the robot's XY position is to the
    # nearest wall-class AABB's footprint, and directly overrides the steering command to push
    # away once inside SAFE_WALL_DIST -- a hard, fast safety net instead of relying on dense
    # intermediate waypoints to keep it off the walls.
    # Keep z bounds too -- see _nearest_wall below for why (a flat XY-only check falsely matches
    # the 2F room's walls/door-frame, which sit almost directly above the Stair A ground-floor
    # entrance in this scene's XY layout, as "right next to" the robot while it's still on the
    # ground floor 3 meters below).
    # railings are just as non-walkable as walls, so they get the same proximity safety margin
    wall_boxes_xy = [(a[0], a[1], a[2], a[3], a[4], a[5]) for a in _nav_aabbs if a[6] in (SEG_ID_WALL, SEG_ID_RAILING)]
    print(f"[viplanner] wall-proximity safety margin active against {len(wall_boxes_xy)} wall footprints")
    # Thin stair/landing side-rails (from the scene's own guardrail_out list) get the cheaper,
    # heading-dependent margin below instead of the conservative diagonal one -- see that margin's
    # own comment for why a UNIFORM conservative margin caused a real, user-observed regression
    # (the robot visibly hesitating to turn into the stairs entrance at all, since the corridor's
    # clear center shrinks to almost nothing once every nearby rail claims a flat ~0.5m radius).
    _guardrail_xy_set = {
        (round(b[0], 6), round(b[1], 6), round(b[2], 6), round(b[3], 6)) for b in ((None if _SCENE_PERCEP else guardrail_boxes) or [])
    }
    print(f"[viplanner] {len(_guardrail_xy_set)} of those are thin guardrails (soft steering override skipped)")
    for _gb in sorted(_guardrail_xy_set):
        print(f"[viplanner] DIAG guardrail box: {_gb}")
    # Body-footprint-aware margin, take 3: `wall_dist` is measured from base_pos (the body
    # *center*), so a flat SAFE_WALL_DIST treats the robot as a point -- correct nose-on, but lets
    # its flank clip a wall when moving nearly parallel to it. BODY_CLEARANCE is the buffer beyond
    # the body itself; GO2_HALF_LENGTH/WIDTH are the robot's own half-extents (~0.65m long x 0.28m
    # wide). First attempt at this projected the body's extent toward the wall using the robot's
    # CURRENT heading only (hx*|cos|+hy*|sin|) -- correct for straight-line travel, but wrong for a
    # turn: the whole point of a turn is that heading keeps changing through it, so a margin sized
    # for the heading at the instant of the check underestimates how far a corner can swing out
    # mid-turn, letting it clip a wall it was "clear" of a step earlier. Fixed: use the body's own
    # half-diagonal (its farthest corner from the center, at ANY orientation) instead of a
    # heading-dependent projection -- this is the one number that's still correct no matter how the
    # robot is rotated at the moment contact would happen, including mid-turn. Slightly more
    # conservative than the directional version during straight travel (worst case instead of
    # current case), but that's the right tradeoff for a number meant to bound "can the body reach
    # this wall," not just "is it reaching this wall right now."
    BODY_CLEARANCE = 0.15  # meters, beyond the body itself
    GO2_HALF_LENGTH = ROBOT_HALF_LENGTH  # meters (name kept; value follows VIPLANNER_ROBOT)
    GO2_HALF_WIDTH = ROBOT_HALF_WIDTH  # meters
    GO2_HALF_DIAGONAL = math.hypot(GO2_HALF_LENGTH, GO2_HALF_WIDTH)  # meters, orientation-independent
    SAFE_WALL_DIST = 0.35  # meters -- still used as-is for the stall/retreat "near a wall" gate

    # Real run diagnosis: a wall stall right at the Stair A entrance (ground floor, z~0.3) kept
    # matching wall_box=(-5.06,-4.84,-5.03,0.43) -- x-width 0.22m, matching FRAME_DEPTH exactly --
    # the 2F room's door-frame post, at z~3.0+. stair_b_exit_x works out equal to FIRST_START_X in
    # this scene's coordinate scheme, so the 2F room sits almost directly above the Stair A
    # entrance in XY. An XY-only nearest-wall search has no way to tell "3m overhead, irrelevant"
    # from "right here" -- so it kept triggering the stall-retreat/wall-repulsion safety net
    # against a wall the robot could never actually touch, dragging it off toward whatever
    # direction that overhead box's (irrelevant) long axis pointed.
    # Was 1.0m ("generous, not a tight match against the robot's own tiny height, since ground-
    # level wall segments here can span a good height range themselves"). Tightened to 0.15m after
    # a real run regressed: Stair_A_BackWall/Stair_B_BackWall (see open_scene_stairs.py, the fix
    # for the exposed-back-face-mislabeled-as-stairs bug) sit only ~0.3m below the height the robot
    # actually crosses at the top of each flight -- with a 1.0m margin those new walls counted as
    # "nearby" even while the robot stood exactly where it should (on top of the last step,
    # crossing onto the landing), and the safety net kept shoving it back down, oscillating at the
    # top of every flight. 0.15m is comfortably under that ~0.3m real gap while still nowhere near
    # tight enough to accidentally re-match the ~2m+-distant 2F-door-frame case above.
    _WALL_Z_MARGIN = 0.15  # meters

    def _nearest_wall(x, y, z):
        best_d, best_dx, best_dy, best_box = 1e9, 0.0, 0.0, None
        for xmin, xmax, ymin, ymax, zmin, zmax in wall_boxes_xy:
            if z < zmin - _WALL_Z_MARGIN or z > zmax + _WALL_Z_MARGIN:
                continue
            cx = min(max(x, xmin), xmax)
            cy = min(max(y, ymin), ymax)
            dx, dy = x - cx, y - cy
            d = math.hypot(dx, dy)
            if d < best_d:
                best_d, best_dx, best_dy, best_box = d, dx, dy, (xmin, xmax, ymin, ymax)
        return best_d, best_dx, best_dy, best_box

    # --- stair-centerline assist: a single goal point makes ViPlanner cut a diagonal toward it
    # the whole time it's still confined to a narrow flight (observed as "wants to drift toward
    # the left wall before reaching the platform"). Rather than moving the waypoint target itself
    # (tried that -- it stops the diagonal pull but then unreliably finds the next flight
    # afterward, see open_scene_stairs.py), this reads the SAME per-step semantic AABBs used for
    # perception: every stair step in a flight shares one exact y-span (all of Stair_A_00..09 are
    # tagged at y=FIRST_Y +/- STAIR_WIDTH/2, all of Stair_B_00..09 at y=SECOND_Y +/- STAIR_WIDTH/2)
    # regardless of which x-step it is, so "which flight am I standing over, and what's its exact
    # centerline y" is just a lookup by the robot's own x against the stair AABBs' x-ranges -- no
    # new scene-side parameters needed.
    stair_boxes_xy = [(a[0], a[1], (a[2] + a[3]) / 2.0) for a in _nav_aabbs if a[6] == SEG_ID_STAIRS]

    # Explicit user request: re-enable centerline assist, generalized to work on ANY flight
    # orientation (not just an X-running first flight) -- this scene's second flight turns 90
    # degrees and runs along Y, which the OLD Stair-A-only version (further below, matching by X
    # alone) can't handle at all. Clusters SEG_ID_STAIRS boxes by adjacency (same test used
    # elsewhere in this file for the virtual edge-safety strips), then for each cluster picks the
    # correction axis from whichever extent is SHORTER (the flight's own width, perpendicular to
    # its run direction) -- same "long axis = run direction" logic as those strips.
    def _cluster_stair_flights(aabb_list):
        _stairs = [a for a in aabb_list if a[6] == SEG_ID_STAIRS]

        def _adjacent(a, b, eps=0.02):
            ax0, ax1, ay0, ay1 = a[0], a[1], a[2], a[3]
            bx0, bx1, by0, by1 = b[0], b[1], b[2], b[3]
            ox = min(ax1, bx1) - max(ax0, bx0)
            oy = min(ay1, by1) - max(ay0, by0)
            if ox < -eps or oy < -eps:
                return False
            mwx = min(ax1 - ax0, bx1 - bx0)
            mwy = min(ay1 - ay0, by1 - by0)
            return ox >= 0.5 * mwx or oy >= 0.5 * mwy

        n = len(_stairs)
        parent = list(range(n))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(n):
            for j in range(i + 1, n):
                if _adjacent(_stairs[i], _stairs[j]):
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[ri] = rj
        clusters = {}
        for i, a in enumerate(_stairs):
            clusters.setdefault(find(i), []).append(a)
        flights = []
        for c in clusters.values():
            fxmin = min(a[0] for a in c)
            fxmax = max(a[1] for a in c)
            fymin = min(a[2] for a in c)
            fymax = max(a[3] for a in c)
            fzmax = max(a[5] for a in c)
            if (fxmax - fxmin) >= (fymax - fymin):
                flights.append({"xmin": fxmin, "xmax": fxmax, "ymin": fymin, "ymax": fymax,
                                 "zmax": fzmax, "axis": "y", "centerline": (fymin + fymax) / 2.0})
            else:
                flights.append({"xmin": fxmin, "xmax": fxmax, "ymin": fymin, "ymax": fymax,
                                 "zmax": fzmax, "axis": "x", "centerline": (fxmin + fxmax) / 2.0})
        return flights

    _centerline_flights = _cluster_stair_flights(_nav_aabbs)
    print(f"[viplanner] stair-centerline assist (generalized) active against {len(_centerline_flights)} detected flight(s)")

    def _stair_centerline_correction(x, y, z):
        """(axis, centerline, current) for whichever flight currently contains (x,y), gated by z
        not yet within _CENTERLINE_TOP_CLEARANCE of that flight's own top -- releases control before
        reaching the top so the natural turn toward the next flight/landing isn't fought (this is
        exactly the documented reason the old Stair-A-only version was disabled: it kept target_wz
        locked against ViPlanner's own legitimate turn near the top of a flight)."""
        _CENTERLINE_TOP_CLEARANCE = 0.15  # meters
        if GUIDANCE == "perception":  # (the centreline comes from the perceived flight's sub-goal instead)
            return None, None, None
        for f in _centerline_flights:
            if f["xmin"] <= x <= f["xmax"] and f["ymin"] <= y <= f["ymax"] and z <= f["zmax"] - _CENTERLINE_TOP_CLEARANCE:
                return (("y", f["centerline"], y) if f["axis"] == "y" else ("x", f["centerline"], x))
        return None, None, None

    # Only assist on the FIRST flight (Stair A): confirmed via a real run that this nudge stacked
    # as a third term (alongside the goal heading and the wall-repulsion escape) into target_wz on
    # Stair B and caused an 8000+ step crawl that never reached the top (y pinned near 0.79 vs a
    # 1.20 target for thousands of steps). It's harmless -- even helpful -- on Stair A, where
    # there's no such fight. _build_scene() creates Stair_A_00..09 before Stair_B_00..09, so
    # stair_boxes_xy's first entry (list order == aabbs' append order) is always Stair A's
    # centerline y -- no new scene-side parameter needed to tell the two apart.
    # Gated by z (Stair A's own top height), not just x-range matching -- more robust than
    # comparing floating-point y-centers, and naturally also excludes the 2F floor once past the
    # top of Stair A (x could still fall inside some stair-adjacent range there).
    _stair_a_centerline_y = stair_boxes_xy[0][2] if stair_boxes_xy else None
    _stair_a_max_z = max(
        (a[5] for a in _nav_aabbs if a[6] == SEG_ID_STAIRS and _stair_a_centerline_y is not None
         and abs((a[2] + a[3]) / 2.0 - _stair_a_centerline_y) < 0.01),
        default=None,
    )
    # For the Stair-A-cleared latch below: Stair A's own X extent (only meaningful for an X-running
    # first flight, same assumption _stair_a_centerline_y/_stair_a_max_z already make).
    _stair_a_min_x = min(
        (a[0] for a in _nav_aabbs if a[6] == SEG_ID_STAIRS and _stair_a_centerline_y is not None
         and abs((a[2] + a[3]) / 2.0 - _stair_a_centerline_y) < 0.01),
        default=None,
    )
    _stair_a_max_x = max(
        (a[1] for a in _nav_aabbs if a[6] == SEG_ID_STAIRS and _stair_a_centerline_y is not None
         and abs((a[2] + a[3]) / 2.0 - _stair_a_centerline_y) < 0.01),
        default=None,
    )
    # One-way latch: once the robot's X has ever cleared Stair A's own far edge, keep Stair A
    # blocked from then on regardless of height -- a pure height check can't distinguish "still on
    # Stair A's own last tread" from "now on the landing" when the two are flush (this scene's
    # landing sits at exactly Stair A's own top height), so this needs its own signal. Explicit user
    # request: in L_SHAPED_SINGLE_GOAL mode there is no waypoint index to gate on at all (always a
    # single waypoint, wp_idx never advances), so the original `wp_idx >= 3` gate below never fires
    # and Stair A stayed seekable forever -- confirmed via a real run that after successfully
    # climbing Stair A once, the robot later got pulled back toward Stair A's own entrance again and
    # fell. This latch fires independently of waypoint count/index.
    # Gated on having genuinely been ON Stair A first (`_stair_a_ever_climbed`): confirmed via a real
    # run that spawning the robot EAST of Stair A's own extent (as L_SHAPED_SINGLE_GOAL's new
    # spawn-under-the-2F-goal point does) put base_pos[0] > _stair_a_max_x true from step 1, before
    # the robot had ever set foot on Stair A -- the latch fired immediately and Stair A was
    # permanently reclassified as a wall from spawn, wiping it from the semantic image the whole
    # episode. Requiring real prior use of the flight (its own XY footprint at a meaningfully
    # elevated height, not just standing at its own ground-level entrance) before the X-crossing
    # check is allowed to matter fixes that without reintroducing the old "go back down" risk.
    _stair_a_cleared = False
    _stair_a_ever_climbed = False

    # --- virtual edge "walls" along each stairs flight -- safety net for an explicit user request
    # ("它在樓梯上時要保持中線不要掉下樓梯") made right after temporarily disabling the real
    # guardrails (DISABLE_STAIR_SIDE_WALLS in open_scene_stairs.py) to inspect the bare scene. With
    # no physical collider at the tread edges any more, nothing stops the robot drifting past the
    # tread's own width and falling off the side. Reuses the EXACT SAME wall-repulsion safety net
    # that already protects against real walls (severity-based blend + hard escape fallback, see
    # below) instead of writing a new mechanism: synthesize a thin strip immediately outside each
    # flight's own actual tread extent (read from the real AABBs, so this tracks whatever the
    # tread width actually is without a hardcoded constant) and feed it into `wall_boxes_xy` --
    # NOT into `aabbs`, so this is purely a control-loop safety net and never alters what the
    # network itself perceives in the semantic image. Deliberately NOT added to `_guardrail_xy_set`
    # below -- falling off the side is exactly the real hazard the conservative half-diagonal
    # margin (not the relaxed guardrail treatment) exists for.
    # Grouping-by-shared-Y-center (the original approach) silently assumed every flight runs along
    # X -- true for both flights in the original two-flight scene, but broke completely on an
    # L-shaped scene whose second flight turns 90 degrees and climbs along +Y instead: each of that
    # flight's steps then has its own distinct Y-center, so the old code split one real flight into
    # N separate one-step "flights" and produced edge strips in the wrong axis entirely (confirmed
    # via a real run: the robot fell off that flight's actual left/right side, completely
    # unprotected, ~2/3 of the way up). Fixed generally instead of special-casing that one scene:
    # cluster stair AABBs by actual XY adjacency (works for any flight layout/orientation), then for
    # each cluster pick the safety-strip axis from whichever extent is LONGER -- the flight's own
    # run direction is always the long axis (many step-widths long), its side-to-side width the
    # short one, regardless of whether that run happens to be along X or Y.
    _VIRTUAL_EDGE_THICKNESS = 0.10  # meters
    # VIPLANNER_EDGE_GUARD=0 (EDGE_GUARD=0, user 2026-11-04: goal right beside Stair B's open side -- the strips
    # also cover the 1F floor next to a flight and pushed the robot away from it)
    _NO_EDGE_GUARD = _os_check.environ.get("VIPLANNER_EDGE_GUARD", "1") == "0"
    _stair_step_aabbs = [a for a in _nav_aabbs if a[6] == SEG_ID_STAIRS]

    def _aabbs_adjacent(a, b, eps=0.02):
        """True only for boxes that share most of a full tread-width edge, not merely any overlap
        at all -- confirmed via a real run that a plain "AABBs overlap" test wrongly merged Stair A
        and Stair B into one cluster: their corner step boxes' own _AABB_MARGIN padding alone was
        enough to overlap by ~0.06m in both axes near the landing, even though the two flights don't
        actually touch. Real same-flight neighbors share their FULL width (e.g. two Stair A steps
        share the entire STAIR_WIDTH-wide Y-span, only touching by the margin along the depth/X
        axis) -- so require the overlap along at least one axis to cover most (>=50%) of the
        narrower box's extent there, not just be non-negative."""
        ax0, ax1, ay0, ay1 = a[0], a[1], a[2], a[3]
        bx0, bx1, by0, by1 = b[0], b[1], b[2], b[3]
        overlap_x = min(ax1, bx1) - max(ax0, bx0)
        overlap_y = min(ay1, by1) - max(ay0, by0)
        if overlap_x < -eps or overlap_y < -eps:
            return False
        min_width_x = min(ax1 - ax0, bx1 - bx0)
        min_width_y = min(ay1 - ay0, by1 - by0)
        return overlap_x >= 0.5 * min_width_x or overlap_y >= 0.5 * min_width_y

    _parent = list(range(len(_stair_step_aabbs)))

    def _find(i):
        while _parent[i] != i:
            _parent[i] = _parent[_parent[i]]
            i = _parent[i]
        return i

    for _i in range(len(_stair_step_aabbs)):
        for _j in range(_i + 1, len(_stair_step_aabbs)):
            if _aabbs_adjacent(_stair_step_aabbs[_i], _stair_step_aabbs[_j]):
                _ri, _rj = _find(_i), _find(_j)
                if _ri != _rj:
                    _parent[_ri] = _rj

    _flight_clusters = {}
    for _i, _a in enumerate(_stair_step_aabbs):
        _flight_clusters.setdefault(_find(_i), []).append(_a)

    # Explicit user request ("它還是為了避開所以從二樓跌落"): tracked separately from
    # `_guardrail_xy_set` (below) so the wall-proximity override can tell these apart from every
    # other entry in `wall_boxes_xy` -- see that override's own comment for why it matters.
    _edge_strip_xy_set = set()

    for _flight_steps in _flight_clusters.values():
        _f_xmin = min(a[0] for a in _flight_steps)
        _f_xmax = max(a[1] for a in _flight_steps)
        _f_ymin = min(a[2] for a in _flight_steps)
        _f_ymax = max(a[3] for a in _flight_steps)
        _f_zmax = max(a[5] for a in _flight_steps) + 0.5  # headroom above this flight's own top
        if (_f_xmax - _f_xmin) >= (_f_ymax - _f_ymin):
            # flight runs along X -- its sides are the Y bounds
            _strip_a = (_f_xmin, _f_xmax, _f_ymax, _f_ymax + _VIRTUAL_EDGE_THICKNESS, -0.5, _f_zmax)
            _strip_b = (_f_xmin, _f_xmax, _f_ymin - _VIRTUAL_EDGE_THICKNESS, _f_ymin, -0.5, _f_zmax)
        else:
            # flight runs along Y -- its sides are the X bounds
            _strip_a = (_f_xmax, _f_xmax + _VIRTUAL_EDGE_THICKNESS, _f_ymin, _f_ymax, -0.5, _f_zmax)
            _strip_b = (_f_xmin - _VIRTUAL_EDGE_THICKNESS, _f_xmin, _f_ymin, _f_ymax, -0.5, _f_zmax)
        if not _NO_EDGE_GUARD:
            wall_boxes_xy.append(_strip_a)
            wall_boxes_xy.append(_strip_b)
            _edge_strip_xy_set.add(tuple(round(v, 6) for v in _strip_a[:4]))
            _edge_strip_xy_set.add(tuple(round(v, 6) for v in _strip_b[:4]))
    if _NO_EDGE_GUARD:
        print("[viplanner] VIPLANNER_EDGE_GUARD=0: virtual edge-safety wall strips OFF (no fall protection on unrailed flights)")
    else:
        print(f"[viplanner] added {2 * len(_flight_clusters)} virtual edge-safety wall strips along "
              f"{len(_flight_clusters)} detected stairs flight(s)")

    # --- explicit "seek the stairs" sub-goal, driven by remaining height (z) gap ---
    # The steering math everywhere else in this file only ever looks at horizontal (px, py) --
    # nothing here has ever told the network "you're still N meters below where you need to be, so
    # find a way up" beyond whatever it infers on its own from the semantic image. General version
    # (not hardcoded to one specific flight) lives in the replan block below: whenever the current
    # waypoint's z differs meaningfully from the robot's own z and it isn't already on some stairs,
    # plan toward the nearest stairs footprint (from `active_aabbs`) instead of the real, possibly
    # far away, goal.
    print(f"[viplanner] guidance mode: {GUIDANCE}")
    print(f"[viplanner] general stairs-seeking active against {len(stair_boxes_xy)} stair-step footprints")
    if smoke_zone_z_min is not None and _SMOKE_SEVERITY > 0.0:
        print(f"[viplanner] SMOKE simulation active: severity={_SMOKE_SEVERITY} once base z >= {smoke_zone_z_min}")
    # was DEADZONE=0.10/GAIN=1.2 -- that reached centering_strength=1.0 (fully overriding
    # ViPlanner's own path, not just nudging it) at just 0.83m of lateral offset, well inside the
    # 1.5m corridor and nowhere near the wall-repulsion margin (0.35m) that's supposed to be the
    # actual safety net. Observed as "the drawn planned path visibly goes left, but the dog goes
    # right anyway" -- the centerline pull was dominating ViPlanner's own (often perfectly
    # reasonable) guidance even when nowhere close to a real wall. Widened the deadzone and
    # softened the gain so it stays a gentle nudge across the corridor's safe width and only
    # becomes assertive near where wall-repulsion would take over anyway, instead of fighting
    # ViPlanner for the whole corridor.
    CENTERLINE_DEADZONE = 0.25  # meters
    CENTERLINE_GAIN = 0.5  # centering_strength now reaches 1.0 only at 2.0m offset -- never in
    # practice within this corridor, so it always leaves some weight to ViPlanner's own path

    # --- Stair A perception-blocking, once it's no longer needed: confirmed via a real run that
    # after reaching the landing, ViPlanner can wander back onto Stair A and descend it instead of
    # committing to Stair B -- both flights are tagged the same SEG_ID_STAIRS class (same green in
    # the semantic image), so to the network they're visually identical, and it has no notion of
    # "already visited, don't go back." Steering-level fixes (centerline assist, wall-repulsion,
    # the stall watchdog) can't fix this because they only ever decide *how to turn*, never *which
    # global path to commit to* -- that decision is ViPlanner's own, made from what it perceives.
    # So fix the perception directly: once past the landing / Stair-B junction, reclassify every
    # Stair-A-tagged AABB as SEG_ID_WALL for the rest of the episode, so the network's own semantic
    # input no longer shows Stair A as a walkable surface at all. (The actual wp_idx threshold that
    # gates this lives at the active_aabbs assignment below -- keep it in sync with whichever
    # waypoint index marks "done with Stair A" if the waypoint list changes again.)
    aabbs_stair_a_blocked = [
        (xmin, xmax, ymin, ymax, zmin, zmax,
         SEG_ID_WALL if (cid == SEG_ID_STAIRS and _stair_a_centerline_y is not None and abs((ymin + ymax) / 2.0 - _stair_a_centerline_y) < 0.01)
         else cid)
        for (xmin, xmax, ymin, ymax, zmin, zmax, cid) in aabbs
    ]

    # (Old Stair-A-only, X-matching-only `_stair_centerline_y` helper removed -- fully superseded by
    # the generalized `_stair_centerline_correction` above, which handles either flight orientation.)

    # --- load HIMLoco + ViPlanner ---
    print(f"[viplanner] robot profile: {ROBOT} (KP {KP}, KD {KD}, stand height {ROBOT_STAND_HEIGHT} m)")
    print("[viplanner] loading gait policy checkpoint:", GAIT_POLICY_CKPT)
    policy = torch.jit.load(GAIT_POLICY_CKPT, map_location=device)
    policy.eval()

    print("[viplanner] loading ViPlanner model dir:", VIPLANNER_MODEL_DIR)
    vip = VIPlannerAlgo(model_dir=VIPLANNER_MODEL_DIR, fear_threshold=FEAR_THRESHOLD, device=device)

    # --- ROS2 point cloud + semantic-image publishers (for rviz2) ---
    pc_pub = None
    sem_pub = None
    sem_truth_pub = None
    sem_extra_pub = None
    depth_pub = None
    route_pub = None
    odom_cmp_pub = None
    _chase_pub = None
    try:
        import rclpy
        from sensor_msgs.msg import PointCloud2, PointField, Image
        from std_msgs.msg import Header

        if not rclpy.ok():
            rclpy.init()
        pc_node = rclpy.create_node("go2_pointcloud_publisher")
        # Keep only the four visualization topics the user needs for debugging: RGB, depth,
        # segmentation, and the route + point-cloud view. Everything else is disabled to keep
        # RViz responsive and avoid flooding the control loop with unnecessary ROS messages.
        # user 2026-11-04: point cloud + route back, depth view off (2026-11-03 had seg + depth only)
        pc_pub = pc_node.create_publisher(PointCloud2, "/go2/points", 1)
        sem_pub = pc_node.create_publisher(Image, "/go2/semantic_view", 1)
        sem_truth_pub = None
        sem_extra_pub = None
        from visualization_msgs.msg import Marker as _RouteMarkerMsg
        depth_pub = None
        route_pub = pc_node.create_publisher(_RouteMarkerMsg, "/go2/route", 10)
        # truth path vs the path ViPlanner / guidance were given (leg odometry with POSE=legodom), 2026-12-03
        odom_cmp_pub = pc_node.create_publisher(_RouteMarkerMsg, "/go2/odom_compare", 10)
        _chase_pub = None
        print("[viplanner] RViz view restricted to: /go2/points, /go2/semantic_view, /go2/route")
        # M2F=ros hook restored (user 2026-11-03: "通行政策沒有接進來" -- the debug-view trim above had
        # dropped it, so ViPlanner got ground-truth semantics and the policy never applied). /camera/depth
        # and /viplanner/waypoints are only published for other consumers, so they stay off here.
        if _M2F_ROS:
            _m2f_ros["node"] = pc_node
            _m2f_ros["rgb_pub"] = pc_node.create_publisher(Image, "/camera/rgb", 1)
            _m2f_ros["gt_pub"] = pc_node.create_publisher(Image, "/segmentation/gt", 1)
            # user 2026-11-11: for the 3D semantic accumulation node (training_data/tools/semantic_voxel_fusion.py),
            # the camera pose and depth of each /camera/rgb frame, under the same stamp
            from geometry_msgs.msg import PoseStamped as _PoseStampedMsg
            _m2f_ros["pose_pub"] = pc_node.create_publisher(_PoseStampedMsg, "/camera/pose", 1)
            _m2f_ros["depth_sync_pub"] = pc_node.create_publisher(Image, "/camera/depth_sync", 1)
            from geometry_msgs.msg import PointStamped as _PointStampedMsg
            # user 2026-11-25: camera height above the feet (leg FK), point.z, same stamp (m2f_ros_bridge.py --rgbd)
            _m2f_ros["feet_height_pub"] = pc_node.create_publisher(_PointStampedMsg, "/camera/feet_height", 1)
            if _SCENE_PERCEP:
                # scene_perception_node.py (2026-12-04): the camera pose from leg odometry (POSE=legodom; the sim's
                # otherwise) and the robot state per frame out; its stair walk and height grid back
                import json
                from std_msgs.msg import String as _StringMsg
                from scene_perception_node import hazards_from_grid, nearest_hazard as _percep_hazard
                _m2f_ros["pose_odom_pub"] = pc_node.create_publisher(_PoseStampedMsg, "/camera/pose_odom", 1)
                _m2f_ros["robot_state_pub"] = pc_node.create_publisher(_StringMsg, "/perception/robot_state", 4)
                _percep_io = {"stairs": None, "height": None, "haz": None, "haz_stamp": None}

                def _on_percep_stairs(m):
                    _percep_io["stairs"] = json.loads(m.data)
                pc_node.create_subscription(_StringMsg, "/perception/stairs", _on_percep_stairs, 4)
                pc_node.create_subscription(Image, "/perception/height", lambda m: _percep_io.__setitem__("height", m), 1)

                def _percep_nearest_hazard(x, y, z_ground):
                    _m = _percep_io["height"]
                    if _m is None:
                        return 1e9, 0.0, 0.0, None, False
                    _st = (_m.header.stamp.sec, _m.header.stamp.nanosec)
                    if _st != _percep_io["haz_stamp"]:
                        _, _cx, _cy, _res = _m.header.frame_id.split(";")
                        _hg = np.frombuffer(_m.data, dtype=np.float32).reshape(_m.height, _m.width)
                        _percep_io["haz"] = hazards_from_grid(_hg, float(_cx), float(_cy), float(_res))
                        _percep_io["haz_stamp"] = _st
                    return _percep_hazard(_percep_io["haz"], x, y, z_ground)
                print("[viplanner] SCENE_SRC=perception: publishing /camera/pose_odom + /perception/robot_state, "
                      "subscribed /perception/stairs + /perception/height (start scene_perception_node.py)")
            if _MULTICAM:
                # user 2026-11-17: online 4-camera fusion (training_data/tools/multicam_fusion_node.py). One stacked
                # message per kind = one batch: /multicam/rgb (4 x 640x360 rgb8, front, front_bottom, left_bottom,
                # right_bottom top to bottom), /multicam/depth (4 x 320x180 32FC1), /multicam/poses (PoseArray, the
                # image-time poses); the node answers /multicam/fused_depth (cam_front FOV) for ViPlanner, and
                # /multicam/fused_ids goes through the traversability filter to /segmentation/filtered as before.
                from geometry_msgs.msg import PoseArray as _PoseArrayMsg
                _m2f_ros["mc_rgb_pub"] = pc_node.create_publisher(Image, "/multicam/rgb", 1)
                _m2f_ros["mc_depth_pub"] = pc_node.create_publisher(Image, "/multicam/depth", 1)
                _m2f_ros["mc_pose_pub"] = pc_node.create_publisher(_PoseArrayMsg, "/multicam/poses", 1)

                def _on_fused_depth(m):
                    _fd = _m2f_ros.setdefault("fused_depths", {})
                    _fd[(m.header.stamp.sec, m.header.stamp.nanosec)] = m
                    while len(_fd) > 4:
                        _fd.pop(next(iter(_fd)))
                pc_node.create_subscription(Image, "/multicam/fused_depth", _on_fused_depth, 2)
                print("[viplanner] MULTICAM + M2F=ros: publishing /multicam/rgb + depth + poses, "
                      "ViPlanner depth from /multicam/fused_depth")
            pc_node.create_subscription(Image, "/segmentation/filtered",
                                        lambda m: _m2f_ros.__setitem__("filtered", m), 1)
            def _on_raw(m):  # keep the last few, keyed by stamp, to pair with their filtered message
                _raws = _m2f_ros.setdefault("raws", {})
                _raws[(m.header.stamp.sec, m.header.stamp.nanosec)] = m
                while len(_raws) > 4:
                    _raws.pop(next(iter(_raws)))
            pc_node.create_subscription(Image, "/segmentation/raw", _on_raw, 4)
            print("[viplanner] M2F=ros: publishing /camera/rgb + /segmentation/gt, subscribed to /segmentation/raw + /segmentation/filtered")
        if _NAV_STACK:
            from nav_ros_io import NavRosIO
            _nav_io = NavRosIO(pc_node, dog_art, float(_physics_hz or 60), CAMERA_RES, CAMERA_HFOV_DEG,
                               CAMERA_LOCAL_POS, CAMERA_LOCAL_QUAT_WXYZ)
    except Exception as e:
        print("[viplanner] WARNING: could not set up ROS2 point cloud publisher:", repr(e))

    # goal_pos may be a single (x,y,z) or a list of them (sequential waypoints, e.g. stairs
    # landing -> 2F doorway -> 2F room center) -- normalize to a list either way.
    if len(goal_pos) > 0 and not np.isscalar(goal_pos[0]):
        waypoints = [np.array(g, dtype=np.float32) for g in goal_pos]
    else:
        waypoints = [np.array(goal_pos, dtype=np.float32)]
    print(f"[viplanner] {len(waypoints)} waypoint(s):", [w.tolist() for w in waypoints])

    # remember the starting pose so we can teleport back and run the walk again
    start_pos_arr, start_quat_arr = dog_art.get_world_poses()
    start_pos = np.asarray(start_pos_arr).copy()
    start_quat = np.asarray(start_quat_arr).copy()

    episode = 0
    while True:
        episode += 1
        if episode > 1:
            print(f"[viplanner] --- episode {episode}: resetting dog to start pose {start_pos[0]} ---")
            dog_art.set_world_poses(start_pos, start_quat)
            if _nav_io is not None:
                _nav_io.reset_vio()   # the teleport wrecks the running VIO; wait for the restarted one
            dog_art.set_joint_positions(DEFAULT_ANGLES[None, :], joint_indices=_JOINT_IDX)
            dog_art.set_joint_position_targets(DEFAULT_ANGLES[None, :], joint_indices=_JOINT_IDX)
            dog_art.set_joint_velocities(np.zeros((1, 12), dtype=np.float32), joint_indices=_JOINT_IDX)
            dog_art.set_velocities(np.zeros((1, 6), dtype=np.float32))
            draw_iface.clear_lines()
            draw_iface.clear_points()
            for _ in range(10):
                await app.next_update_async()

        # Explicit user request, confirmed via a real run: `_stair_a_cleared`/`_stair_a_ever_climbed`
        # (see their own comment near _stair_a_max_x, well above this loop) are declared ONCE before
        # this `while True:` episode loop, not reset per-episode -- so once episode 1 legitimately
        # climbed Stair A and latched `_stair_a_cleared=True`, that stayed true for every later
        # episode in the same run too, permanently blocking Stair A from step 1 of episode 2 onward,
        # before the robot had ever set foot on it that episode. Reset both here, at the top of every
        # episode (including the first -- harmless, they're already False there).
        _stair_a_cleared = False
        _stair_a_ever_climbed = False

        # Explicit user request ("用這個方式好了"): visual-odometry-based relative height estimate,
        # built from frame-to-frame depth ICP (reproject_depth_to_camera_local + icp_point_to_point
        # above) -- a real-hardware-feasible stand-in for base_pos[2], which is simulator-privileged
        # ground truth a real robot never has. Diagnostic-only for now: computed and logged
        # alongside the real base_pos[2] at every replan tick (see that block below) so its drift can
        # actually be measured against ground truth before anything is switched over to depend on
        # it -- not yet wired into any climbing/reach decision.
        _vo_height_estimate = 0.0
        _vo_prev_points = None
        _vo_prev_up = None
        _vo_start_base_z = None

        # Explicit user request ("好，先做腿部里程計"): leg/proprioceptive odometry, a second
        # real-hardware-feasible height estimate alongside the visual one above -- built from joint
        # encoders + known link geometry only (go2_foot_positions_body_frame above), no camera
        # involved at all, so immune to the smoke degradation that hurts VO. Also diagnostic-only for
        # now, logged alongside VO and the real base_pos[2] every 100 steps (see the per-step update
        # below) so both estimates' actual drift can be compared before either is trusted for a real
        # decision.
        _leg_odom_height_estimate = 0.0
        _leg_odom_prev_feet = None
        _leg_odom_prev_stance = None
        _leg_odom_start_base_z = None
        _lo_pos = _lo_prev_fw = None             # MC_POSE=legodom full base position (see the leg-odometry block)
        _lo_prev_fR = None                       # ... and the feet's world orientations last step (foot rolling)
        _lo_vxy = np.zeros(2)
        _lo_gap = 0.0                            # s since a foot was last planted (LEG_CARRY_HOLD)
        _leg_odom_targets = DEFAULT_ANGLES.copy()  # joint targets the drive is tracking (for torque)
        _leg_odom_prev_t = _leg_odom_prev_vz = _leg_odom_prev_z = None  # for the IMU acceleration
        _legodom_dump = {} if _legodom_dump_path else None
        _fear_stop_state.update(latched=False, clear=0, scan=None)
        on_stairs = False  # set every replan; read every step by the hybrid wall-steer gate
        _chase_follow = {"pos": None, "dir": None}  # chase view: smoothed walking direction
        _turn_latch = {"dir": 0}  # which way it is turning while the target is behind it (see the wz command)

        obs_history = deque([np.zeros(45, dtype=np.float32) for _ in range(OBS_HISTORY_LEN)], maxlen=OBS_HISTORY_LEN)
        last_actions = np.zeros(12, dtype=np.float32)
        vx, wz = MAX_SPEED, 0.0  # smoothed commands actually sent to the policy every step
        # _viplanner_target_vx/wz: ViPlanner's own intent, re-decided only every COMMAND_HOLD_STEPS.
        # target_vx/target_wz: the per-step working value that centerline/wall-repulsion/stall
        # overrides actually modify. It used to just BE _viplanner_target_wz, overwritten in place
        # by those overrides -- since wall-repulsion (and the others) run every step but ViPlanner
        # only updates every COMMAND_HOLD_STEPS (20 steps), that meant every step's override was
        # blending against the *previous step's already-overridden* value, not ViPlanner's actual
        # current intent -- confirmed via a real run where ViPlanner steadily asked for wz=+0.66..
        # +0.90 (turn left) for 20+ consecutive steps while the applied command drifted the entire
        # opposite way, down to -0.90, because each step's wall-repulsion blend compounded onto the
        # last one instead of re-blending the same target. Now target_wz/target_vx are reset to the
        # pure ViPlanner values every step before any override touches them, so overrides always
        # blend against what ViPlanner is *currently* saying, not an accumulating chain.
        _viplanner_target_vx, _viplanner_target_wz = MAX_SPEED, 0.0
        target_vx, target_wz = MAX_SPEED, 0.0
        heading_error = 0.0
        # heading_error is tracked as an EMA over (cos, sin) instead of the raw angle -- ViPlanner's
        # raw per-replan heading estimate is noisy (observed swinging e.g. -41 -> +126 -> +98 -> -83
        # degrees across consecutive replan ticks, confirmed via diagnostics below: vx/wz deltas from
        # our own smoothing stayed small, but the raw policy action delta regularly spiked to 2-3 --
        # i.e. the gait itself was being forced into abrupt corrective steps by a target_wz that kept
        # flipping sign at the next COMMAND_HOLD_STEPS tick). Averaging unit vectors (not the angle
        # directly) is the correct way to smooth a wrapped quantity -- a naive scalar EMA breaks at
        # the +-180 degree boundary.
        _heading_cos, _heading_sin = 1.0, 0.0
        # was 0.35, then lowered to 0.2 alongside YAW_GAIN (see its own comment) to damp the raw
        # per-replan heading noise. Raised to 0.4 per explicit user request, paired with
        # COMMAND_HOLD_STEPS dropping 20->5 above -- together these were making the visualized
        # path visibly update well before the dog's actual heading caught up to it. Still an EMA
        # (not instant), so per-replan noise is damped, just less aggressively than before.
        HEADING_SMOOTH_RATE = 0.4
        fear_val = 0.0
        wp_idx = 0
        goal_np = waypoints[wp_idx]
        _route_pts, _route_tick = [], 0  # walked path for /go2/route, and a replan-tick counter
        _cmp_true, _cmp_est = [], []     # /go2/odom_compare: truth and estimated base path
        _stuck_hist = _collections.deque(maxlen=_STUCK_STEPS // 100 + 1)   # STUCK_STEPS: true position every 100 steps
        if GUIDANCE == "perception":
            _stair_seeker.reset()
            _percep_climbing = False
            _percep_descend = False
            _percep_start_z, _percep_travel = None, 0.0
            _extra_obs = []
        if route_pub is not None:
            try:
                route_pub.publish(_route_marker("", 0, 0, 0.0, action=3))  # new episode: clear the old route
                if odom_cmp_pub is not None:
                    odom_cmp_pub.publish(_route_marker("", 0, 0, 0.0, action=3))
            except Exception as e:
                print("[viplanner] WARNING: route marker publish failed:", repr(e))

        # stall watchdog: heading_error, the centerline assist, and the wall-repulsion escape are
        # three independent terms all writing into target_wz now -- confirmed twice (once at a
        # door-frame corner, once on Stair B) that they can settle into a standoff where they net
        # to ~0 regardless of a large heading_error, freezing the robot in place indefinitely
        # (action_delta near-zero too -- a real "stuck", not just slow progress). Rather than
        # trying to enumerate and patch every possible cancellation between three blended terms,
        # this just checks real displacement periodically and forces a decisive turn if it hasn't
        # moved -- robust to whatever combination of terms caused the standoff.
        STALL_CHECK_INTERVAL = 200  # steps
        STALL_MOVE_THRESHOLD = 0.15  # meters of net displacement expected over that many steps
        STALL_RECOVERY_DURATION = 80  # steps of forced turning once triggered
        # retreat-and-realign: a turn-in-place recovery can't get past a wall that runs the whole
        # length of a corridor -- confirmed via a real run stuck for 1000+ steps just outside a
        # stair flight's own guard-rail wall (y drifted past the wall, onto the open floor beside
        # the stairs, with no gap in that wall except back at the flight's own entrance). When a
        # stall is detected AND the robot is genuinely close to a wall, retreat ALONG that specific
        # wall's own long axis toward whichever end is nearer (not a hardcoded world direction --
        # this file is scene-agnostic) instead of just turning in place, so it has a chance to clear
        # the wall's own length and re-approach the entrance correctly.
        STALL_BACKUP_MAX_STEPS = 400  # steps of forced retreat once triggered
        _stall_check_dist = None
        _stall_check_pos = None
        _tipped_steps = 0  # consecutive steps with the body tipped over, see FELL OVER check
        # VIPLANNER_RATES pipeline state: latest depth frame (+ its capture pose / time / feet height),
        # latest semantics (+ the capture time of the depth it was built from), next due times
        _lat_depth = _lat_depth_pos = _lat_depth_quat = _lat_depth_t = _lat_cam_h = None
        _lat_sem = _lat_sem_src_t = None
        _next_depth_t = _next_sem_t = _next_plan_t = timeline.get_current_time()
        _sem_age_log = []
        active_aabbs = aabbs
        nav_aabbs = [] if _SCENE_PERCEP else active_aabbs   # what navigation may read (SCENE_SRC)
        if _GHOST:
            _gw, _gx, _gy, _gz = (float(v) for v in np.asarray(start_quat)[0])
            _ghost_yaw = math.atan2(2 * (_gw * _gz + _gx * _gy), 1 - 2 * (_gy * _gy + _gz * _gz))
            _ghost_pos = np.asarray(start_pos)[0].astype(np.float64).copy()
            _ghost_prev_t = timeline.get_current_time()
            _ghost_path, _ghost_plans = [], []
        _stall_recovery_left = 0
        _stall_recovery_sign = 1.0
        _stall_backup_left = 0
        _stall_backup_target = None
        # nested stuck-during-retreat check: the retreat's own heading calc depends on base_pos and
        # base_quat -- if the robot is genuinely physically wedged (not just blocked by a wall it
        # can route around), both stay frozen, so retreat_heading_error also freezes near whatever
        # it first computed (observed: stuck near 0 for 4000+ steps straight, producing a token
        # wz~-0.03 that never actually turns the robot). Same class of standoff the outer stall
        # watchdog above exists to catch, just one level down -- track real displacement during the
        # retreat itself and bail to the turn-in-place recovery (no dependence on translating, so it
        # has a real chance of breaking a physical wedge) if the retreat isn't actually moving it.
        STALL_BACKUP_CHECK_INTERVAL = 150  # steps
        STALL_BACKUP_MOVE_THRESHOLD = 0.1  # meters
        _stall_backup_check_pos = None
        _stall_backup_check_left = 0
        seeking_stairs = False  # set for real inside the replan block; safe default for status prints
        near_stairs_entrance = False  # same -- safe default for status prints before the first replan

        print(f"[viplanner] episode {episode}: starting control loop, waypoint 1/{len(waypoints)} =", goal_np)
        reached = False

        # --- diagnostics: is choppiness a render-frame-timing thing, is a "surge" a jump in the
        # vx/wz command itself (our control logic), or a jump in the raw policy action (the motor/
        # gait itself)? Tracked separately so the three can't be confused with each other.
        _diag_last_t = time.time()
        _diag_dts = []
        _diag_vx_deltas = []
        _diag_wz_deltas = []
        _diag_action_deltas = []
        _diag_fear_prev = None
        _diag_fear_deltas = []

        for step in range(1, max_steps + 1):
            await app.next_update_async()
            _diag_now = time.time()
            _diag_dts.append(_diag_now - _diag_last_t)
            _diag_last_t = _diag_now
            _prev_vx, _prev_wz = vx, wz

            # Confirmed via a real ~2 hour, 79-episode run: PhysX's articulation view can go
            # transiently unavailable for a single frame ("Physics Simulation View is not created
            # yet" warning, immediately followed by get_angular_velocities() returning a bare
            # 0-dimensional array instead of (1,3), so `[0]` throws IndexError) without the rest of
            # the simulation actually breaking -- get_world_poses() right above it succeeded the
            # same frame. Retry a couple of frames rather than let one transient glitch kill an
            # otherwise-fine multi-hour run.
            for _phys_read_attempt in range(3):
                try:
                    base_pos_arr, base_quat_arr = dog_art.get_world_poses()
                    base_pos = np.asarray(base_pos_arr)[0]
                    if _logic_z_off:
                        # (ghost float height, or a robot taller than Go2 -- see ROBOT_LOGIC_Z_OFFSET)
                        # The guidance logic's height tests (on a tread? topped out? climbable?) all
                        # assume the base rides ~0.30m above what it stands on. Floating higher
                        # (VIPLANNER_GHOST_HEIGHT) made "topped out" fire two treads early. Hand the
                        # logic a base at the real standing height; only the camera (below) and the
                        # visible body sit at the float height.
                        base_pos = base_pos.copy()
                        base_pos[2] -= _logic_z_off
                    base_quat = np.asarray(base_quat_arr)[0]  # wxyz
                    # the sim's own pose, kept for the episode-end checks when POSE=vio replaces base_pos
                    _true_base_pos, _true_base_quat = base_pos, base_quat
                    ang_vel_world = np.asarray(dog_art.get_angular_velocities())[0]
                    dof_pos = np.asarray(dog_art.get_joint_positions(joint_indices=_JOINT_IDX))[0]
                    dof_vel = np.asarray(dog_art.get_joint_velocities(joint_indices=_JOINT_IDX))[0]
                    # joint torque as the drive applied it (motor current on the real robot), for
                    # leg odometry's foot contact; None if this API is missing
                    try:
                        dof_effort = np.asarray(dog_art.get_measured_joint_efforts(joint_indices=_JOINT_IDX))[0]
                    except Exception:
                        dof_effort = None
                    break
                except IndexError as e:
                    print(f"[viplanner] WARNING: transient physics-view read failure at step {step} "
                          f"(attempt {_phys_read_attempt + 1}/3): {e!r} -- retrying next frame")
                    await app.next_update_async()
            else:
                print(f"[viplanner] WARNING: physics-view read still failing after 3 attempts at "
                      f"step {step} -- skipping this control step")
                continue

            # Explicit user request ("好，先做腿部里程計"): leg odometry update, every step (joint
            # encoders are read every step anyway, unlike the camera) -- see its own state-init
            # comment above for scope (diagnostic-only). Wrapped in try/except for the same reason as
            # the VO block: a diagnostic side-channel must never be able to take down real
            # navigation.
            try:
                if _leg_odom is not None:
                    # URDF-based estimate along gravity (leg_odometry.py, 2026-10-14); replaces the
                    # Go2-geometry one below, which ran the wrong way on growin
                    if _leg_odom_start_base_z is None:
                        _leg_odom_start_base_z = float(base_pos[2])
                        _leg_odom.reset(base_pos[2])   # the start height is the odometry origin
                        _lo_pos = np.array(base_pos, dtype=np.float64)   # ... and the start pose for MC_POSE=legodom
                    # IMU: gravity direction in the body frame, and vertical acceleration -- an
                    # accelerometer on the real robot; here the second difference of the body height
                    # over the last two control steps. (The articulation's velocity reading instead put
                    # -0.5 m of drift into a flat landing, 2026-10-15.)
                    _g_body = quat_rotate_inverse_wxyz(base_quat, np.array([0, 0, -1.0], dtype=np.float32))
                    _t_lo = timeline.get_current_time()
                    _dt_lo = (_t_lo - _leg_odom_prev_t) if _leg_odom_prev_t is not None else 0.0
                    _vz_lo = (float(base_pos[2]) - _leg_odom_prev_z) / _dt_lo if _dt_lo > 0 else 0.0
                    _acc_up = (_vz_lo - _leg_odom_prev_vz) / _dt_lo if (_dt_lo > 0 and _leg_odom_prev_vz is not None) else 0.0
                    _leg_odom_prev_t, _leg_odom_prev_z = _t_lo, float(base_pos[2])
                    _leg_odom_prev_vz = _vz_lo if _dt_lo > 0 else None
                    # joint torque: the drive's own (motor current on the real robot); the PD torque
                    # from last step's targets if the sim does not report it
                    _tau = dof_effort if dof_effort is not None else np.clip(
                        KP * (_leg_odom_targets - dof_pos) - KD * dof_vel, -LEG_TORQUE_LIMIT, LEG_TORQUE_LIMIT)
                    if LEG_JVEL:   # motor velocities + the IMU gyro (here the sim's base angular velocity)
                        _leg_odom.update(dof_pos, _g_body, _tau, _acc_up, _dt_lo, dof_vel=dof_vel,
                                         gyro_body=quat_rotate_inverse_wxyz(base_quat, ang_vel_world.astype(np.float32)))
                    else:
                        _leg_odom.update(dof_pos, _g_body, _tau, _acc_up, _dt_lo)
                    _contact = _leg_odom.planted
                    if _MC_POSE_ODOM:
                        # full base position from the legs (user 2026-11-17, for the multicam fusion's camera
                        # poses): a planted foot does not move in the world, so the base moved by minus its
                        # displacement relative to the base (taken in world axes, so turning is included);
                        # median over the planted feet (the height filter's own "planted"); no foot planted ->
                        # carry the last horizontal velocity for LEG_CARRY_HOLD s. Height = the height filter. Attitude = the IMU
                        # (here the sim's base orientation: roll/pitch are what an IMU gives without drift;
                        # a real IMU's yaw drifts slowly, not modelled).
                        _fw = np.stack([quat_rotate_wxyz(base_quat, f.astype(np.float32))
                                        for f in _leg_odom.kin.feet(dof_pos)]).astype(np.float64)
                        # round feet roll (user 2026-11-17, the estimate ran ~12-30% short): the centre of a
                        # planted foot moves by its world rotation x (r * up), add that back per foot
                        _Rb = np.stack([quat_rotate_wxyz(base_quat, _e) for _e in np.eye(3, dtype=np.float32)], axis=1)
                        _fR = np.einsum("ij,kjl->kil", _Rb, _leg_odom.kin.foot_rotations(dof_pos))
                        if _lo_prev_fw is not None and _dt_lo > 0:
                            if _contact.any() and _leg_odom.base_vel is not None:
                                # LEG_JVEL: the planted feet's implied base velocities in world axes (a rolling
                                # foot is in J @ qdot of its contact point, so no FOOT_ROLL_RADIUS)
                                _lo_vxy = np.median((_Rb.astype(np.float64) @ _leg_odom.base_vel[_contact].T).T[:, :2], axis=0)
                                _dxy = _lo_vxy * _dt_lo
                            elif _contact.any():
                                _roll = np.zeros((4, 2))
                                if FOOT_ROLL_RADIUS > 0 and _lo_prev_fR is not None:
                                    for _k in range(4):
                                        _roll[_k] = FOOT_ROLL_RADIUS * np.cross(
                                            rotation_vector(_fR[_k] @ _lo_prev_fR[_k].T), [0.0, 0.0, 1.0])[:2]
                                _dxy = np.median((-(_fw - _lo_prev_fw)[:, :2] + _roll)[_contact], axis=0)
                                _lo_vxy = _dxy / _dt_lo
                            else:
                                _lo_gap += _dt_lo
                                if _lo_gap > LEG_CARRY_HOLD:
                                    _lo_vxy = np.zeros(2)
                                if LEG_CARRY_TAU:
                                    _lo_vxy = _lo_vxy * math.exp(-_dt_lo / LEG_CARRY_TAU)
                                _dxy = _lo_vxy * _dt_lo
                            if _contact.any():
                                _lo_gap = 0.0
                            _lo_pos[:2] += LEG_XY_SCALE * _dxy
                        _lo_prev_fw, _lo_prev_fR = _fw, _fR
                        _lo_pos[2] = _leg_odom.base_z
                        if step % 100 == 1:
                            print(f"[viplanner] DIAG leg-odometry pose (multicam): est=({_lo_pos[0]:.2f},{_lo_pos[1]:.2f},"
                                  f"{_lo_pos[2]:.2f}) true=({base_pos[0]:.2f},{base_pos[1]:.2f},{base_pos[2]:.2f}) "
                                  f"xy drift={np.hypot(_lo_pos[0] - base_pos[0], _lo_pos[1] - base_pos[1]):.2f}m "
                                  f"z drift={_lo_pos[2] - base_pos[2]:+.2f}m (step={step})")
                    _sensor = [bool(foot_contact_sensors[leg].get_current_frame()["in_contact"]) for leg in _LEG_ORDER]
                    if _legodom_dump is not None:
                        # VIPLANNER_LEGODOM_DUMP: every step's proprioception + truth, for trying
                        # estimators offline (training_data/legodom/<name>_ep<N>.npz)
                        for _k, _v in (("step", step), ("t", timeline.get_current_time()),
                                       ("dof_pos", dof_pos), ("dof_vel", dof_vel),
                                       ("targets", _leg_odom_targets), ("g_body", _g_body), ("sensor", _sensor),
                                       ("effort", dof_effort if dof_effort is not None else np.full(12, np.nan)),
                                       ("foot_world", np.asarray(_foot_view.get_world_poses()[0]) if _foot_view is not None
                                        else np.full((4, 3), np.nan)),
                                       ("base_pos", base_pos), ("base_quat", base_quat)):
                            _legodom_dump.setdefault(_k, []).append(np.array(_v, dtype=np.float64))
                        if step % 500 == 0 or step in (50, 100, 150, 200, 300):   # early saves: falls happen in the first 200 steps
                            np.savez(f"{_legodom_dump_path}_ep{episode}.npz",
                                     **{k: np.stack(v) for k, v in _legodom_dump.items()})
                    if step % 100 == 1:
                        _cs = "".join("1" if c else "0" for c in _sensor)
                        print(f"[viplanner] DIAG leg-odometry height: base estimate={_leg_odom.base_z:+.3f}m "
                              f"true={base_pos[2]:+.3f}m drift={_leg_odom.base_z - base_pos[2]:+.3f}m "
                              f"planted={''.join('1' if c else '0' for c in _contact)} sensor={_cs} "
                              f"missed={_leg_odom.rejected} recovered={_leg_odom.recovered} (step={step} "
                              f"sim_t={_t_lo:.3f}s dt={_dt_lo:.4f}s)")
                else:
                    _leg_feet_now = go2_foot_positions_body_frame(dof_pos)
                    if _leg_odom_start_base_z is None:
                        _leg_odom_start_base_z = float(base_pos[2])
                    # Explicit user request ("好" -> real contact sensing instead of the height
                    # heuristic that failed, confirmed via a real run: estimate barely moved while the
                    # robot genuinely climbed 0.865m -- the "lowest of the 4" heuristic kept missing
                    # which foot was actually planted during the stairs gait's bigger, more irregular
                    # swing/stance pattern. ContactSensor.get_current_frame()["in_contact"] reads real
                    # PhysX contact state per foot directly as a bool -- a quadruped's own foot-force
                    # sensors give this for real, no simulator-privileged pose involved.
                    _stance_now = np.array(
                        [foot_contact_sensors[leg].get_current_frame()["in_contact"] for leg in _LEG_ORDER]
                    )
                    if _leg_odom_prev_feet is not None:
                        _stance_both = _stance_now & _leg_odom_prev_stance
                        if _stance_both.any():
                            _z_now = _leg_feet_now[:, 2]
                            _z_prev = _leg_odom_prev_feet[:, 2]
                            _leg_odom_height_estimate += float(-(_z_now[_stance_both] - _z_prev[_stance_both]).mean())
                    _leg_odom_prev_feet = _leg_feet_now
                    _leg_odom_prev_stance = _stance_now
                    if step % 100 == 1:
                        _leg_odom_true_delta = base_pos[2] - _leg_odom_start_base_z
                        print(f"[viplanner] DIAG leg-odometry height: estimate={_leg_odom_height_estimate:+.3f}m "
                              f"true_delta={_leg_odom_true_delta:+.3f}m "
                              f"drift={_leg_odom_height_estimate - _leg_odom_true_delta:+.3f}m (step={step})")
            except Exception as _leg_e:
                import traceback as _tb
                print(f"[viplanner] WARNING: leg-odometry diagnostic failed at step {step}, skipping this tick:", repr(_leg_e))
                if step <= 3:
                    _tb.print_exc()

            base_ang_vel_body = quat_rotate_inverse_wxyz(base_quat, ang_vel_world) * ANG_VEL_SCALE
            projected_gravity = quat_rotate_inverse_wxyz(base_quat, np.array([0, 0, -1.0], dtype=np.float32))
            if _nav_io is not None and step <= NAV_WAIT_MAX_STEPS and not _nav_io.vio_live():
                # until VIO is up: stand NAV_HOLD_STEPS, turn on the spot 1 s, repeat (see NAV_HOLD_STEPS).
                # Turning, not walking: in the U scene the spawn faces the invisible outer wall -- nothing to
                # track out there, and walking ahead only pushed into that wall (2026-11-04)
                vx, wz = (0.0, 0.0) if step % (NAV_HOLD_STEPS + 50) < NAV_HOLD_STEPS else (0.0, 0.6)
            commands_scaled = np.array([vx, 0.0, wz], dtype=np.float32) * COMMANDS_SCALE
            dof_pos_rel = dof_pos - DEFAULT_ANGLES
            dof_vel_scaled = dof_vel * DOF_VEL_SCALE

            obs_now = np.concatenate(
                [commands_scaled, base_ang_vel_body, projected_gravity, dof_pos_rel, dof_vel_scaled, last_actions]
            ).astype(np.float32)
            obs_history.appendleft(obs_now)
            full_obs = np.concatenate(list(obs_history))  # newest-first, 270-dim
            full_obs = np.clip(full_obs, -100.0, 100.0)

            obs_tensor = torch.from_numpy(full_obs).float().unsqueeze(0).to(device)
            with torch.no_grad():
                action = policy(obs_tensor)[0].detach().cpu().numpy()
            action = np.clip(action, -100.0, 100.0)
            _diag_action_deltas.append(float(np.abs(action - last_actions).max()))
            last_actions = action.copy()

            joint_targets = DEFAULT_ANGLES + ACTION_SCALE * action
            if _GHOST:
                joint_targets = DEFAULT_ANGLES.copy()  # no gait: the base is moved kinematically below
            dog_art.set_joint_position_targets(joint_targets[None, :], joint_indices=_JOINT_IDX)
            _leg_odom_targets = joint_targets

            cam_world_pos = base_pos + quat_rotate_wxyz(base_quat, CAMERA_LOCAL_POS)
            if _logic_z_off:
                cam_world_pos = cam_world_pos + np.array([0.0, 0.0, _logic_z_off], dtype=np.float32)
            cam_world_quat = quat_mul_wxyz(base_quat, CAMERA_LOCAL_QUAT_WXYZ)
            camera.set_world_pose(cam_world_pos, cam_world_quat, camera_axes="world")
            for _ec in _extra_cams + _mc_cams:
                _ec["world_pos"] = base_pos + quat_rotate_wxyz(base_quat, _ec["pos"])
                if _logic_z_off:
                    _ec["world_pos"] = _ec["world_pos"] + np.array([0.0, 0.0, _logic_z_off], dtype=np.float32)
                _ec["world_quat"] = quat_mul_wxyz(base_quat, _ec["quat"])
                _ec["cam"].set_world_pose(_ec["world_pos"], _ec["world_quat"], camera_axes="world")
            if _MULTICAM:
                # the rendered image shows the camera where it was placed a few control steps earlier (2 per
                # history.md 11-04; 3 fits best with CONTROL_HZ=50, 2026-11-17): keep the last few poses
                if _MC_POSE_ODOM and _lo_pos is not None:   # (also on with POSE=legodom)
                    # the fusion gets the cameras where the leg odometry thinks they are; rendering stays at the truth
                    _ob = _lo_pos.astype(np.float32) + np.array([0.0, 0.0, _logic_z_off], dtype=np.float32)
                    _mc_pose_hist.append({"front": (_ob + quat_rotate_wxyz(base_quat, CAMERA_LOCAL_POS), cam_world_quat.copy()),
                                          **{c["name"]: (_ob + quat_rotate_wxyz(base_quat, c["pos"]), c["world_quat"].copy())
                                             for c in _mc_cams}})
                else:
                    _mc_pose_hist.append({"front": (cam_world_pos.copy(), cam_world_quat.copy()),
                                          **{c["name"]: (c["world_pos"].copy(), c["world_quat"].copy()) for c in _mc_cams}})

            # third-person chase view: sits behind + above the dog, looking at it. Moves the
            # viewport's own perspective camera (not the ViPlanner sensor camera above), so this
            # is purely for watching -- has no effect on navigation/control.
            # Throttled to every 4th step (~15Hz, still smooth) instead of every step (~60Hz):
            # set_camera_view goes through omni.kit's undoable ViewportCameraState machinery, and
            # calling it at full control-loop rate for hundreds of steps appears to accumulate
            # cost over time (observed: CPU climbing continuously, base position frozen, on the
            # stairs scene once this was added -- not reproduced with the sensor camera's own
            # set_world_pose, which is a plain USD op with no command-stack involvement).
            # the chase camera (a plain USD pose, no command stack) moves + publishes every 2nd step: at the
            # ~20 steps/s the sim really runs, every 8th step gave rviz only ~2.5 frames/s (2026-11-03)
            if (not _free_camera and step % 4 == 1) or (_chase_cam is not None and step % 2 == 1):
                # the view stays behind the dog but doesn't swing with its head (user 2026-11-03): heading =
                # the body's yaw through a slow low-pass (~4 s), so quick side-to-side sway is filtered out
                # and a real turn swings the camera round behind it over a few seconds. (A walking-direction
                # version started from the spawn heading and sat in FRONT of the dog after it turned round.)
                _cf = _chase_follow
                _bf = quat_rotate_wxyz(base_quat, np.array([1.0, 0.0, 0.0], dtype=np.float32))
                _byaw = math.atan2(_bf[1], _bf[0])
                if _cf["dir"] is None:
                    _cf["dir"] = _byaw
                _cf["dir"] += 0.06 * math.atan2(math.sin(_byaw - _cf["dir"]), math.cos(_byaw - _cf["dir"]))
                forward_dir = np.array([math.cos(_cf["dir"]), math.sin(_cf["dir"]), 0.0], dtype=np.float32)
                # position low-passed too (user: "左右晃的時候不要跟著它晃，跟著它前進就好"): the body's
                # side-to-side sway averages out, forward progress (and stairs height) still comes through
                if _cf.get("cam_pos") is None:
                    _cf["cam_pos"] = base_pos.astype(np.float32).copy()
                _cf["cam_pos"] = 0.9 * _cf["cam_pos"] + 0.1 * base_pos.astype(np.float32)
                chase_eye = _cf["cam_pos"] - forward_dir * CHASE_DIST + np.array([0.0, 0.0, CHASE_HEIGHT], dtype=np.float32)
                chase_target = _cf["cam_pos"] + np.array([0.0, 0.0, 0.25], dtype=np.float32)
                # user 2026-11-19 (fire scene): walls must not hide the dog, at a constant distance ("不要忽遠忽近
                # ... 牆要透明"). The eye stays put; the target -> eye segment is tested against the scene AABBs
                # (slab method) and the chase cameras' NEAR CLIP is pushed past the last box cutting it, so the
                # wall is clipped away in the viewport / chase view only -- the dog's sensor camera (ViPlanner's
                # depth / rgb / semantics) still sees it. Capped 0.5 m short of the target (the dog stays in view).
                if _cf.get("boxes") is None:
                    _cf["boxes"] = np.array([a[:6] for a in aabbs], dtype=np.float32).reshape(-1, 6)
                    _cf["near"] = None
                _seg = chase_target - chase_eye
                _seg_len = float(np.linalg.norm(_seg))
                _near = 0.05
                if _seg_len > 1e-3 and len(_cf["boxes"]):
                    _bx = _cf["boxes"]
                    _inv = 1.0 / np.where(np.abs(_seg) < 1e-6, 1e-6, _seg)
                    _t0 = (_bx[:, 0::2] - chase_eye) * _inv
                    _t1 = (_bx[:, 1::2] - chase_eye) * _inv
                    _tin = np.minimum(_t0, _t1).max(axis=1)
                    _tout = np.maximum(_t0, _t1).min(axis=1)
                    # cuts the segment, and the target is not inside the box (e.g. the slab it stands on)
                    _hit = (_tin <= _tout) & (_tout > 0.0) & (_tin < 1.0) & (_tout < 1.0)
                    if _hit.any():
                        _near = float(np.clip(_tout[_hit].max() * _seg_len + 0.05, 0.05, max(0.05, _seg_len - 0.5)))
                if _near != _cf["near"]:
                    _cf["near"] = _near
                    if not _HEADLESS and not _free_camera:
                        try:
                            # the stock /OmniverseKit_Persp ignored an authored clippingRange (the view went black
                            # with the eye inside the 2F slab, 2026-11-19), so the viewport looks through its own
                            # camera prim, whose clipping range the renderer does use
                            from pxr import Gf as _Gf, UsdGeom as _UsdGeom
                            if _cf.get("vcam") is None:
                                _cf["vcam"] = _UsdGeom.Camera.Define(stage, "/World/ViewportChaseCam")
                                _cf["vcam"].CreateFocalLengthAttr(18.147)
                                _cf["vcam"].CreateHorizontalApertureAttr(20.955)
                                _cf["vcam"].CreateVerticalApertureAttr(15.2908)
                                from omni.kit.viewport.utility import get_active_viewport
                                get_active_viewport().camera_path = "/World/ViewportChaseCam"
                                print("[viplanner] viewport camera -> /World/ViewportChaseCam (chase, wall near-clip)", flush=True)
                            _cf["vcam"].GetClippingRangeAttr().Set(_Gf.Vec2f(_near, 1.0e5))
                        except Exception as e:
                            print("[viplanner] WARNING: chase near clip failed:", repr(e))
                    if _chase_cam is not None:
                        _chase_cam.set_clipping_range(near_distance=_near, far_distance=100.0)
                if step % 50 == 1:
                    print(f"[viplanner] chase camera step={step}: near clip {_cf['near']:.2f} m of {_seg_len:.2f} m "
                          f"eye=({chase_eye[0]:.2f},{chase_eye[1]:.2f},{chase_eye[2]:.2f}) "
                          f"target=({chase_target[0]:.2f},{chase_target[1]:.2f},{chase_target[2]:.2f})", flush=True)
                if not _HEADLESS and not _free_camera and step % 4 == 1:  # FREE_CAMERA=1: the user drives the viewport
                    set_camera_view(chase_eye, chase_target,
                                    camera_prim_path="/World/ViewportChaseCam" if _cf.get("vcam") else "/OmniverseKit_Persp")
                if _chase_cam is not None:
                    _cd = chase_target - chase_eye
                    _cy, _cp = math.atan2(_cd[1], _cd[0]), -math.atan2(_cd[2], math.hypot(_cd[0], _cd[1]))
                    _chase_cam.set_world_pose(chase_eye, quat_mul_wxyz(
                        np.array([math.cos(_cy / 2), 0.0, 0.0, math.sin(_cy / 2)], dtype=np.float32),
                        np.array([math.cos(_cp / 2), 0.0, math.sin(_cp / 2), 0.0], dtype=np.float32)), camera_axes="world")
                    if _chase_pub is not None and step % 6 == 1:  # every 3rd chase update: each publish cost ~35 ms (2026-11-03)
                        try:
                            _crgba = _chase_cam.get_rgba()
                            if _crgba is not None and getattr(_crgba, "ndim", 0) == 3:
                                import array as _array
                                from sensor_msgs.msg import Image as _Image
                                _crgb = np.ascontiguousarray(np.asarray(_crgba)[..., :3], dtype=np.uint8)
                                _cm = _Image()
                                _cm.header.frame_id = "chase_camera"
                                _cm.height, _cm.width = _crgb.shape[:2]
                                _cm.encoding, _cm.is_bigendian, _cm.step = "rgb8", 0, _crgb.shape[1] * 3
                                _cm.data = _array.array("B", _crgb.tobytes())
                                _chase_pub.publish(_cm)
                        except Exception as e:
                            print("[viplanner] WARNING: chase view publish failed:", repr(e))

            # nav stack I/O after every camera is placed with the true pose (see _NAV_STACK)
            if _nav_io is not None:
                try:
                    _nav_io.set_camera_time()
                    _nav_raw_pos = base_pos + np.array([0.0, 0.0, _logic_z_off], dtype=np.float32) if _logic_z_off else base_pos
                    _nav_io.record_truth(_nav_raw_pos, base_quat)
                    if step % NAV_GRAY_EVERY == 0:
                        _nav_rgba = camera.get_rgba()
                        if _nav_rgba is not None and getattr(_nav_rgba, "ndim", 0) == 3:
                            _nav_io.publish_gray(np.asarray(_nav_rgba))
                    if step % NAV_DEPTH_EVERY == 0:
                        _nav_depth = camera.get_depth()
                        if _nav_depth is not None:
                            _nav_io.publish_depth(np.asarray(_nav_depth))
                    _nav_io.spin(rclpy)
                    _vw = _nav_io.vio_world()
                    if _vw is not None and step % 100 == 0:
                        _vyaw = math.degrees(math.atan2(2 * (_vw[2][0] * _vw[2][3] + _vw[2][1] * _vw[2][2]),
                                                        1 - 2 * (_vw[2][2] ** 2 + _vw[2][3] ** 2)))
                        _tyaw = math.degrees(math.atan2(2 * (base_quat[0] * base_quat[3] + base_quat[1] * base_quat[2]),
                                                        1 - 2 * (base_quat[2] ** 2 + base_quat[3] ** 2)))
                        print(f"[viplanner] DIAG VIO error: xy={np.linalg.norm(_vw[1][:2] - _nav_raw_pos[:2]):.3f}m "
                              f"z={_vw[1][2] - _nav_raw_pos[2]:+.3f}m yaw={(_vyaw - _tyaw + 180) % 360 - 180:+.1f}deg "
                              f"age={_nav_io.t - _vw[0]:.2f}s (step={step})")
                    if _POSE_VIO and _vw is not None and _nav_io.vio_live():
                        # guidance from here on sees the estimate (same logic-height convention as above)
                        base_pos = np.asarray(_vw[1], dtype=np.float32)
                        if _logic_z_off:
                            base_pos = base_pos - np.array([0.0, 0.0, _logic_z_off], dtype=np.float32)
                        base_quat = np.asarray(_vw[2], dtype=np.float32)
                except Exception as _nav_e:
                    if step % 200 == 0:
                        print(f"[viplanner] WARNING: nav stack I/O failed at step {step}:", repr(_nav_e))
            # POSE=legodom: from here on ViPlanner and the guidance see the leg-odometry position (logic height,
            # like base_pos); the camera was already placed / rendered with the truth above
            _vip_cam_pos = cam_world_pos
            if _POSE_ODOM and _lo_pos is not None:
                base_pos = _lo_pos.astype(np.float32)
                if _ODOM_GHOST and step % 3 == 0:
                    _draw_odom_ghost(base_pos, _true_base_pos, base_quat)
                _vip_cam_pos = base_pos + quat_rotate_wxyz(base_quat, CAMERA_LOCAL_POS)
                if _logic_z_off:
                    _vip_cam_pos = _vip_cam_pos + np.array([0.0, 0.0, _logic_z_off], dtype=np.float32)
            if _RATES is None:
                _do_plan = step % REPLAN_EVERY_N_STEPS == 1
            else:
                _t_now = timeline.get_current_time()
                if _t_now >= _next_depth_t:
                    _next_depth_t = max(_next_depth_t + 1.0 / _RATES[0], _t_now)
                    _d = _get_depth(cam_world_pos, cam_world_quat)
                    if _d is not None:
                        _lat_depth = np.asarray(_d, dtype=np.float32)
                        if smoke_zone_z_min is not None and base_pos[2] >= smoke_zone_z_min and _SMOKE_SEVERITY > 0.0:
                            _lat_depth = _apply_smoke_degradation(_lat_depth, _SMOKE_SEVERITY)
                        _lat_depth_pos = np.array(cam_world_pos, dtype=np.float32)
                        _lat_depth_quat = wxyz_to_xyzw(cam_world_quat)
                        _lat_depth_t = _t_now
                        _feet_w = np.array([quat_rotate_wxyz(base_quat, f)
                                            for f in go2_foot_positions_body_frame(dof_pos)])
                        _lat_cam_h = float(quat_rotate_wxyz(base_quat, CAMERA_LOCAL_POS)[2]
                                           - (_feet_w[:, 2].mean() - GO2_FOOT_RADIUS))
                        if _GHOST or ROBOT != "go2":  # (the leg FK above is Go2's geometry)
                            _lat_cam_h = float((_ghost_h if _GHOST else ROBOT_STAND_HEIGHT)
                                               + quat_rotate_wxyz(base_quat, CAMERA_LOCAL_POS)[2])
                if _t_now >= _next_sem_t and _lat_depth is not None:
                    _next_sem_t = max(_next_sem_t + 1.0 / _RATES[1], _t_now)
                    if _USE_GEO_V2:
                        _lat_sem = _geo_v2.to_color(_geo_v2.classify(
                            _lat_depth, _lat_depth_quat, _lat_cam_h, CAMERA_HFOV_DEG,
                            min_range=GEO_V2_MIN_RANGE)[0])
                    else:
                        _lat_sem = semantic_color_image_with_points(
                            _lat_depth, _lat_depth_pos, _lat_depth_quat, active_aabbs, CAMERA_HFOV_DEG)[0]
                    if _USE_M2F:
                        _lat_sem = _m2f_segment(_lat_sem)
                    _lat_sem_src_t = _lat_depth_t
                _do_plan = _t_now >= _next_plan_t and _lat_sem is not None
                if _do_plan:
                    _next_plan_t = max(_next_plan_t + 1.0 / _RATES[2], _t_now)
                    _sem_age_log.append(_lat_depth_t - _lat_sem_src_t)
                    if len(_sem_age_log) >= 50:
                        print(f"[viplanner] rates: semantics older than the depth it is paired with by "
                              f"mean {1000 * np.mean(_sem_age_log):.0f} ms, max {1000 * np.max(_sem_age_log):.0f} ms")
                        _sem_age_log = []

            if _do_plan:
                _prof["_t"] = time.perf_counter()
                depth = _lat_depth if _RATES is not None else _get_depth(cam_world_pos, cam_world_quat)
                if depth is not None:
                    depth_np = np.asarray(depth, dtype=np.float32)
                    if _MULTICAM:   # cam_front's sensor range from the xacro (no depth outside it)
                        depth_np = np.where((depth_np >= MULTICAM_FRONT_RANGE[0]) & (depth_np <= MULTICAM_FRONT_RANGE[1]),
                                            depth_np, np.inf).astype(np.float32)
                    if (_RATES is None and smoke_zone_z_min is not None and base_pos[2] >= smoke_zone_z_min
                            and _SMOKE_SEVERITY > 0.0):
                        depth_np = _apply_smoke_degradation(depth_np, _SMOKE_SEVERITY)

                    # Explicit user request ("用這個方式好了"): frame-to-frame depth ICP visual
                    # odometry, diagnostic-only (see its own state-init comment above for why not
                    # yet wired into any decision). Uses the SAME smoke-degraded depth_np the network
                    # itself sees -- a real VO pipeline would be hurt by smoke too, so this is the
                    # honest worst-case test, not a cleaner synthetic one. Wrapped in one try/except
                    # spanning the whole block -- this is purely a diagnostic side-channel, so any
                    # unexpected failure here must degrade to "skip this tick's VO update," never
                    # crash the real navigation loop around it.
                    try:
                        if _vo_start_base_z is None:
                            _vo_start_base_z = float(base_pos[2])
                        _vo_cam_pts = reproject_depth_to_camera_local(depth_np, CAMERA_HFOV_DEG)
                        _vo_valid = np.isfinite(_vo_cam_pts).all(axis=-1) & (depth_np < 10.0)
                        _vo_valid_pts = _vo_cam_pts[_vo_valid]
                        # Capped at 800 (not more): brute-force ICP's per-iteration cost is O(n^2),
                        # and this whole block runs synchronously inside the replan tick, competing
                        # with ViPlanner's own inference for the same ~150ms budget -- 800 points x
                        # 15 iterations stays well under that without a noticeable extra stall.
                        if _vo_valid_pts.shape[0] > 800:
                            _vo_sel = np.random.default_rng(step).choice(_vo_valid_pts.shape[0], 800, replace=False)
                            _vo_valid_pts = _vo_valid_pts[_vo_sel]
                        # "up" in the camera's own local frame this tick, derived the same way
                        # HIMLoco's own gravity observation already is (quat_rotate_inverse of world
                        # +Z/-gravity) -- a real IMU gives you gravity-relative attitude for real, so
                        # this is a legitimate stand-in, unlike base_pos itself.
                        _vo_up_now = quat_rotate_inverse_wxyz(cam_world_quat, np.array([0.0, 0.0, 1.0], dtype=np.float32))
                        if _vo_prev_points is not None and _vo_valid_pts.shape[0] >= 20 and _vo_prev_points.shape[0] >= 20:
                            _, _vo_t = icp_point_to_point(_vo_valid_pts, _vo_prev_points)
                            _vo_height_estimate += float(np.dot(_vo_t, _vo_prev_up))
                        _vo_prev_points = _vo_valid_pts
                        _vo_prev_up = _vo_up_now
                        if step % 100 == 1:
                            _vo_true_delta = base_pos[2] - _vo_start_base_z
                            print(f"[viplanner] DIAG VO height: estimate={_vo_height_estimate:+.3f}m "
                                  f"true_delta={_vo_true_delta:+.3f}m drift={_vo_height_estimate - _vo_true_delta:+.3f}m "
                                  f"(step={step}, n_pts={_vo_valid_pts.shape[0]})")
                    except Exception as _vo_e:
                        print(f"[viplanner] WARNING: VO diagnostic failed at step {step}, skipping this tick:", repr(_vo_e))

                    cam_quat_xyzw = wxyz_to_xyzw(cam_world_quat)
                    # once past waypoint 3 (the landing / Stair-B junction -- index 2 in the current
                    # 5-waypoint layout, so wp_idx==3 once reached), Stair A is reclassified as a
                    # wall in what the network sees -- see aabbs_stair_a_blocked above. MUST stay
                    # ahead of the actual Stair-A climb: wp_idx>=1 (this used to be right, back when
                    # waypoint index 1 WAS the landing in an older, shorter waypoint list) blocked
                    # Stair A the instant the robot reached waypoint 1 -- the stair-A *entrance* in
                    # the current 5-waypoint layout -- wiping it from the semantic image before the
                    # robot had climbed a single step. Confirmed via a real run: the robot then had
                    # no SEG_ID_STAIRS geometry left nearby to seek except Stair B, and got pulled
                    # north into Stair B's corridor instead of ever climbing Stair A.
                    # `_stair_a_cleared` (see its own comment near _stair_a_max_x above): a
                    # waypoint-index-independent OR condition, latched permanently once true, so
                    # this also works correctly in L_SHAPED_SINGLE_GOAL mode where wp_idx never
                    # advances past 0. Gated on `_stair_a_ever_climbed` so a robot that spawns EAST
                    # of Stair A's own extent (never having climbed it) doesn't have this fire on
                    # step 1 purely from its own starting position.
                    # 0.45m: comfortably above the robot's own normal standing height on FLAT ground
                    # (observed ~0.28-0.35m throughout this file's own diagnostics), so this only
                    # fires on genuine climbing progress -- a plain fraction of _stair_a_max_z alone
                    # (e.g. 0.3 * 0.60 = 0.18) would sit BELOW that normal standing baseline and be
                    # trivially true just standing at Stair A's own ground-level entrance.
                    if (_stair_a_min_x is not None and _stair_a_max_x is not None
                            and _stair_a_min_x <= base_pos[0] <= _stair_a_max_x
                            and base_pos[2] > 0.45):
                        _stair_a_ever_climbed = True
                    if _stair_a_ever_climbed and _stair_a_max_x is not None and base_pos[0] > _stair_a_max_x:
                        _stair_a_cleared = True
                    # Explicit user request, confirmed via a real run: the latch above is one-way by
                    # design (correct for the L-shaped scene, where Stair A is genuinely done once
                    # past it and Stair B is the real next step) -- but catastrophic for a
                    # SINGLE-FLIGHT scene: the robot fell back down mid-climb (X briefly exceeded the
                    # flight's own exit boundary while still mid-air/mid-step, latching
                    # _stair_a_cleared=True, before it actually landed on the destination floor), and
                    # with the ONLY flight then permanently reclassified as a wall, it had nowhere
                    # left to go for the rest of the 13000-step budget (seeking_stairs stuck False,
                    # wandering with no target). Unlatch if height drops back near normal ground level
                    # (same 0.45m threshold used to detect genuine climbing progress) -- if it's
                    # fallen back down, it needs the flight again, whatever X it happens to be at.
                    if _stair_a_cleared and base_pos[2] < 0.45:
                        _stair_a_cleared = False
                        _stair_a_ever_climbed = False
                    if block_first_flight_after_wp is None:
                        active_aabbs = aabbs
                    else:
                        active_aabbs = (aabbs_stair_a_blocked
                                        if (wp_idx >= block_first_flight_after_wp or _stair_a_cleared) else aabbs)
                    nav_aabbs = [] if _SCENE_PERCEP else active_aabbs
                    _lap("depth")
                    # M2F_ASYNC + ISAAC_SEM (2026-12-08, T3 "更快"): Mask2Former's classes replace the box semantics
                    # and the ground-truth view comes from Isaac's annotator, so the box semantics are only needed
                    # when no segmentation has come back yet -- computed then (below), not every replan
                    _lazy_box_sem = _M2F_ASYNC and _isaac_sem and not collecting
                    if _lazy_box_sem:
                        sem, world_xyz = None, reproject_depth_to_world(depth_np, cam_world_pos, cam_quat_xyzw,
                                                                         CAMERA_HFOV_DEG)
                    else:
                        sem, world_xyz = semantic_color_image_with_points(
                            depth_np, cam_world_pos, cam_quat_xyzw, active_aabbs, CAMERA_HFOV_DEG
                        )
                    if _USE_GEOMETRIC_SEMANTIC:
                        # Real-hardware feasibility test (see the import block's comment). Only
                        # `sem` -- what actually gets fed to VIPlannerAlgo.plan_dual below -- is
                        # replaced; `world_xyz` above still comes from the ground-truth path (only
                        # used for the rviz2 point-cloud publish, not navigation) and every other
                        # control-loop mechanism (wall-repulsion, virtual edge walls,
                        # seeking_stairs) still reads `aabbs`/`active_aabbs` regardless of this
                        # flag -- this test isolates ONE question: can the network itself navigate
                        # from depth-only floor/obstacle perception, before touching anything else.
                        #
                        # geometric_semantic.py's own default `ground_height=0.35` is an ABSOLUTE
                        # world-z cutoff -- correct for the flat single-level terrain it was
                        # designed for, but wrong here: once climbing, the tread the robot is
                        # actually standing on is itself well above 0.35m of absolute world z, so
                        # the unmodified default would misclassify the robot's own current step as
                        # an obstacle. Make it relative to the robot's CURRENT base height instead
                        # (base_pos[2] + a margin comfortably covering one riser's rise), so "floor"
                        # tracks wherever the robot currently stands, the same generalization this
                        # session's earlier `_CLIMB_RISE_LIMIT` control-logic fix already applied at
                        # the AABB-lookup level -- here it's applied at the raw-depth level instead.
                        _h, _w = depth_np.shape
                        _hfov = math.radians(CAMERA_HFOV_DEG)
                        _fx = _w / (2 * math.tan(_hfov / 2))
                        _depth_t = torch.from_numpy(depth_np).to(device)
                        _cam_pos_t = torch.tensor(cam_world_pos, dtype=torch.float32, device=device)
                        _cam_quat_t = torch.tensor(cam_world_quat, dtype=torch.float32, device=device)
                        _sem_t = compute_geometric_semantic(
                            _depth_t, _cam_pos_t, _cam_quat_t,
                            fx=_fx, fy=_fx, cx=_w / 2.0, cy=_h / 2.0,
                            ground_height=float(base_pos[2]) + 0.30,
                        )
                        sem = _sem_t.cpu().numpy()
                    if _USE_GEO_V2:
                        # camera height above the feet, gravity-aligned: leg FK (joint encoders) +
                        # base orientation (IMU on a real robot) + the fixed camera mount -- no
                        # world position involved
                        _feet_w = np.array([quat_rotate_wxyz(base_quat, f)
                                            for f in go2_foot_positions_body_frame(dof_pos)])
                        _cam_rel = quat_rotate_wxyz(base_quat, CAMERA_LOCAL_POS)
                        _cam_h = float(_cam_rel[2] - (_feet_w[:, 2].mean() - GO2_FOOT_RADIUS))
                        if _GHOST or ROBOT != "go2":  # floating, or not Go2's leg geometry
                            _cam_h = float((_ghost_h if _GHOST else ROBOT_STAND_HEIGHT) + _cam_rel[2])
                        _geo_cls, _ = _geo_v2.classify(depth_np, cam_quat_xyzw, _cam_h, CAMERA_HFOV_DEG,
                                                       min_range=GEO_V2_MIN_RANGE)
                        sem = _geo_v2.to_color(_geo_cls)
                        if step % 400 == 1:
                            print(f"[viplanner] geo_v2: cam height above feet {_cam_h:.3f}m "
                                  f"(sim truth cam z {cam_world_pos[2]:.2f})")

                    _lap("gt_sem")
                    _sem_truth = sem   # before Mask2Former replaces it (for /go2/semantic_truth)
                    if _USE_M2F and _RATES is None:
                        if _M2F_ROS:
                            _m2f_ros["sync"] = (depth_np, cam_world_pos, cam_world_quat)
                            # the camera on the estimated base (POSE=legodom): same mount and attitude, the
                            # base position error added (base_pos is the estimate, _true_base_pos the sim's)
                            _m2f_ros["cam_odom_pos"] = (np.asarray(cam_world_pos, dtype=np.float64)[:3]
                                                        + np.asarray(base_pos, dtype=np.float64)[:3]
                                                        - np.asarray(_true_base_pos, dtype=np.float64)[:3])
                            if _leg_odom is not None:
                                # /camera/feet_height (user 2026-11-25, depth geometry check of Mask2Former in
                                # m2f_worker.py --rgbd-geo): camera height above the feet along gravity from leg FK
                                # (URDF, the foot mesh's lowest point) + IMU attitude, median over the leg odometry's
                                # planted feet (the lowest ones if none) -- as rgbd_smoothing.GeometryPrior.camera_inputs
                                _gb = quat_rotate_inverse_wxyz(base_quat, np.array([0, 0, -1.0], dtype=np.float32)).astype(np.float64)
                                _pf = _leg_odom.kin.feet(dof_pos)
                                if _leg_odom.foot_verts is not None:
                                    _Rf = _leg_odom.kin.foot_rotations(dof_pos)
                                    _pf = np.array([_pf[k] + _Rf[k] @ _V[np.argmax(_V @ (_Rf[k].T @ _gb))]
                                                    for k, _V in enumerate(_leg_odom.foot_verts)])
                                _below = _pf @ _gb
                                _use = _leg_odom.planted if _leg_odom.planted.any() else _below >= _below.max() - 0.03
                                _m2f_ros["feet_height"] = float(-(np.asarray(CAMERA_LOCAL_POS, dtype=np.float64) @ _gb)
                                                                + np.median(_below[_use]))
                        sem = _m2f_segment(sem)
                        if sem is None:   # _lazy_box_sem and no segmentation back yet
                            sem = semantic_color_image_with_points(
                                depth_np, cam_world_pos, cam_quat_xyzw, active_aabbs, CAMERA_HFOV_DEG)[0]
                        if _MULTICAM and _m2f_ros.get("fused_depth_now") is not None \
                                and _m2f_ros["fused_depth_now"].shape == depth_np.shape:
                            depth_np = _m2f_ros["fused_depth_now"]   # 4-camera fused depth (multicam_fusion_node.py)
                    _lap("m2f")
                    if _RATES is not None:
                        sem = _lat_sem  # asynchronous pipeline: whatever the semantics stage last produced

                    if collecting:
                        # .npy for depth (raw float32 meters, no lossy uint16/depth_scale quantization
                        # -- PlannerDataGenerator.load_images prefers .npy over .png when both exist)
                        # and .png for semantics (already an (H,W,3) uint8 RGB array in exactly the
                        # VIPlannerSemMetaHandler color scheme, per camera_semantics_lab.py's own
                        # SEG_CLASS_COLOR table -- no conversion needed). One appended row per sample
                        # in camera_extrinsic.txt, order matching the numeric filename index, exactly
                        # the pypose SE3 tensor layout PlannerDataGenerator.load_odom expects:
                        # tx,ty,tz,qx,qy,qz,qw.
                        np.save(_os.path.join(_depth_dir, f"{_sample_idx}.npy"), depth_np)
                        _PILImage.fromarray(sem).save(_os.path.join(_sem_dir, f"{_sample_idx}.png"))
                        if _save_rgb:
                            try:
                                _rgba = camera.get_rgba()
                                if _rgba is not None and getattr(_rgba, "ndim", 0) == 3:
                                    _PILImage.fromarray(np.asarray(_rgba)[..., :3].astype(np.uint8)).save(
                                        _os.path.join(_rgb_dir, f"{_sample_idx}.png"))
                            except Exception as e:
                                print("[viplanner] WARNING: rgb save failed:", repr(e))
                        with open(_extrinsic_path, "a") as _f:
                            _f.write(
                                f"{cam_world_pos[0]},{cam_world_pos[1]},{cam_world_pos[2]},"
                                f"{cam_quat_xyzw[0]},{cam_quat_xyzw[1]},{cam_quat_xyzw[2]},{cam_quat_xyzw[3]}\n"
                            )
                        if _MULTICAM:
                            _save_multicam_sample(_sample_idx, episode, depth_np, cam_world_pos, cam_quat_xyzw,
                                                  _sem_truth, active_aabbs)
                        for _k, _v in (("episode", episode), ("step", step), ("t", timeline.get_current_time()),
                                       ("dof_pos", dof_pos), ("dof_vel", dof_vel),
                                       ("effort", dof_effort if dof_effort is not None else np.full(12, np.nan)),
                                       ("base_quat_wxyz", base_quat), ("base_pos", base_pos),
                                       ("planted", _leg_odom.planted if _leg_odom is not None else np.zeros(4, bool)),
                                       ("cam_local_pos", CAMERA_LOCAL_POS), ("cam_local_quat_wxyz", CAMERA_LOCAL_QUAT_WXYZ)):
                            _proprio.setdefault(_k, []).append(np.array(_v, dtype=np.float64))
                        if _sample_idx % 25 == 24:
                            np.savez(_proprio_path, **{k: np.stack(v) for k, v in _proprio.items()})
                        _sample_idx += 1

                    if sem_pub is not None and step % RVIZ_PUB_EVERY_N_STEPS == 0:
                        try:
                            # colours after the traversability policy, names from Mask2Former's own output
                            _view = _m2f_ros.get("raw_color") if _USE_M2F else None
                            sem_pub.publish(make_image_msg(annotate_semantic_view(sem, _view), frame_id="go2_camera"))
                        except Exception as e:
                            print("[viplanner] WARNING: semantic image publish failed:", repr(e))

                    _lap("collect+sem_pub")
                    _vip_depth = depth_np
                    # VIPLANNER_POLICY_DEPTH_WALL=1 (POLICY_WALL=1, user request 2026-11-03, a quick check of the
                    # traversability policy until ViPlanner is retrained on flat forbidden ground): in ViPlanner's
                    # input only, each image column with policy-denied pixels gets a camera-facing wall at its
                    # nearest denied depth, from that pixel up to the top of the image (nothing closer is
                    # overwritten), labelled wall. Flat ground merely relabelled as wall barely raised its fear
                    # (0.39); a wall over the denied pixels alone was only as tall as the grass looks from a
                    # grazing angle (~10-20 cm, a kerb it stepped over).
                    _dm = _m2f_ros.get("denied_mask") if _POLICY_DEPTH_WALL and _RATES is None else None
                    if _dm is not None and _dm.shape == depth_np.shape and _dm.any():
                        _dd = np.where(_dm & np.isfinite(depth_np) & (depth_np > 0), depth_np, np.inf)
                        _col_near = _dd.min(axis=0)
                        _row_near = _dd.argmin(axis=0)
                        _rows = np.arange(depth_np.shape[0])[:, None]
                        _wall = (np.isfinite(_col_near)[None, :] & (_rows <= _row_near[None, :])
                                 & ~(np.isfinite(depth_np) & (depth_np > 0) & (depth_np < _col_near[None, :])))
                        _vip_depth = np.where(_wall, _col_near[None, :], depth_np).astype(np.float32)
                        sem = sem.copy()
                        sem[_wall] = (102, 0, 204)  # ViPlanner "wall"
                        if step % 50 < REPLAN_EVERY_N_STEPS:
                            print(f"[viplanner] POLICY_WALL: {100 * _dm.mean():.0f}% denied -> wall over {100 * _wall.mean():.0f}% "
                                  f"of the image (nearest {np.nanmin(np.where(np.isfinite(_col_near), _col_near, np.nan)):.2f} m) at step {step}")
                    elif _POLICY_DEPTH_WALL and _dm is not None and _dm.shape != depth_np.shape and step % 400 == 0:
                        print(f"[viplanner] WARNING: POLICY_WALL mask {_dm.shape} != depth {depth_np.shape}, not applied")
                    _lap("policy_wall")
                    depth_t = torch.from_numpy(_vip_depth).float().unsqueeze(0).unsqueeze(0).to(device)
                    sem_t = torch.from_numpy(sem.copy()).float().permute(2, 0, 1).unsqueeze(0).to(device)
                    cam_pos_t = torch.tensor([_vip_cam_pos if _RATES is None else _lat_depth_pos],
                                             dtype=torch.float, device=device)
                    cam_quat_t = torch.tensor([cam_quat_xyzw if _RATES is None else _lat_depth_quat],
                                              dtype=torch.float, device=device)

                    # General stairs-seeking: whenever the CURRENT waypoint's z differs meaningfully
                    # from the robot's own z, plan toward a stairs footprint instead of straight at
                    # the (possibly far away) real goal -- the network isn't given any explicit "go
                    # find a way up" signal otherwise (steering everywhere else in this file only
                    # ever looks at horizontal px,py). Stays active for the whole climb, not just
                    # the approach (see target_box selection below for why). Applies at every
                    # waypoint transition, not just one specific leg -- naturally resolves to
                    # whichever flight is relevant given the robot's current position, no need to
                    # hardcode which one.
                    # `active_aabbs` (not the raw `aabbs`) so a stairs flight already reclassified
                    # as a wall (see aabbs_stair_a_blocked above) is correctly excluded as a seek
                    # target too -- consistent with "don't go back" once past it.
                    z_gap = abs(goal_np[2] - base_pos[2])
                    # Explicit user request, confirmed via a real run in L_SHAPED_SINGLE_GOAL mode:
                    # this used to check ONLY XY containment, never the robot's own z -- harmless in
                    # the original two-flight scene, whose approach runs entirely through
                    # near_stairs_entrance's fixed-waypoint aim (bypassing target_box selection, and
                    # this check, altogether). Here, with no waypoint funnel at all, EVERY replan runs
                    # through target_box selection, and the spawn point sits right next to Stair B --
                    # while the robot wandered the ground floor near Stair B's own XY footprint (still
                    # at z~0.29, nowhere near actually climbing it), on_stairs read True purely from
                    # XY overlap, routing target_box into the "next step ahead" branch instead of the
                    # correct entrance-seeking one, and it aimed at essentially arbitrary nearby Stair
                    # B steps instead of Stair A's real entrance -- confirmed via added diagnostics
                    # showing planning_goal wandering near Stair B's own footprint instead of Stair
                    # A's fixed (-3.85,-1.50). Added a Z check per footprint (that footprint's own
                    # zmax, i.e. its top tread surface, +/- a margin -- not the fixed
                    # _WALL_Z_MARGIN=0.15 used for wall-proximity matching, since standing height
                    # above a tread varies more against a rising flight's own topmost step) so a
                    # footprint only counts as "the robot is on it" when the robot's height is
                    # actually consistent with standing on that specific tread.
                    on_stairs = any(
                        xmin <= base_pos[0] <= xmax and ymin <= base_pos[1] <= ymax
                        and zmax - 0.1 <= base_pos[2] <= zmax + 0.5
                        for (xmin, xmax, ymin, ymax, zmin, zmax, cid) in nav_aabbs if cid == SEG_ID_STAIRS
                    )
                    # Real run: raw z_gap alone false-triggered stairs-seeking even standing right
                    # on the correct floor/landing -- waypoint markers each carry their own
                    # above-floor offset (e.g. wp2's is +0.6, wp3's is +0.35, a purely cosmetic
                    # placement choice, not a real height difference), so comparing the two z's
                    # directly reads that offset as "still need to climb" long after the robot has
                    # already arrived at the right level. What actually matters is reachability, not
                    # z equality: if the floor/landing the robot is currently standing on already
                    # spans the goal's z (with a generous margin for marker-offset noise), the goal
                    # is reachable by ordinary walking and no stairs are needed, however large the
                    # raw z_gap number looks.
                    _FLOOR_REACH_MARGIN = 0.8  # meters
                    # Explicit user request, confirmed via a real run: this used to check only the
                    # GOAL's z against the floor tag's own z-range, never the robot's OWN z -- fine
                    # as long as a floor's XY footprint never overlaps another floor's at a different
                    # height, which held for the old far-corner spawn but broke as soon as the robot
                    # could start (or wander) directly UNDER the 2F floor: its XY coincides with
                    # Floor_2's tagged footprint there even while standing on the GROUND FLOOR, 1.2m
                    # below, with a solid slab between them -- on_floor_reaching_goal read True purely
                    # from that XY coincidence, so seeking_stairs never engaged and the robot just
                    # wandered under the 2F floor instead of heading for the stairwell. Now also
                    # requires the robot's OWN z to fall within that same floor's z-range -- but with
                    # a MUCH tighter margin than the goal's own (0.8m is exactly what let the bad case
                    # above slip through: 0.29 is still inside Floor_2's zmin=1.05 minus 0.8m). The
                    # robot's own standing height above a surface only ever varies by its own body
                    # clearance (observed ~0.28-0.35m throughout this file's diagnostics), not by the
                    # better part of a meter, so 0.15m below zmin (AABB-padding/minor-sink slack) and
                    # 0.5m above zmax (covers standing height plus the SAME cosmetic per-waypoint
                    # marker-offset slack the goal check exists for) is correctly tight without
                    # reintroducing the false positives the goal check's own generous margin needs.
                    _ROBOT_ON_FLOOR_MARGIN_LO = 0.15
                    _ROBOT_ON_FLOOR_MARGIN_HI = 0.5
                    on_floor_reaching_goal = any(
                        xmin <= base_pos[0] <= xmax and ymin <= base_pos[1] <= ymax
                        and zmin - _FLOOR_REACH_MARGIN <= goal_np[2] <= zmax + _FLOOR_REACH_MARGIN
                        and zmin - _ROBOT_ON_FLOOR_MARGIN_LO <= base_pos[2] <= zmax + _ROBOT_ON_FLOOR_MARGIN_HI
                        for (xmin, xmax, ymin, ymax, zmin, zmax, cid) in nav_aabbs if cid == SEG_ID_FLOOR
                    )
                    seeking_stairs = False
                    planning_goal = goal_np
                    # Which flight (if any) target_box below ends up aimed at, by footprint identity --
                    # populated right after target_box is picked, used by the height-aware "steer
                    # around too-tall stairs" nudge further down so it never treats the CURRENT
                    # target's own flight (further, higher-up steps of the very staircase being
                    # climbed one step at a time) as an obstacle to avoid. See that nudge's own
                    # comment for the real run this was diagnosed from.
                    _target_flight_boxes = set()
                    # Real run: live wall-match diagnostics ruled out the wall-proximity safety
                    # margin entirely (every wall matched near the Stair A entrance was correctly a
                    # guardrail with the override skipped) while the robot still took a huge detour
                    # ("big circle") instead of walking the ~1.5m straight to waypoint 1 (0.2m in
                    # front of the Stair A entrance, z=0.35 -- see open_scene_stairs.py's own
                    # waypoints list). Root cause: that waypoint has almost no height difference from
                    # ground level, so z_gap never exceeds 0.3 and the geometric override below never
                    # engaged for this leg -- control stayed 100% with the network's own raw
                    # trajectory prediction the whole approach, and that raw prediction avoids a
                    # direct line to the entrance on this scene. Extend the SAME trigger to also cover
                    # this case: if the CURRENT waypoint itself sits close to a stairs footprint (not
                    # the robot's own position -- the robot could be far away mid-detour when this
                    # first evaluates), take geometric control immediately rather than waiting for a
                    # height gap that this specific waypoint will never have.
                    # Deliberately NOT gated on `not on_floor_reaching_goal` -- that check exists to
                    # suppress the z_gap trigger's false positives from cosmetic per-waypoint marker
                    # offsets, but waypoint 1 here has no such offset to begin with (it's genuinely at
                    # ground level) and on_floor_reaching_goal is legitimately TRUE for it the whole
                    # approach (robot's on the right floor already). Confirmed via a real run that
                    # keeping that guard here silently left near_stairs_entrance permanently False and
                    # the whole fix inert -- this check's own 1.5m distance-to-a-stairs-footprint test
                    # is already the right filter for whether geometric guidance is warranted, no
                    # second gate needed.
                    # Real run: this ALSO used to gate on `not on_stairs`, and the exact same class
                    # of bug as the on_floor_reaching_goal one above showed up again, just further
                    # along the route -- on the landing (waypoint 2, platform center, only 0.72m from
                    # Stair A's own top step) the robot's XY footprint intermittently overlaps a
                    # stairs-tagged AABB (the top step it just climbed, or Stair B's not-yet-blocked
                    # footprint) even while genuinely standing on the flat landing, flipping
                    # `on_stairs` True for scattered replans and silently disabling this geometric aim
                    # each time -- control fell back to the raw network for those steps, which is what
                    # produced the long stuck-facing-a-wall spell on the landing a real run showed
                    # (confirmed via saved debug semantic frames: wall filling nearly the whole camera
                    # view for 2000+ steps while z stayed flat, i.e. not actually climbing, just
                    # facing a nearby wall on the landing). Like the earlier fix: this check's own
                    # distance-to-a-stairs-footprint test is already the right filter, on_stairs is
                    # irrelevant to it.
                    _ENTRANCE_SEEK_MARGIN = 1.5  # meters
                    near_stairs_entrance = False
                    for (sxmin, sxmax, symin, symax, _szmin, _szmax, scid) in nav_aabbs:
                        if scid != SEG_ID_STAIRS:
                            continue
                        ecx = min(max(goal_np[0], sxmin), sxmax)
                        ecy = min(max(goal_np[1], symin), symax)
                        if math.hypot(goal_np[0] - ecx, goal_np[1] - ecy) < _ENTRANCE_SEEK_MARGIN:
                            near_stairs_entrance = True
                            break
                    # NOTE: this used to gate on `not on_stairs` -- guidance only got the robot
                    # lined up to *enter* the stairs, then handed 100% of control back to the
                    # network's own raw trajectory prediction for the entire climb. Confirmed via a
                    # real run (robot visibly followed the green raw-trajectory line back down mid-
                    # climb) that the raw prediction is NOT reliable once actually on the stairs on
                    # this custom scene -- so now stay geometrically in control for the whole climb,
                    # not just the approach.
                    # Explicit user request, confirmed via a real run: this branch was designed for a
                    # goal that sits right at the entrance with only a small height offset (e.g. the
                    # old waypoint 1, 0.2m in front, z=0.35) -- "close enough in XY, just aim straight
                    # at it" made sense there, back when the robot was still approaching from OUTSIDE
                    # the stairs (not on_stairs). It did NOT account for a goal that's ALSO far away in
                    # Z (e.g. a test goal with the entrance's own X/Y but raised to 2F height): once
                    # actually climbing and z_gap happened to shrink to <=0.3 near the top (the
                    # destination floor's own height being close to, but not yet confirmed reached),
                    # this branch fired anyway and aimed the raw network straight at the goal's literal
                    # X/Y -- which sits BEHIND/BELOW the robot at that point -- pulling it back down off
                    # the top of the flight it had almost finished climbing. Now also requires
                    # `not on_stairs`: once actually on a flight, the z_gap branch below (now gated on
                    # `not on_floor_reaching_goal` instead of a raw z_gap threshold, so it stays active
                    # through this same "z_gap shrank but not confirmed on the destination floor yet"
                    # window) takes over instead, which never aims at the goal's raw X/Y while there's
                    # still real climbing to verify.
                    if near_stairs_entrance and z_gap <= 0.3 and not on_stairs:
                        # Real run: routing this through the same target_box selection as the
                        # z_gap/on_stairs branch below caused a NEW oscillation right at the entrance
                        # -- as the robot's XY footprint straddled the boundary of the first step's
                        # AABB, on_stairs flipped True/False between replans, and each flip switched
                        # target_box between two different selection strategies (next-step-up vs.
                        # nearest-by-current-position), which could each resolve to a different stair
                        # step and yank the aim point around (dist_to_goal oscillating 1.26 <-> 2.3+
                        # for 3000+ steps, never committing). The waypoint itself is already placed
                        # right at the entrance (0.2m in front) -- just aim at it directly instead of
                        # re-deriving a target from the stairs geometry.
                        planning_goal = goal_np
                        seeking_stairs = True
                    elif not on_floor_reaching_goal:
                        # Dropped the old `z_gap > 0.3` requirement here (was the ONLY thing that used
                        # to gate this branch alongside on_floor_reaching_goal) -- confirmed via a real
                        # run that z_gap alone isn't the right signal for "is there still real climbing
                        # to do": on a flight whose own top height happens to land within 0.3m of the
                        # goal's Z (true here -- TOP_Z=1.00 vs goal Z=1.35), z_gap shrinks below that
                        # threshold before the robot has actually reached the destination floor,
                        # letting control fall through to the plain `planning_goal = goal_np` default
                        # below with nothing keeping it climbing. `on_floor_reaching_goal` (XY footprint
                        # AND z both confirmed matching some floor whose own range covers the goal) is
                        # the only reliable "actually done" signal already established elsewhere in
                        # this file -- reusing it here instead.
                        stairs_footprints = [
                            (xmin, xmax, ymin, ymax, zmin, zmax) for (xmin, xmax, ymin, ymax, zmin, zmax, cid)
                            in nav_aabbs if cid == SEG_ID_STAIRS
                        ]
                        if stairs_footprints:
                            def _footprint_dist(box):
                                bxmin, bxmax, bymin, bymax = box[:4]
                                cx = min(max(base_pos[0], bxmin), bxmax)
                                cy = min(max(base_pos[1], bymin), bymax)
                                return math.hypot(base_pos[0] - cx, base_pos[1] - cy)

                            def _same_corridor(a, b, eps=0.02):
                                """True only for footprints sharing most of a full tread-width edge
                                (adjacency, not proximity) -- same test used elsewhere in this file
                                for clustering stairs AABBs into flights."""
                                ax0, ax1, ay0, ay1 = a[0], a[1], a[2], a[3]
                                bx0, bx1, by0, by1 = b[0], b[1], b[2], b[3]
                                ox = min(ax1, bx1) - max(ax0, bx0)
                                oy = min(ay1, by1) - max(ay0, by0)
                                if ox < -eps or oy < -eps:
                                    return False
                                mwx = min(ax1 - ax0, bx1 - bx0)
                                mwy = min(ay1 - ay0, by1 - by0)
                                return ox >= 0.5 * mwx or oy >= 0.5 * mwy

                            def _flood_flight(seed_boxes):
                                """Every footprint reachable from `seed_boxes` by adjacency -- the
                                WHOLE physical flight those seeds belong to, regardless of how far
                                any individual tread is from the robot's current position.
                                Adjacent treads must also be within one riser-ish of each other in
                                height: Stair.usdc's switchback stairwell stacks flights at the same
                                XY (Flight1 under Flight3), which XY adjacency alone merged into one
                                "flight" spanning 1F to 2F->3F."""
                                _flight = set(seed_boxes)
                                _to_visit = list(seed_boxes)
                                while _to_visit:
                                    _cur = _to_visit.pop()
                                    for _b in stairs_footprints:
                                        if (_b not in _flight and _same_corridor(_cur, _b)
                                                and abs(_b[5] - _cur[5]) <= 0.4):
                                            _flight.add(_b)
                                            _to_visit.append(_b)
                                return _flight

                            def _los_blocked(box, min_inside=0.1):
                                """True if the straight XY line from the robot to `box`'s center runs
                                through a wall/railing AABB (at the robot's height) for more than
                                `min_inside` meters. Explicit user request ("它現在卡在二樓要上去三樓的
                                欄杆"): at the top of Flight3 in Stair.usdc the next-flight pick was
                                Flight4's first tread, 0.4m away across the stairwell railing, and the
                                robot kept walking straight into the railing. min_inside tolerates the
                                robot itself standing just inside a padded railing box at a flight's
                                inner edge."""
                                x0, y0 = base_pos[0], base_pos[1]
                                dx = (box[0] + box[1]) / 2.0 - x0
                                dy = (box[2] + box[3]) / 2.0 - y0
                                seg_len = math.hypot(dx, dy)
                                if seg_len < 1e-6:
                                    return False
                                for wxmin, wxmax, wymin, wymax, wzmin, wzmax in wall_boxes_xy:
                                    if base_pos[2] < wzmin - _WALL_Z_MARGIN or base_pos[2] > wzmax + _WALL_Z_MARGIN:
                                        continue
                                    t0, t1 = 0.0, 1.0
                                    for p0, d, lo, hi in ((x0, dx, wxmin, wxmax), (y0, dy, wymin, wymax)):
                                        if abs(d) < 1e-9:
                                            if p0 < lo or p0 > hi:
                                                t0, t1 = 1.0, 0.0
                                                break
                                        else:
                                            ta, tb = sorted(((lo - p0) / d, (hi - p0) / d))
                                            t0, t1 = max(t0, ta), min(t1, tb)
                                    if t1 > t0 and (t1 - t0) * seg_len > min_inside:
                                        return True
                                return False

                            target_box = None
                            _entrance_approach = None
                            if on_stairs:
                                # already climbing: aim at the NEXT step up (smallest zmax that's
                                # still above the robot's current z) within the flight the robot is
                                # actually standing on, not "nearest" -- nearest is ambiguous
                                # (near-zero for every step whose x-range contains the robot) and
                                # can resolve to a step behind the robot, which is what was pulling
                                # it back down. Used to be "every footprint within 1.0m in XY", which
                                # in a switchback stairwell also caught the parallel flight across the
                                # railing (0.4m away) -- kept only as a fallback.
                                _standing_on = [
                                    b for b in stairs_footprints
                                    if b[0] <= base_pos[0] <= b[1] and b[2] <= base_pos[1] <= b[3]
                                    and b[5] - 0.1 <= base_pos[2] <= b[5] + 0.5
                                ]
                                same_flight = (list(_flood_flight(_standing_on)) if _standing_on
                                               else [b for b in stairs_footprints if _footprint_dist(b) < 1.0])
                                ahead = [b for b in same_flight if b[5] > base_pos[2] + 0.05 and not _los_blocked(b)]
                                if ahead:
                                    target_box = min(ahead, key=lambda b: b[5])
                            if target_box is None and not on_stairs:
                                # Explicit user request, extended further after a real run in
                                # L_SHAPED_SINGLE_GOAL mode (no waypoint funnel at all) still failed:
                                # plain "nearest climbable-by-absolute-height footprint" isn't enough
                                # on its own for a SHALLOW flight where every step's absolute top is
                                # within one _CLIMB_RISE_LIMIT of ground level (true here -- Stair A
                                # tops out at 0.60m) -- EVERY step in the flight passes that filter,
                                # so nearest-by-XY can still resolve to a MIDDLE step approached from
                                # the side/an angle other than the flight's own front. Confirmed: this
                                # pulled the robot into the flight's side, where the side-face wall
                                # patch pushed it back and it toppled. Fix: cluster the CURRENTLY
                                # ACTIVE stairs footprints into flights by adjacency (same test as the
                                # virtual edge-safety strips above, recomputed fresh here off
                                # `active_aabbs` rather than reused from setup, so an already-blocked
                                # flight like `aabbs_stair_a_blocked`'s Stair A is automatically
                                # excluded too), then aim at the LOWEST step -- the flight's own
                                # natural entrance -- of whichever flight is nearest. Never a middle
                                # step, regardless of which individual step happens to be closest in
                                # raw XY.
                                # `and not on_stairs` above: gated to ONLY the "not currently on any
                                # flight, need to go find one" case. Confirmed via a real run this
                                # entrance-seeking logic must NOT also run for on_stairs-but-ahead-
                                # empty (e.g. no step within 1.0m still higher than the robot, which
                                # can happen from an odd stance mid-climb) -- when already on a
                                # flight, that flight's own lowest step is very often the geometrically
                                # NEAREST entrance of any cluster, so this pulled the robot back down
                                # to its own entrance repeatedly instead of continuing up (observed as
                                # climbing partway, retreating to the bottom, climbing partway,
                                # retreating -- several full cycles before eventually breaking free).
                                # The on_stairs-but-ahead-empty case now falls through to the same
                                # local nearest-climbable fallback below instead, which stays close to
                                # the flight already committed to rather than jumping to "an entrance."
                                def _footprints_adjacent(a, b, eps=0.02):
                                    ax0, ax1, ay0, ay1 = a[0], a[1], a[2], a[3]
                                    bx0, bx1, by0, by1 = b[0], b[1], b[2], b[3]
                                    ox = min(ax1, bx1) - max(ax0, bx0)
                                    oy = min(ay1, by1) - max(ay0, by0)
                                    if ox < -eps or oy < -eps:
                                        return False
                                    mwx = min(ax1 - ax0, bx1 - bx0)
                                    mwy = min(ay1 - ay0, by1 - by0)
                                    return ox >= 0.5 * mwx or oy >= 0.5 * mwy

                                _nfp = len(stairs_footprints)
                                _fparent = list(range(_nfp))

                                def _ffind(i):
                                    while _fparent[i] != i:
                                        _fparent[i] = _fparent[_fparent[i]]
                                        i = _fparent[i]
                                    return i

                                for _fi in range(_nfp):
                                    for _fj in range(_fi + 1, _nfp):
                                        # height continuity too, same as _flood_flight: flights stacked
                                        # at the same XY (Stair.usdc switchback) are separate flights
                                        if (_footprints_adjacent(stairs_footprints[_fi], stairs_footprints[_fj])
                                                and abs(stairs_footprints[_fi][5] - stairs_footprints[_fj][5]) <= 0.4):
                                            _fri, _frj = _ffind(_fi), _ffind(_fj)
                                            if _fri != _frj:
                                                _fparent[_fri] = _frj

                                _fclusters = {}
                                for _fi, _fb in enumerate(stairs_footprints):
                                    _fclusters.setdefault(_ffind(_fi), []).append(_fb)

                                _entrance_steps = [min(_c, key=lambda b: b[5]) for _c in _fclusters.values()]
                                # Confirmed via a real run: without a climbability filter here, an
                                # UPPER flight's own entrance (e.g. Stair B's first step, top=0.70m --
                                # itself only reachable after climbing Stair A and crossing the
                                # landing) can be the geometrically NEAREST entrance-of-a-cluster from
                                # certain ground-level positions, even though it floats unreachably
                                # above the robot's actual current z -- the robot got pulled back and
                                # forth between Stair A's real (climbable) entrance and Stair B's
                                # inaccessible one, never committing to either, stuck the entire
                                # 13000-step budget. Same _CLIMB_RISE_LIMIT idea as the final fallback
                                # below, applied here first.
                                _ENTRANCE_CLIMB_RISE_LIMIT = 0.25  # meters, explicit user request (was 0.35)
                                # lower bound: an entrance a whole floor below (same XY, stacked flight)
                                # isn't reachable from here either
                                _climbable_entrances = [b for b in _entrance_steps
                                                        if base_pos[2] - 1.0 <= b[5] <= base_pos[2] + _ENTRANCE_CLIMB_RISE_LIMIT]
                                target_box = min(_climbable_entrances, key=_footprint_dist) if _climbable_entrances else None
                                # Explicit user request ("它現在掉下去了"): from Stair.usdc's landing, the
                                # direct line to Flight2's entrance cuts across the end of the stairwell
                                # railing; the robot wedged on it and eventually slipped through the
                                # 0.4m stairwell gap to 1F. If that direct line touches any wall/railing
                                # box, first walk to a point 0.8m out in front of the entrance (opposite
                                # the flight's ascent direction) and only then head in straight.
                                if target_box is not None and _los_blocked(target_box, min_inside=0.0):
                                    _ent_flight = sorted(_flood_flight({target_box}), key=lambda b: b[5])
                                    if len(_ent_flight) >= 2:
                                        _ecx = (target_box[0] + target_box[1]) / 2.0
                                        _ecy = (target_box[2] + target_box[3]) / 2.0
                                        _ux = (_ent_flight[1][0] + _ent_flight[1][1]) / 2.0 - _ecx
                                        _uy = (_ent_flight[1][2] + _ent_flight[1][3]) / 2.0 - _ecy
                                        _un = math.hypot(_ux, _uy)
                                        if _un > 1e-6:
                                            _ux, _uy = _ux / _un, _uy / _un
                                            # already out in front of the entrance -> go straight in
                                            _out = -((base_pos[0] - _ecx) * _ux + (base_pos[1] - _ecy) * _uy)
                                            if _out < 0.5:
                                                _entrance_approach = (_ecx - 0.8 * _ux, _ecy - 0.8 * _uy)

                            # Explicit user request: this whole block only ever runs when
                            # `not on_floor_reaching_goal` (the outer `elif` above requires it), so a
                            # nested `on_floor_reaching_goal` check here can never be true -- dead code
                            # that used to sit here (aiming at the raw goal_np once "done") never
                            # actually ran. Replaced with the intended simpler rule instead: while
                            # there's still a real height gap to close, XY doesn't matter at all yet --
                            # only ever aim at another climbable stairs footprint, never at the goal's
                            # raw XY. Once genuinely on the destination floor, `on_floor_reaching_goal`
                            # flips True, the outer `elif` stops matching, and control falls through to
                            # this function's own default (`planning_goal = goal_np`, set well above)
                            # automatically -- no special case needed here for that.
                            if target_box is None:
                                # Reached when either not on_stairs and the entrance-seeking block
                                # above found no cluster (defensive), or on_stairs with no "ahead" step
                                # within 1.0m (at/near the top of the CURRENT flight, still not on the
                                # destination floor -- e.g. just reaching the landing after Stair A).
                                # Confirmed via a real run: without excluding the flight just finished,
                                # the plain "nearest climbable-by-height" fallback kept re-selecting
                                # that SAME flight's own nearby steps (everything within reach becomes
                                # "climbable" at this height) instead of committing to the NEXT flight,
                                # so the robot climbed partway, drifted back to Stair A's own top,
                                # never reaching Stair B -- repeatedly, for the whole 13000-step budget.
                                _CLIMB_RISE_LIMIT = 0.25  # meters, explicit user request (was 0.35)
                                # Explicit user request ("它還是為了避開所以從二樓跌落"): confirmed via a real
                                # run that `same_flight`'s 1.0m proximity radius (fine for the LOCAL
                                # "ahead" step lookup above) is too short to cover a whole long flight
                                # once the robot is near one end of it -- treads more than 1m away
                                # along the SAME physical flight fell into `_other_footprints` and got
                                # picked as "climbable" (they're all far below current z once topped
                                # out), pulling the robot backward down its own flight (planning_goal
                                # landed on a middle Stair B tread while standing at the very top,
                                # z~3.1) and off the side once it walked through the virtual edge strip
                                # without stopping. Use the full adjacency-flood-filled flight instead
                                # of the proximity-only list, so every tread of the SAME physical
                                # flight is excluded regardless of distance from the robot right now.
                                _current_flight = _flood_flight(same_flight) if on_stairs else set()
                                _other_footprints = [b for b in stairs_footprints if b not in _current_flight]
                                _climbable_other = [b for b in _other_footprints
                                                    if base_pos[2] - 1.0 <= b[5] <= base_pos[2] + _CLIMB_RISE_LIMIT
                                                    and not _los_blocked(b)]
                                # Explicit user request ("它沒辦法走上濃煙的二樓該如何解"): confirmed via a
                                # real run this used to fall through to "nearest climbable footprint
                                # including the current flight" even when the robot had already
                                # genuinely topped out that flight (base z at/above its own highest
                                # tread, on_floor_reaching_goal not yet True only because the XY
                                # crossing onto the destination floor's own footprint hadn't happened
                                # yet -- the last ~0.1-0.3m). "Nearest by raw XY" then resolved to a
                                # MIDDLE tread of the SAME flight already climbed and passed, since the
                                # robot's XY sits almost on top of every tread's XY range near the very
                                # top -- pulling it backward down the flight it just finished, spinning
                                # in place at the top for the whole step budget (confirmed: heading_err
                                # ~170 degrees, wz oscillating +/-0.9, base z stuck at ~3.1-3.3 for
                                # 2000+ steps). Detected separately (topped out = no ahead step AND no
                                # other climbable flight AND z already >= this flight's own max height)
                                # so it's never confused with genuinely being mid-climb -- in that case
                                # there's nothing left to climb at all, so just walk toward the real
                                # goal's XY directly instead of hunting for another stair box.
                                _topped_out = (
                                    on_stairs and not _climbable_other and _current_flight
                                    and base_pos[2] >= max(b[5] for b in _current_flight) - 0.05
                                )
                                if _climbable_other:
                                    target_box = min(_climbable_other, key=_footprint_dist)
                                elif _topped_out:
                                    target_box = None
                                else:
                                    # Nothing else nearby and climbable (e.g. genuinely nowhere left to
                                    # go but back the way this flight came) -- fall back to whatever's
                                    # climbable including the current flight, same as before.
                                    _climbable = [b for b in stairs_footprints if b[5] <= base_pos[2] + _CLIMB_RISE_LIMIT]
                                    target_box = min(_climbable, key=_footprint_dist) if _climbable else min(
                                        stairs_footprints, key=_footprint_dist
                                    )
                            else:
                                _topped_out = False
                            if target_box is not None:
                                # target_box's own flight (see _flood_flight's own docstring) so the
                                # nudge below can exclude it -- every step further up THIS flight is,
                                # by definition, "too tall to climb directly from here," but that's
                                # not an obstacle to steer around, it's just the rest of the
                                # staircase target_box's own first step already commits to climbing
                                # one step at a time.
                                _target_flight_boxes = _flood_flight({target_box})
                            if _entrance_approach is not None:
                                planning_goal = np.array(
                                    [_entrance_approach[0], _entrance_approach[1], base_pos[2]], dtype=np.float32
                                )
                            elif target_box is not None:
                                nxmin, nxmax, nymin, nymax = target_box[:4]
                                planning_goal = np.array(
                                    [(nxmin + nxmax) / 2.0, (nymin + nymax) / 2.0, base_pos[2]], dtype=np.float32
                                )
                            elif _topped_out:
                                # Genuinely done climbing (see _topped_out's own comment above) --
                                # walk straight at the real goal's XY, keeping the robot's current z
                                # rather than the goal's (goal_np's z is the far final target; the
                                # actual remaining gap here is a small XY crossing, not more height).
                                planning_goal = np.array(
                                    [goal_np[0], goal_np[1], base_pos[2]], dtype=np.float32
                                )
                                # Explicit user request (2026-10-13, single 3F goal): "walk at the
                                # goal's XY" only works when the goal is the landing right ahead. With
                                # one far goal (3F, whose XY lies BEHIND a robot topping Flight1) it
                                # turned the robot around on the last treads, down two steps, up
                                # again, in circles. Step off the top of the flight instead: a point
                                # 0.8m past the top tread along the flight's own ascent direction;
                                # once on the landing (not on_stairs) the entrance logic takes over.
                                _fl = sorted(_current_flight, key=lambda b: b[5])
                                if len(_fl) >= 2:
                                    _tx, _ty = (_fl[-1][0] + _fl[-1][1]) / 2.0, (_fl[-1][2] + _fl[-1][3]) / 2.0
                                    _ax = _tx - (_fl[-2][0] + _fl[-2][1]) / 2.0
                                    _ay = _ty - (_fl[-2][2] + _fl[-2][3]) / 2.0
                                    _an = math.hypot(_ax, _ay)
                                    if _an > 1e-6:
                                        planning_goal = np.array(
                                            [_tx + 0.8 * _ax / _an, _ty + 0.8 * _ay / _an, base_pos[2]],
                                            dtype=np.float32)
                            seeking_stairs = True

                    # Explicit user request ("如果它前方標記是樓梯，但是高度很高他要繞過它"):
                    # whichever branch above picked planning_goal, if the CLOSEST stairs footprint to
                    # the robot's CURRENT position is too tall to climb from here (same idea as
                    # target_box's own _CLIMB_RISE_LIMIT filter above, just applied unconditionally
                    # instead of only inside the z_gap branch -- near_stairs_entrance's branch above
                    # deliberately skips that filter entirely, see its own comment on why merging the
                    # two selection strategies previously caused an oscillation regression), nudge
                    # planning_goal sideways, away from that footprint, instead of leaving the network
                    # to walk straight at/through it. Only ever ADDS a lateral offset on top of the
                    # existing aim point -- never replaces the aim-selection strategy itself, so this
                    # can't reproduce that same regression.
                    # Explicit user request, after a real run in L_SHAPED_SINGLE_GOAL mode got stuck
                    # for the ENTIRE 13000-step budget wandering near ground level, never once
                    # approaching Stair A's own (far away, correctly-selected) entrance: this nudge
                    # originally fired for ANY too-tall footprint near the robot's current position,
                    # with no check on whether it's actually in the way of planning_goal. The spawn
                    # point sits right next to Stair B, whose upper treads are always "too tall" from
                    # ground level -- so the nudge fired almost every replan, continuously shoving
                    # planning_goal away from Stair B even while the robot was correctly trying to
                    # head toward Stair A's entrance in an unrelated direction, fighting that pull
                    # the entire episode. Now also requires the footprint to be roughly ALONG the
                    # path to planning_goal (cosine of the angle between robot->footprint and
                    # robot->planning_goal above _NUDGE_ALIGN_MIN), not just nearby in any direction.
                    _NUDGE_CLIMB_RISE_LIMIT = 0.25  # meters, matches target_box's own threshold (explicit user request, was 0.35)
                    _NUDGE_SEEK_RADIUS = 1.2  # meters -- only a footprint actually in the way counts
                    _NUDGE_ALIGN_MIN = 0.5  # cos(60deg) -- footprint must be within ~60 degrees of
                    # the direction the robot is already trying to go
                    _gdx, _gdy = planning_goal[0] - base_pos[0], planning_goal[1] - base_pos[1]
                    _gd_norm = math.hypot(_gdx, _gdy)
                    _nearest_toofall, _nearest_toofall_d = None, 1e9
                    for (txmin, txmax, tymin, tymax, tzmin, tzmax, tcid) in nav_aabbs:
                        if tcid != SEG_ID_STAIRS or tzmax <= base_pos[2] + _NUDGE_CLIMB_RISE_LIMIT:
                            continue
                        # a flight stacked overhead (Stair.usdc: Flight3 directly above Flight1)
                        # can't be in the way -- only footprints starting at/below the robot count
                        if tzmin > base_pos[2] + 0.5:
                            continue
                        if (txmin, txmax, tymin, tymax, tzmin, tzmax) in _target_flight_boxes:
                            # the current target's own flight -- climbing it one step at a time is
                            # the whole point, not an obstacle to nudge away from (see this block's
                            # setup comment above where _target_flight_boxes is populated)
                            continue
                        tcx = min(max(base_pos[0], txmin), txmax)
                        tcy = min(max(base_pos[1], tymin), tymax)
                        tdx, tdy = tcx - base_pos[0], tcy - base_pos[1]
                        td = math.hypot(tdx, tdy)
                        if td < 1e-3 or _gd_norm < 1e-3:
                            aligned = True  # standing on it, or no real target direction yet -- don't
                            # let the alignment check suppress a genuinely urgent case
                        else:
                            aligned = (tdx * _gdx + tdy * _gdy) / (td * _gd_norm) >= _NUDGE_ALIGN_MIN
                        if aligned and td < _nearest_toofall_d:
                            _nearest_toofall_d, _nearest_toofall = td, (tcx, tcy)
                    # not when walking to a waypoint on this floor right in front of a stair (user 2026-12-09, T3 fire
                    # building, waypoint 1 in the U stair's opening): the flight's upper treads were "in the way"
                    # within 1.2 m, the aim got pushed 1 m back, out of range it came back -- the dog circled there
                    _wp_on_floor = (abs(float(planning_goal[0]) - float(goal_np[0])) < 1e-3
                                    and abs(float(planning_goal[1]) - float(goal_np[1])) < 1e-3
                                    and abs(float(goal_np[2]) - (base_pos[2] - ROBOT_STAND_HEIGHT)) < 0.6)
                    if _nearest_toofall is not None and _nearest_toofall_d < _NUDGE_SEEK_RADIUS and not _wp_on_floor:
                        _tcx, _tcy = _nearest_toofall
                        _away_x, _away_y = base_pos[0] - _tcx, base_pos[1] - _tcy
                        _away_norm = math.hypot(_away_x, _away_y)
                        if _away_norm < 1e-3:
                            # standing right on top of the footprint's XY projection -- push
                            # perpendicular to the current aim direction instead (arbitrary but
                            # consistent choice of side, +90 degrees)
                            _gdx, _gdy = planning_goal[0] - base_pos[0], planning_goal[1] - base_pos[1]
                            _away_x, _away_y = -_gdy, _gdx
                            _away_norm = math.hypot(_away_x, _away_y) or 1.0
                        _NUDGE_MAGNITUDE = 1.0  # meters
                        planning_goal = np.array([
                            planning_goal[0] + _NUDGE_MAGNITUDE * _away_x / _away_norm,
                            planning_goal[1] + _NUDGE_MAGNITUDE * _away_y / _away_norm,
                            planning_goal[2],
                        ], dtype=np.float32)
                        seeking_stairs = True

                    if GUIDANCE == "off":
                        planning_goal, seeking_stairs = goal_np, False
                    if GUIDANCE == "perception":
                        # "is the goal on another level?" -- goal height vs. the robot's own (sim truth for
                        # now; leg odometry on the real robot). base_pos rides 0.30 m above the feet here.
                        # VIPLANNER_HEIGHT=odom: leg odometry's base height instead (same 0.30 m convention:
                        # it starts from base_pos[2] and only integrates changes)
                        _feet_z = (_leg_odom.base_z if _HEIGHT_FROM_ODOM else float(base_pos[2])) - 0.30
                        planning_goal, seeking_stairs = goal_np, False
                        _fwd = quat_rotate_wxyz(base_quat, np.array([1.0, 0.0, 0.0], dtype=np.float32))
                        _pitch_up = math.asin(max(-1.0, min(1.0, float(_fwd[2]))))
                        _level_ticks = _stair_seeker.track_level(_pitch_up, base_pos[:2])
                        # Leave climbing only once the height matches AND the body has been level for a
                        # while. Height alone switched 3 steps below the top (the goal marker floats above
                        # its floor), and the straight line to the goal from there cut the corner into the
                        # stairwell's centre wall -- a foot jammed there (user: "他的腳卡住", 2026-10-14).
                        # up or down is decided while the height gap is clear and then kept until the climb
                        # ends: the goal marker floats 0.35 m above its floor, so on the last steps down
                        # the feet dropped below it, "down" flipped to "up" and it turned back up the
                        # flight it was finishing (2026-10-14)
                        # With leg odometry the tolerance grows with the height travelled: it under-reads a
                        # climb by ~6% (foot balls rolling round the step edges), and at the 3F top after
                        # 9 m it still read the goal 0.88 m up, searched 3F for stairs and walked off the
                        # scene edge (2026-10-15). +10% of the travel stays well under one flight (2.3 m).
                        if _HEIGHT_FROM_ODOM:
                            _percep_travel = max(_percep_travel, abs(_feet_z - _percep_start_z)) if _percep_start_z is not None else 0.0
                            if _percep_start_z is None:
                                _percep_start_z = _feet_z
                        _gap_tol = _PERCEP_CLIMB_GAP + (_PERCEP_ODOM_REL_ERR * _percep_travel if _HEIGHT_FROM_ODOM else 0.0)
                        if abs(goal_np[2] - _feet_z) > _gap_tol:
                            _percep_descend = goal_np[2] - _feet_z < 0.0
                        _percep_climbing = (abs(goal_np[2] - _feet_z) > _gap_tol
                                            or (_percep_climbing and _level_ticks < _PERCEP_LEVEL_TICKS))
                        _dh, _dw = depth_np.shape
                        _patch = depth_np[_dh // 3: 2 * _dh // 3, 2 * _dw // 5: 3 * _dw // 5]
                        _patch = _patch[np.isfinite(_patch)]
                        _front_clear = float(np.percentile(_patch, 20)) if _patch.size else float("inf")
                        # extra cameras: every 2nd replan tick, each through Mask2Former, points kept at
                        # half resolution -- they only add stair points, ViPlanner never sees them
                        if _extra_cams and _percep_climbing and (step // REPLAN_EVERY_N_STEPS) % 2 == 0:
                            _extra_obs = []
                            for _ec in _extra_cams:
                                try:
                                    _ed = _ec["cam"].get_depth()
                                    if _ed is None or getattr(_ed, "ndim", 0) != 2:
                                        continue
                                    _ed = np.asarray(_ed, dtype=np.float32)
                                    if _USE_M2F:
                                        _es = _m2f_segment(None, _ec["cam"])
                                        if _es is None:
                                            continue
                                        _exyz = reproject_depth_to_world(_ed, _ec["world_pos"], wxyz_to_xyzw(_ec["world_quat"]),
                                                                         _ec["hfov"])
                                    else:
                                        # M2F=0: the same perfect (scene-box) semantics as the main camera
                                        # (user request 2026-10-15)
                                        _es, _exyz = semantic_color_image_with_points(
                                            _ed, _ec["world_pos"], wxyz_to_xyzw(_ec["world_quat"]), active_aabbs, _ec["hfov"])
                                    _extra_obs.append((_ec["name"], _es[::2, ::2], _exyz[::2, ::2]))
                                except Exception as e:
                                    print(f"[viplanner] WARNING: extra camera {_ec['name']} failed:", repr(e))
                            if sem_extra_pub is not None and _extra_obs:
                                try:
                                    _tiles = {n: t for n, t, _ in _extra_obs}
                                    _blank = np.zeros((180, 320, 3), dtype=np.uint8)
                                    _mos = np.concatenate([
                                        np.concatenate([_tiles.get("left_bottom", _blank), _tiles.get("front_bottom", _blank)], 1),
                                        np.concatenate([_tiles.get("right_bottom", _blank), _tiles.get("rear", _blank)], 1)], 0)
                                    sem_extra_pub.publish(make_image_msg(_mos, frame_id="go2_camera"))
                                except Exception as e:
                                    print("[viplanner] WARNING: extra semantic publish failed:", repr(e))
                        _sem_all, _xyz_all = sem, world_xyz
                        if _extra_obs:
                            _sem_all = np.concatenate([sem.reshape(-1, 3)] + [t.reshape(-1, 3) for _, t, _ in _extra_obs])
                            _xyz_all = np.concatenate([world_xyz.reshape(-1, 3)] + [x.reshape(-1, 3) for _, _, x in _extra_obs])
                        if _HEIGHT_FROM_ODOM:
                            # the points come from the TRUE camera pose; on the real robot they hang off the
                            # odometry pose, like the feet height. Mixing the two made a 1 m odometry error
                            # look like the next flight was out of reach (2026-10-15): shift them by the
                            # odometry's height error so both share one frame, as on the robot
                            _xyz_all = _xyz_all.copy()
                            _xyz_all[..., 2] += _leg_odom.base_z - float(base_pos[2])
                        if _SCENE_PERCEP:
                            # scene_perception_node.py: this frame's robot state out (same stamp as its
                            # /camera/rgb), its stair walk back -- waited for up to 0.3 s (the sim stands still
                            # meanwhile), else the latest one
                            from std_msgs.msg import String as _StringMsg
                            _ls = _m2f_ros.get("last_stamp")
                            if _ls is not None:
                                _rs = _StringMsg()
                                _rs.data = json.dumps({
                                    "stamp": [_ls.sec, _ls.nanosec], "episode": int(episode),
                                    "t": float(timeline.get_current_time()), "xy": [float(base_pos[0]), float(base_pos[1])],
                                    "yaw": math.atan2(float(_fwd[1]), float(_fwd[0])), "pitch": float(_pitch_up),
                                    "feet_z": float(_feet_z), "climbing": bool(_percep_climbing),
                                    "descend": bool(_percep_descend), "hfov": float(CAMERA_HFOV_DEG)})
                                _m2f_ros["robot_state_pub"].publish(_rs)
                                _t_rs = time.time()
                                if _M2F_ASYNC:
                                    # M2F_ASYNC (2026-12-08, T3 "更快"): no wait here either -- the node can only
                                    # answer once this frame's segmentation is back; take the newest answer
                                    for _ in range(50):
                                        if not rclpy.spin_once(pc_node, timeout_sec=0.0):
                                            break
                                while not _M2F_ASYNC and time.time() - _t_rs < 0.3:
                                    rclpy.spin_once(pc_node, timeout_sec=0.01)
                                    _rp = _percep_io["stairs"]
                                    if _rp is not None and tuple(_rp["stamp"]) == (_ls.sec, _ls.nanosec):
                                        break
                            _rp = _percep_io["stairs"]
                            if _rp is not None and _rp["episode"] != episode:
                                _rp = None
                            _percep_state = _rp["state"] if _rp is not None else "no_node"
                            _stair_seeker.target = _rp["target"] if _rp is not None else None
                            on_stairs = _percep_state == "walk"
                            if _percep_climbing and _rp is not None and _rp["sub_goal"] is not None:
                                planning_goal = np.array([_rp["sub_goal"][0], _rp["sub_goal"][1], base_pos[2]], dtype=np.float32)
                                seeking_stairs = True
                        elif _percep_climbing:
                            _sub, _percep_state = _stair_seeker.update(
                                _sem_all, _xyz_all, base_pos[:2], math.atan2(_fwd[1], _fwd[0]), _feet_z,
                                pitch_up=_pitch_up, front_clear=_front_clear,
                                descend=_percep_descend)
                            planning_goal = np.array([_sub[0], _sub[1], base_pos[2]], dtype=np.float32)
                            # every 10th replan tick: dump the frame for offline debugging of the detector
                            if _percep_dump_dir and (step // REPLAN_EVERY_N_STEPS) % 10 == 0:
                                np.savez_compressed(
                                    _os_check.path.join(_percep_dump_dir, f"ep{episode:02d}_step{step:05d}_{_percep_state}.npz"),
                                    sem=sem, depth=depth_np, world_xyz=world_xyz.astype(np.float32),
                                    base_pos=base_pos, base_quat=base_quat, feet_z=_feet_z, goal=goal_np)
                            seeking_stairs = True
                        else:
                            _percep_state = "same_level"
                        if step % 200 < REPLAN_EVERY_N_STEPS:
                            print(f"[viplanner] perception step {step}: {_percep_state} target={_stair_seeker.target} "
                                  f"goal_above_feet={goal_np[2] - _feet_z:.2f} sub_goal=({planning_goal[0]:.2f},{planning_goal[1]:.2f}) "
                                  f"level_ticks={_level_ticks} front_clear={_front_clear:.2f} pitch={math.degrees(_pitch_up):+.0f} "
                                  f"seen_now={(_percep_io['stairs'] or {}).get('last_obs') if _SCENE_PERCEP else _stair_seeker.last_obs} | "
                                  f"map: {(_percep_io['stairs'] or {}).get('summary') if _SCENE_PERCEP else _stair_seeker.summary()}")
                    goal_t = torch.tensor([planning_goal], dtype=torch.float, device=device)

                    goal_robot_frame = vip.goal_transformer(goal_t, cam_pos_t, cam_quat_t)
                    _lap("guidance")
                    _, traj_cam, fear = vip.plan_dual(depth_t, sem_t, goal_robot_frame)
                    _lap("viplanner")
                    fear_val = fear.item()
                    if _diag_fear_prev is not None:
                        _diag_fear_deltas.append(abs(fear_val - _diag_fear_prev))
                    _diag_fear_prev = fear_val
                    # hybrid off the stairs: a point further along ViPlanner's path (~2 m; 2.5 m cut the corners onto the grass) -- the near end
                    # wobbled ~0..100 deg replan to replan and swung the head; heavier smoothing instead lagged
                    # into an S-shaped walk (2026-11-03)
                    # scene from perception (2026-12-08): off the flights it follows ViPlanner's path like hybrid -- heading straight
                    # at the next flight's approach point cut across the landing into the rail's end (ep16 pinned 900 frames)
                    _path_guided = GUIDANCE == "hybrid" or _SCENE_PERCEP
                    idx = min(20 if _path_guided and not on_stairs else LOOKAHEAD_IDX, traj_cam.shape[1] - 1)
                    px, py = traj_cam[0, idx, 0].item(), traj_cam[0, idx, 1].item()
                    new_heading_error = math.atan2(py, px)

                    # while seeking stairs, don't trust the network's own trajectory prediction for
                    # heading -- confirmed via a real run that changing ViPlanner's *goal input* to
                    # the nearest stairs footprint wasn't enough on its own; it still relies on the
                    # network's own (often noisy) path output to actually get there. Compute the
                    # heading directly from geometry instead (same atan2-of-body-frame-direction
                    # approach as the wall-repulsion escape), bypassing the network's prediction
                    # entirely for this one signal -- fear_val above still comes from the network,
                    # so obstacle-based slowdown still applies while seeking.
                    _hybrid_full = _path_guided and (on_stairs or math.hypot(
                        planning_goal[0] - base_pos[0], planning_goal[1] - base_pos[1]) < 1.5)
                    if seeking_stairs and ((GUIDANCE in ("full", "perception") and not _SCENE_PERCEP) or _hybrid_full):
                        to_stairs = np.array(
                            [planning_goal[0] - base_pos[0], planning_goal[1] - base_pos[1], 0.0], dtype=np.float32
                        )
                        to_stairs_body = quat_rotate_inverse_wxyz(base_quat, to_stairs)
                        new_heading_error = math.atan2(to_stairs_body[1], to_stairs_body[0])

                    if wp_idx == 1 and step % 200 == 1:
                        gr = goal_robot_frame[0].tolist() if hasattr(goal_robot_frame, "shape") else goal_robot_frame
                        print(f"[viplanner] DIAG wp2 step {step}: base=({base_pos[0]:.2f},{base_pos[1]:.2f},{base_pos[2]:.2f}) "
                              f"goal_robot_frame={gr} lookahead(px,py)=({px:.2f},{py:.2f}) "
                              f"heading_err_deg_raw={math.degrees(new_heading_error):.1f} fear={fear_val:.2f}")

                    # defensive: a NaN/inf anywhere in this chain (goal transform, network output,
                    # atan2 on degenerate px/py) would otherwise silently propagate into wz/vx
                    # every COMMAND_HOLD_STEPS tick forever -- the robot then just stands frozen
                    # (PD controller holding current position as an effectively-NaN target) while
                    # this replan block keeps re-running every REPLAN_EVERY_N_STEPS at full CPU
                    # cost, which is exactly the "frozen position + climbing CPU" failure mode this
                    # is guarding against.
                    if math.isfinite(new_heading_error) and math.isfinite(fear_val):
                        _heading_cos += (math.cos(new_heading_error) - _heading_cos) * HEADING_SMOOTH_RATE
                        _heading_sin += (math.sin(new_heading_error) - _heading_sin) * HEADING_SMOOTH_RATE
                        heading_error = math.atan2(_heading_sin, _heading_cos)
                    else:
                        print(f"[viplanner] WARNING: non-finite planner output at step {step} "
                              f"(heading={new_heading_error}, fear={fear_val}, px={px}, py={py}, "
                              f"goal_robot_frame={goal_robot_frame.tolist()}) -- holding last heading_error")

                    _lap("post_plan")
                    if pc_pub is not None and step % RVIZ_PUB_EVERY_N_STEPS == 0:
                        try:
                            # reuse the world_xyz already computed by semantic_color_image_with_points
                            # above instead of calling Isaac Sim's camera.get_pointcloud() a second
                            # time -- that call's 'annotator not available' fallback path is a slow
                            # per-pixel depth recompute, and was firing once per replan tick.
                            cloud_pts = world_xyz.reshape(-1, 3)
                            stride = max(1, cloud_pts.shape[0] // 5000)  # ~5000 pts stays under the 65500B MaxMessageSize limit (12B/point)
                            cloud_pts = cloud_pts[::stride]
                            pc_pub.publish(make_pointcloud2(cloud_pts, frame_id="world"))
                        except Exception as e:
                            print("[viplanner] WARNING: point cloud publish failed:", repr(e))

                    # draw the planned trajectory live in the viewport
                    _lap("pointcloud")
                    traj_world = vip.path_transformer(traj_cam, cam_pos_t, cam_quat_t)
                    pts = traj_world[0].detach().cpu().numpy()

                    if "path_pub" in _m2f_ros:
                        try:
                            import array as _array
                            from geometry_msgs.msg import PoseStamped as _PoseStamped
                            from sensor_msgs.msg import Image as _Image
                            _stamp = pc_node.get_clock().now().to_msg()
                            # every other replan, 2x2-subsampled (1/8 of the bytes): the full-size float image
                            # every replan went through rclpy's Python copy on the control thread (lag, 2026-11-03)
                            _m2f_ros["depth_n"] = _m2f_ros.get("depth_n", 0) + 1
                            if _m2f_ros["depth_n"] % 2 == 1:
                                _dsub = np.ascontiguousarray(depth_np[::2, ::2], dtype=np.float32)
                                _dm = _Image()
                                _dm.header.stamp, _dm.header.frame_id = _stamp, "go2_camera"
                                _dm.height, _dm.width = _dsub.shape
                                _dm.encoding, _dm.is_bigendian, _dm.step = "32FC1", 0, _dsub.shape[1] * 4
                                _dm.data = _array.array("B", _dsub.tobytes())
                                _m2f_ros["depth_pub"].publish(_dm)
                            _pm = _PathMsg()
                            _pm.header.stamp, _pm.header.frame_id = _stamp, "world"
                            for _p in pts:
                                _ps = _PoseStamped()
                                _ps.header = _pm.header
                                _ps.pose.position.x, _ps.pose.position.y, _ps.pose.position.z = map(float, _p[:3])
                                _ps.pose.orientation.w = 1.0
                                _pm.poses.append(_ps)
                            _m2f_ros["path_pub"].publish(_pm)
                        except Exception as e:
                            print("[viplanner] WARNING: /camera/depth or /viplanner/waypoints publish failed:", repr(e))

                    if depth_pub is not None and step % RVIZ_PUB_EVERY_N_STEPS == 0:
                        try:
                            depth_pub.publish(make_depth_image_msg(
                                depth_np, CAMERA_NEAR_CLIP, CAMERA_FAR_CLIP or 20.0, frame_id="go2_camera",
                                stride=max(1, int(round(max(depth_np.shape) / 480.0)))))
                        except Exception as e:
                            print("[viplanner] WARNING: depth image publish failed:", repr(e))
                    if route_pub is not None and step % RVIZ_PUB_EVERY_N_STEPS == 0:
                        try:
                            _route_pts.append((float(base_pos[0]), float(base_pos[1]), float(base_pos[2])))
                            if len(_route_pts) > 1200:  # keep the message small: thin out the older half
                                _route_pts = _route_pts[:600:2] + _route_pts[600:]
                            _rz_lo, _rz_hi = float(start_pos[0][2]), float(waypoints[-1][2])
                            _rp = np.asarray(_route_pts)
                            route_pub.publish(_route_marker(
                                "walked_path", 0, 4, 0.06, points=_rp, colors=_route_height_colors(_rp[:, 2], _rz_lo, _rz_hi)))
                            if odom_cmp_pub is not None:
                                # cyan = sim truth, magenta = estimate (leg odometry with POSE=legodom), red = current error
                                _cmp_true.append(tuple(float(v) for v in _true_base_pos))
                                _cmp_est.append(tuple(float(v) for v in base_pos))
                                if len(_cmp_true) > 1200:
                                    _cmp_true, _cmp_est = _cmp_true[:600:2] + _cmp_true[600:], _cmp_est[:600:2] + _cmp_est[600:]
                                odom_cmp_pub.publish(_route_marker("truth", 0, 4, 0.05, rgba=(0.0, 1.0, 1.0, 1.0), points=np.asarray(_cmp_true)))
                                odom_cmp_pub.publish(_route_marker("legodom", 0, 4, 0.05, rgba=(1.0, 0.2, 1.0, 1.0), points=np.asarray(_cmp_est)))
                                odom_cmp_pub.publish(_route_marker("error", 0, 5, 0.03, rgba=(1.0, 0.1, 0.1, 1.0),
                                                                   points=[_cmp_true[-1], _cmp_est[-1]]))
                            # ViPlanner's own plan: yellow = low fear ... red = high fear. "plan_now" is the
                            # current one (thick); every 5th is also kept as a thin line (last 40), as in the png.
                            _fc = (1.0, max(0.0, 1.0 - float(fear_val)), 0.1, 1.0)
                            route_pub.publish(_route_marker("plan_now", 0, 4, 0.05, rgba=_fc, points=pts))
                            if _route_tick % 5 == 0:
                                route_pub.publish(_route_marker(
                                    "plan_history", (_route_tick // 5) % 40, 4, 0.015, rgba=_fc[:3] + (0.7,), points=pts))
                            route_pub.publish(_route_marker(
                                "planning_goal", 0, 2, 0.18, rgba=(0.3, 0.5, 1.0, 1.0), pos=planning_goal))
                            # stairs / walls top-view outline, start, goal (user 2026-11-04: back after the 11-03 trim
                            # dropped it); static, re-sent now and then for a late-started rviz
                            if _route_tick % 10 == 0:
                                route_pub.publish(_route_marker("start", 0, 2, 0.25, rgba=(1.0, 1.0, 1.0, 1.0), pos=start_pos[0]))
                                for _wi, _w in enumerate(waypoints):
                                    if str(_wi + 1) in _HIDE_GOALS:   # HIDE_GOALS= in run_stair_usd.sh (2026-11-19)
                                        continue
                                    route_pub.publish(_route_marker("waypoints", _wi, 2, 0.35, rgba=(1.0, 0.0, 0.0, 1.0), pos=_w))
                                for _ns, _cids, _col in (("scene_walls", (SEG_ID_WALL, SEG_ID_RAILING), (0.6, 0.6, 0.6, 0.8)),
                                                         ("scene_stairs", (SEG_ID_STAIRS,), (0.2, 0.8, 0.3, 0.8))):
                                    _seg = []
                                    for (_x0, _x1, _y0, _y1, _z0, _z1, _cid) in aabbs:
                                        if _cid in _cids:  # footprint rectangle at the box's top face
                                            _c4 = [(_x0, _y0, _z1), (_x1, _y0, _z1), (_x1, _y1, _z1), (_x0, _y1, _z1)]
                                            for _k in range(4):
                                                _seg += [_c4[_k], _c4[(_k + 1) % 4]]
                                    for _ci in range(0, len(_seg), 800):
                                        route_pub.publish(_route_marker(_ns, _ci // 800, 5, 0.02, rgba=_col, points=_seg[_ci:_ci + 800]))
                            _route_tick += 1
                        except Exception as e:
                            print("[viplanner] WARNING: route marker publish failed:", repr(e))
                    if _GHOST:
                        _ghost_plans.append((step, wp_idx, float(fear_val), pts.copy(),
                                             np.asarray(planning_goal, dtype=np.float32).copy()))
                    _lap("publish")
                    draw_iface.clear_lines()
                    # the debug lines are drawn into every RTX camera, not just the window: skipped headless
                    # (nobody sees the window; /go2/route has the plan). Kept with M2F=ros at the user's request
                    # (2026-11-03) although they also reach the colour image Mask2Former segments (seen labelled floor)
                    if pts.shape[0] >= 2 and not _HEADLESS:
                        color = (1.0, 0.4, 0.1, 1.0) if fear_val > FEAR_THRESHOLD else (0.4, 1.0, 0.1, 1.0)
                        starts = [pts[i].tolist() for i in range(pts.shape[0] - 1)]
                        ends = [pts[i + 1].tolist() for i in range(pts.shape[0] - 1)]
                        colors = [color] * len(starts)
                        sizes = [4.0] * len(starts)
                        draw_iface.draw_lines(starts, ends, colors, sizes)
                    _lap("draw"); _prof_report(step)
                else:
                    print("[viplanner] WARNING: camera.get_depth() returned None at step", step)

            # full 3D distance, not just XY -- an XY-only check let the robot "reach" an upper-floor
            # waypoint while still standing on the floor below it, whenever the two floors' XY
            # footprints overlap (which they do here: the 2F room sits directly above part of the
            # stairwell). Confirmed: it reported "reached waypoint 2/3" at z=0.30 (ground level)
            # while waypoint 2's actual target z was ~3.35 (2F), because it had wandered back under
            # the door's XY position at ground level after failing to find stair B.
            if _STUCK_STEPS and step % 100 == 0:
                _stuck_hist.append(np.array(_true_base_pos, dtype=np.float64))
                if len(_stuck_hist) == _stuck_hist.maxlen:
                    _moved = max(float(np.linalg.norm(q - _stuck_hist[-1])) for q in _stuck_hist)
                    if _moved < _STUCK_MOVE:
                        print(f"[viplanner] episode {episode}: STUCK at step {step} (moved {_moved:.2f} m in the last "
                              f"{_STUCK_STEPS} steps), on waypoint {wp_idx + 1}/{len(waypoints)} -> restarting")
                        break
            dist_to_goal = float(np.linalg.norm(base_pos - goal_np))
            # Explicit user request (U-shaped scene, single far-away 2F goal + VIPLANNER_STOP_ON_Z_MATCH):
            # the stall watchdog below was written assuming dist_to_goal (to goal_np, the CURRENT
            # waypoint) tracks whatever's actually being pursued right now -- true under the old
            # multi-waypoint design, where goal_np itself advanced to each near sub-goal in turn. With
            # a single far-away final goal and target_box/planning_goal picking a much closer dynamic
            # sub-target (the stairs entrance, the next step up, ...), goal_np no longer moves, so
            # climbing 4-5 steps up Stair A barely dents the huge remaining XY distance to the distant
            # final goal -- confirmed via a real run: the robot climbed to z=0.59 then the stall
            # watchdog (measuring against goal_np) read that as "no real progress" and forced a
            # recovery turn / wall-retreat, undoing the climb and leaving it oscillating at the
            # entrance indefinitely. Track progress against `planning_goal` (what's actually being
            # steered toward this step) instead -- goal_np is still used for the slowdown-near-goal
            # and REACH/Z-match checks below, where the real final goal is exactly what's wanted.
            stall_progress_dist = float(np.linalg.norm(base_pos - planning_goal))

            # VIPLANNER_RATES: latch the new command on the planner tick itself (plan ticks no longer
            # fall on step % COMMAND_HOLD_STEPS)
            if (_do_plan if _RATES is not None else step % COMMAND_HOLD_STEPS == 1):
                if abs(heading_error) < YAW_DEADZONE_RAD:
                    _viplanner_target_wz = 0.0
                else:
                    _viplanner_target_wz = max(-MAX_YAW_RATE, min(MAX_YAW_RATE, YAW_GAIN * heading_error))
                # turn-direction hysteresis (user 2026-11-03: "一直擺頭" in the landing U-turn and on 2F): with
                # the target behind it, heading_error flips between ~+170 and ~-170 deg, and so did the turn
                # direction. Past 140 deg keep turning the way it started until it is back under 140.
                if abs(heading_error) > math.radians(140):
                    if _turn_latch["dir"] == 0:
                        _turn_latch["dir"] = 1 if heading_error > 0 else -1
                    _viplanner_target_wz = _turn_latch["dir"] * MAX_YAW_RATE
                else:
                    _turn_latch["dir"] = 0
                _viplanner_target_vx = MAX_SPEED if abs(heading_error) < 1.0 else MAX_SPEED * 0.3

                # fear-based slowdown: the higher ViPlanner's fear (obstacle) signal, the slower we
                # go -- never fully frozen (their own original script deliberately avoids a hard
                # fear gate, since this checkpoint can report high fear constantly on out-of-
                # distribution scenes and a hard stop just freezes it forever), but a real
                # continuous braking response so it doesn't plow into walls at full speed.
                # MIN_VX_SCALE floor raised 0.15 -> 0.4 (was giving vx=0.09, which is BELOW the
                # threshold this HIMLoco checkpoint needs to produce a real walking gait from a
                # standing start -- it just stood in place instead, which also freezes the camera
                # view, so ViPlanner keeps recomputing the same fear/heading forever: a genuine
                # stuck deadlock, reproduced deterministically with a nearby first waypoint on the
                # stairs scene, not the CPU-climbing hang seen elsewhere this session).
                MIN_VX_SCALE = 0.4
                fear_scale = max(MIN_VX_SCALE, min(1.0, 1.0 - (fear_val - 0.2) / 0.3))
                _viplanner_target_vx *= fear_scale

                # slow down on approach to the goal so it doesn't collide with the goal marker
                if dist_to_goal < 1.0:
                    _viplanner_target_vx = min(_viplanner_target_vx, max(MIN_VX_SCALE * MAX_SPEED, MAX_SPEED * dist_to_goal))

                # going DOWN a flight (perception mode): walk it, don't run it. At MAX_SPEED it dropped
                # 3-4 steps at once off the top of a flight, ended nose-down 35 deg with the front legs
                # jammed and the gait frozen (user: "它下樓卡住了", 2026-10-14).
                if (GUIDANCE == "perception" and _percep_climbing
                        and _percep_descend and _stair_seeker.target is not None):
                    _viplanner_target_vx = min(_viplanner_target_vx, _PERCEP_DESCEND_MAX_VX)

            # every step (not just on a fresh COMMAND_HOLD_STEPS tick): start from ViPlanner's own
            # current intent, unmodified by any earlier step's override -- see the per-episode setup
            # comment for why this reset is here.
            target_wz, target_vx = _viplanner_target_wz, _viplanner_target_vx

                # NOTE: previously added a uniform floor here (target_vx = max(target_vx,
                # MIN_VX_SCALE*MAX_SPEED)) to cover the heading-based slowdown branch above
                # (MAX_SPEED*0.3=0.18, below the 0.24 floor used elsewhere). Reverted -- it fixed
                # the specific freeze it targeted but caused a *worse* regression: with vx forced
                # up to 0.24 even during a hard turn (wz near MAX_YAW_RATE), the robot no longer
                # has the option to slow down and pivot near-in-place, so instead it drives a
                # steady arc (radius ~ vx/wz) and got stuck in a stable circling loop for 4500+
                # steps rather than ever straightening out. The actual root cause of the freeze
                # this was meant to fix turned out to be the wall-repulsion block below cancelling
                # the heading-driven target_wz to ~0 (a blend, not a real fix) -- addressed there
                # instead of papering over it with a vx floor here.

            # wall-proximity safety margin -- checked every step (not just every COMMAND_HOLD_STEPS,
            # since "how close to a wall" changes faster than ViPlanner's own replan cadence), but
            # folded INTO target_vx/target_wz rather than hard-overriding vx/wz directly. It still
            # goes through the SMOOTH_RATE easing below like every other command change, so it can't
            # reintroduce the lurching/surging that COMMAND_HOLD_STEPS+SMOOTH_RATE were tuned to fix.
            #
            # First version of this hard-overrode wz using the sign of a cross product between the
            # dog's *current* heading and the escape direction -- unstable, because that sign flips
            # every step as the dog's own heading rotates, so it just spun in place near any wall
            # instead of committing to one escape direction. Replaced with a continuous body-frame
            # escape angle (same atan2/YAW_GAIN shape as the normal ViPlanner heading_error), which
            # is smooth in the dog's own heading and doesn't flip sign from noise alone.
            #
            # Also: the first version floored vx at MAX_SPEED*0.15 (~0.09 m/s) right at the wall --
            # this is BELOW the same MIN_VX_SCALE floor documented above that this HIMLoco checkpoint
            # needs to produce a real gait from standing, so it reproduced the exact "frozen position"
            # deadlock the MIN_VX_SCALE fix was for, just triggered by proximity instead of fear/goal-
            # approach. Floor kept consistent with MIN_VX_SCALE * MAX_SPEED here too.
            # Tried a full blend (target_wz = target_wz*(1-severity) + escape_wz*severity): can
            # cancel to ~0 when escape opposes the goal heading at moderate severity (0.9 vs -0.9
            # at severity=0.5 nets to 0) -- reproduced once as a 2000+ step deadlock at a door-frame
            # corner, heading_err~109 deg yet wz==0.00 the whole time, nothing ever perturbing it.
            # Tried a full hard-switch instead (escape always fully owns target_wz once inside the
            # margin): fixes that deadlock, but now a real run couldn't even commit to entering the
            # 1.5m-wide stair corridor at all -- any brief dip near either wall while lining up with
            # the entrance yanked steering fully away from the goal, so it just paced around outside
            # never climbing. Settled on: blend normally (gentle, lets it thread a corridor entrance
            # like the working baseline runs did), but only when *deep* inside the margin (severity
            # > 0.7 -- i.e. actually at risk of contact, not just a normal close pass) AND the blend
            # would net to a near-zero command (the specific cancellation pattern that caused the
            # door-frame deadlock), fall back to pure escape_wz to break that specific standoff.
            # stair-centerline assist -- RE-ENABLED per explicit user request, using the generalized
            # (any-flight-orientation) version from `_stair_centerline_correction` above instead of
            # the old Stair-A-only, X-matching-only one. The original was disabled because it kept
            # fighting ViPlanner's own legitimate guidance near the very top of a flight (locked
            # target_wz at -0.90 for 15+ steps while ViPlanner asked for +0.66..+0.90, nowhere near a
            # real wall) -- `_stair_centerline_correction`'s own `_CENTERLINE_TOP_CLEARANCE` gate
            # addresses that directly by releasing control before reaching each flight's own top,
            # instead of fighting the turn the way the old always-on version did.
            _c_axis, _c_center, _c_current = _stair_centerline_correction(base_pos[0], base_pos[1], base_pos[2])
            if _c_axis is not None:
                lateral_error = _c_current - _c_center
                if abs(lateral_error) > CENTERLINE_DEADZONE:
                    pull_world = (np.array([0.0, -lateral_error, 0.0], dtype=np.float32) if _c_axis == "y"
                                  else np.array([-lateral_error, 0.0, 0.0], dtype=np.float32))
                    pull_body = quat_rotate_inverse_wxyz(base_quat, pull_world)
                    pull_heading_error = math.atan2(pull_body[1], pull_body[0])
                    pull_wz = max(-MAX_YAW_RATE, min(MAX_YAW_RATE, YAW_GAIN * pull_heading_error))
                    centering_strength = min(1.0, CENTERLINE_GAIN * abs(lateral_error))
                    target_wz = target_wz * (1.0 - centering_strength) + pull_wz * centering_strength

            if _SCENE_PERCEP:
                # SCENE_SRC=perception: walls / drops from scene_perception_node.py's /perception/height
                wall_dist, wall_dx, wall_dy, _wall_box, _elev_drop = _percep_nearest_hazard(
                    base_pos[0], base_pos[1], base_pos[2] - (GHOST_BASE_HEIGHT if _logic_z_off else ROBOT_STAND_HEIGHT))
            elif _OBST_ELEV:
                # OBSTACLE=elevation: walls / obstacles / a flight's open sides from the elevation map
                # (nav_ros_io.nearest_hazard) instead of the aabbs and the virtual edge strips; a "drop"
                # hazard takes the edge strip's handling below
                wall_dist, wall_dx, wall_dy, _wall_box, _elev_drop = (_nav_io.nearest_hazard(
                    base_pos[0], base_pos[1], base_pos[2] - (GHOST_BASE_HEIGHT if _logic_z_off else ROBOT_STAND_HEIGHT)) if _nav_io is not None
                    else (1e9, 0.0, 0.0, None, False))
                if step % 100 == 0:
                    _aw = _nearest_wall(base_pos[0], base_pos[1], base_pos[2])
                    print(f"[viplanner] DIAG hazard step={step} elevation: d={wall_dist:.2f} dir=({wall_dx:+.2f},{wall_dy:+.2f}) "
                          f"drop={_elev_drop} | aabbs: d={_aw[0]:.2f} dir=({_aw[1]:+.2f},{_aw[2]:+.2f})")
            else:
                wall_dist, wall_dx, wall_dy, _wall_box = _nearest_wall(base_pos[0], base_pos[1], base_pos[2])
            # push_body: world-frame away-from-wall vector (wall_dx,wall_dy), rotated into the body
            # frame -- still needed below for the escape heading itself, just not for the margin
            # width any more (see the half-diagonal comment above).
            push_body = quat_rotate_inverse_wxyz(base_quat, np.array([wall_dx, wall_dy, 0.0], dtype=np.float32))
            _is_guardrail = _wall_box is not None and (
                round(_wall_box[0], 6), round(_wall_box[1], 6), round(_wall_box[2], 6), round(_wall_box[3], 6)
            ) in _guardrail_xy_set
            _is_edge_strip = _wall_box is not None and (
                round(_wall_box[0], 6), round(_wall_box[1], 6), round(_wall_box[2], 6), round(_wall_box[3], 6)
            ) in _edge_strip_xy_set
            if _OBST_ELEV or _SCENE_PERCEP:
                _is_guardrail, _is_edge_strip = False, _elev_drop
            # Take 5, per explicit user request ("把對角線加回去好了") after the real root cause of
            # the stairs-entrance hesitation turned out to be unrelated to this margin at all (see
            # the near_stairs_entrance / on_floor_reaching_goal / on_stairs gating fixes elsewhere in
            # this function) -- take 4's guardrail skip (effective_wall_dist=0.0, no soft avoidance
            # at all for guardrails) is no longer needed for that problem and was its own downside:
            # zero soft avoidance meant the only thing stopping contact with a guardrail was PhysX's
            # hard collision, which reads as the robot visibly walking right up against/scraping the
            # rail. Now that the actual hesitation bug is fixed, go back to the same conservative
            # half-diagonal margin for guardrails as for real walls -- gives a gentle push-away
            # before actual contact instead of none.
            effective_wall_dist = max(0.2, min(0.6, BODY_CLEARANCE + GO2_HALF_DIAGONAL))
            if _wall_box is not None and wall_dist < 0.6 and not _is_guardrail and step % 10 == 0:
                print(f"[viplanner] DIAG wall match step={step} pos=({base_pos[0]:.2f},{base_pos[1]:.2f},{base_pos[2]:.2f}) "
                      f"wall_box={tuple(round(v,3) for v in _wall_box)} wall_dist={wall_dist:.2f} "
                      f"is_guardrail={_is_guardrail} is_edge_strip={_is_edge_strip} effective_wall_dist={effective_wall_dist:.2f}")
            # GUIDANCE=hybrid off the stairs (user request 2026-11-03: "一直擺頭"): no steering override from
            # the wall margin -- next to the walkway people, Stair A's side and the landing it reversed
            # ViPlanner's turn every step (ViPlanner wz -0.90 -> final +0.90, ~400 flips a run). ViPlanner
            # sees those obstacles itself; the virtual edge strips along the flights still steer.
            # small boxes (people, < 1 m both ways) still steer: without it the dog brushed past a walkway person
            # at 0.55 m (user 2026-11-03: "一開始的人反而沒有避開")
            _small_obstacle = _wall_box is not None and (_wall_box[1] - _wall_box[0]) < 1.0 and (_wall_box[3] - _wall_box[2]) < 1.0
            # SCENE_SRC=perception as hybrid (2026-12-08, user: "我希望它走得方式要跟aabb一樣")
            _wall_steer = not ((GUIDANCE == "hybrid" or _SCENE_PERCEP) and not on_stairs and not _is_edge_strip and not _small_obstacle)
            if wall_dist < effective_wall_dist:
                escape_heading_error = math.atan2(push_body[1], push_body[0])
                escape_wz = max(-MAX_YAW_RATE, min(MAX_YAW_RATE, YAW_GAIN * escape_heading_error))
                severity = 1.0 - max(wall_dist, 0.0) / effective_wall_dist  # 0 at the margin, 1 at the wall
                blended_wz = target_wz * (1.0 - severity) + escape_wz * severity
                if not _wall_steer:
                    pass
                elif severity > 0.7 and abs(blended_wz) < 0.15 and abs(escape_wz) > 0.15:
                    target_wz = escape_wz
                else:
                    target_wz = blended_wz
                if _is_edge_strip and severity > 0.6:
                    # Explicit user request ("它還是為了避開所以從二樓跌落"): confirmed via a real run
                    # that the MIN_VX_SCALE floor below (kept for real walls/guardrails, where PhysX
                    # collision is the actual backstop and a brief slow approach while turning away is
                    # safe) let the robot keep walking FORWARD through a virtual edge-safety strip --
                    # no real collider exists there, so nothing physically stopped it -- while it spent
                    # 20+ steps spinning to resolve a large heading error at wall_dist~0, drifting all
                    # the way across the strip and off the actual tread edge. Edge strips mark a real
                    # fall hazard with no physical backstop, so let vx go to a near-stop instead of the
                    # usual floor once genuinely at one -- unlike the freeze-deadlock bug MIN_VX_SCALE
                    # was raised for (low vx for the WHOLE approach to a nearby waypoint), this only
                    # ever lasts the few steps needed to turn away from a confirmed edge.
                    target_vx = min(target_vx, MAX_SPEED * 0.05)
                else:
                    target_vx = min(target_vx, max(MIN_VX_SCALE * MAX_SPEED, MAX_SPEED * (0.75 - 0.35 * severity)))

            # stall watchdog: periodically check real progress, and if there isn't any, override
            # everything above with a forced, unambiguous turn -- see the per-episode setup comment
            # for why this exists instead of another blending patch.
            # Tracks dist_to_goal (3D distance to the CURRENT waypoint), not a fixed world axis --
            # tried X-only (every flight runs along X) and that mostly worked but is the wrong
            # signal once on the flat 2F room-crossing leg, where X isn't necessarily how it makes
            # progress. dist_to_goal auto-adapts: during a stair climb it's dominated by the z term
            # (real climbing progress, immune to lateral X/Y wobble from the centerline assist and
            # wall-repulsion), and during flat room navigation it's dominated by XY -- one signal
            # that means "getting closer to what actually matters" in every segment. Reset whenever
            # a waypoint advances so the distance jump to the next goal isn't misread as "no
            # progress" on the very next check.
            if _stall_check_dist is None:
                _stall_check_dist = stall_progress_dist
                _stall_check_pos = np.array(base_pos, dtype=np.float64)
            elif step % STALL_CHECK_INTERVAL == 0:
                progress = _stall_check_dist - stall_progress_dist  # positive == got closer to the goal
                # Explicit user request (2026-10-13, ghost-dog run): "closer to planning_goal" alone is
                # not a stall test. While climbing, planning_goal is the NEXT tread and moves up with
                # the robot, so the distance never shrinks -- a steadily climbing robot was flagged
                # every 200 steps (18 "stalls" in one clean 3F run) and each one forced an 80-step
                # max-rate turn the opposite way to ViPlanner: the left-right weaving, with or without
                # a gait. A stall also needs the robot itself to have gone nowhere: net 3D displacement
                # (z counts -- climbing is progress) under the same threshold.
                _stall_moved = float(np.linalg.norm(np.asarray(base_pos, dtype=np.float64) - _stall_check_pos))
                _stall_check_pos = np.array(base_pos, dtype=np.float64)
                if (progress < STALL_MOVE_THRESHOLD and _stall_moved < STALL_MOVE_THRESHOLD
                        and _stall_recovery_left <= 0 and _stall_backup_left <= 0):
                    if wall_dist < SAFE_WALL_DIST * 1.5 and _wall_box is not None:
                        # genuinely pinned near a wall, not just generically stuck -- a turn-in-place
                        # can't get past a wall that runs the whole length of a corridor, so retreat
                        # along that specific wall's own long axis toward whichever end is nearer,
                        # instead of spinning (see the per-episode setup comment for the real run
                        # this was diagnosed from).
                        wxmin, wxmax, wymin, wymax = _wall_box
                        print(f"[viplanner] DIAG stall wall match: base=({base_pos[0]:.2f},{base_pos[1]:.2f}) "
                              f"wall_box=({wxmin:.2f},{wxmax:.2f},{wymin:.2f},{wymax:.2f}) "
                              f"wall_dist={wall_dist:.2f} dx={wall_dx:.2f} dy={wall_dy:.2f}")
                        _wall_away_n = math.hypot(wall_dx, wall_dy)
                        if on_stairs and _wall_away_n > 1e-3:
                            # Explicit user request ("它現在卡在欄杆"): wedged SIDEWAYS against a
                            # railing running along the flight, the "back off past the wall's far
                            # end" retreat below means sliding along the railing back down the
                            # flight -- which a wedged robot can't do. On stairs, step straight
                            # away from the wall/railing instead.
                            _stall_backup_target = (base_pos[0] + 0.6 * wall_dx / _wall_away_n,
                                                    base_pos[1] + 0.6 * wall_dy / _wall_away_n)
                        elif (wxmax - wxmin) >= (wymax - wymin):
                            target_x = wxmin - 1.0 if (base_pos[0] - wxmin) <= (wxmax - base_pos[0]) else wxmax + 1.0
                            _stall_backup_target = (target_x, base_pos[1])
                        else:
                            target_y = wymin - 1.0 if (base_pos[1] - wymin) <= (wymax - base_pos[1]) else wymax + 1.0
                            _stall_backup_target = (base_pos[0], target_y)
                        _stall_backup_left = STALL_BACKUP_MAX_STEPS
                        _stall_backup_check_pos = (base_pos[0], base_pos[1])
                        _stall_backup_check_left = STALL_BACKUP_CHECK_INTERVAL
                        print(f"[viplanner] WARNING: stall detected at step {step} near a wall "
                              f"(dist={wall_dist:.2f}m) -- retreating toward {_stall_backup_target}")
                    else:
                        print(f"[viplanner] WARNING: stall detected at step {step} "
                              f"(only {progress:.3f}m closer to goal over last {STALL_CHECK_INTERVAL} steps) -- forcing recovery turn")
                        _stall_recovery_left = STALL_RECOVERY_DURATION
                        _stall_recovery_sign *= -1.0  # alternate side each time in case one direction re-traps it
                _stall_check_dist = stall_progress_dist

            if _stall_backup_left > 0:
                _stall_backup_check_left -= 1
                if _stall_backup_check_left <= 0:
                    moved = math.hypot(base_pos[0] - _stall_backup_check_pos[0], base_pos[1] - _stall_backup_check_pos[1])
                    if moved < STALL_BACKUP_MOVE_THRESHOLD:
                        print(f"[viplanner] WARNING: retreat itself made no progress at step {step} "
                              f"(moved {moved:.3f}m in {STALL_BACKUP_CHECK_INTERVAL} steps, likely "
                              f"physically wedged) -- abandoning retreat, forcing turn-in-place instead")
                        _stall_backup_left = 0
                        _stall_recovery_left = STALL_RECOVERY_DURATION
                        _stall_recovery_sign *= -1.0
                    else:
                        _stall_backup_check_pos = (base_pos[0], base_pos[1])
                        _stall_backup_check_left = STALL_BACKUP_CHECK_INTERVAL
            if _stall_backup_left > 0:
                to_target = np.array(
                    [_stall_backup_target[0] - base_pos[0], _stall_backup_target[1] - base_pos[1], 0.0],
                    dtype=np.float32,
                )
                if np.linalg.norm(to_target[:2]) < 0.3:
                    _stall_backup_left = 0  # reached the retreat point early -- hand back to normal logic
                else:
                    target_body = quat_rotate_inverse_wxyz(base_quat, to_target)
                    retreat_heading_error = math.atan2(target_body[1], target_body[0])
                    target_wz = max(-MAX_YAW_RATE, min(MAX_YAW_RATE, YAW_GAIN * retreat_heading_error))
                    target_vx = MIN_VX_SCALE * MAX_SPEED
                    _stall_backup_left -= 1
            elif _stall_recovery_left > 0:
                target_wz = _stall_recovery_sign * MAX_YAW_RATE
                target_vx = MIN_VX_SCALE * MAX_SPEED
                _stall_recovery_left -= 1

            # smooth vx/wz toward their (possibly just-updated) target every single step, instead
            # of snapping instantly -- with COMMAND_HOLD_STEPS lowered to 20 for reactive steering
            # in the stairs scene's narrow corridors, instant snapping (e.g. 0.24 -> 0.60 m/s)
            # every 0.33s read as the robot "lurching"/surging rather than walking smoothly.
            # SMOOTH_RATE=0.15 reaches ~95% of a new target within ~20 steps (one hold interval).
            if (
                abs(_viplanner_target_wz) > 0.15
                and abs(target_wz) > 0.15
                and (_viplanner_target_wz > 0) != (target_wz > 0)
            ):
                print(f"[viplanner] DIAG sign-flip at step {step}: ViPlanner wz={_viplanner_target_wz:.2f} "
                      f"-> final target_wz={target_wz:.2f} (heading_err_deg={math.degrees(heading_error):.1f}, "
                      f"wall_dist={wall_dist:.2f}, centerline_active={_c_axis is not None} ({_c_axis})")

            # VIPLANNER_FEAR_STOP=<fear> (FEAR_STOP= in run_stair_usd.sh, user request 2026-11-03: stop in
            # front of ground the traversability policy forbids): stand still while ViPlanner's fear is
            # above this -- it found no acceptable path. Opt-in: a standing robot's view doesn't change,
            # so it waits there for good (the deadlock MIN_VX_SCALE above was set to avoid). With M2F=ros
            # only when the policy relabelled >= 10% of the frame (2% froze it at the U-scene spawn: facing the boundary wall, fear 0.99, 4% grass in view): at the foot of the stairs Mask2Former
            # took the close-up steps for wall (fear 0.87) and it froze there with no grass in view.
            # Latched: once stopped it stays stopped until FEAR_STOP_CLEAR_TICKS replans in a row are
            # clear -- Mask2Former missed the grass in ~1 frame in 5, and each miss let it walk a few steps
            # until it had crept onto the grass (2026-11-03).
            _fear_stop_gate = _m2f_ros.get("denied_frac", 0.0) >= 0.10 if _M2F_ROS else True
            if _FEAR_STOP > 0:
                _fear_stop_hit = fear_val > _FEAR_STOP and _fear_stop_gate
                if _do_plan:
                    _fear_stop_state["clear"] = 0 if _fear_stop_hit else _fear_stop_state["clear"] + 1
                if _fear_stop_hit:
                    _fear_stop_state["latched"] = True
                elif _fear_stop_state["latched"] and _fear_stop_state["clear"] >= FEAR_STOP_CLEAR_TICKS:
                    _fear_stop_state["latched"] = False
                    _fear_stop_state["scan"] = None
                    print(f"[viplanner] FEAR_STOP released after {FEAR_STOP_CLEAR_TICKS} clear replans at step {step}")
                if _fear_stop_state["latched"]:
                    # no forward motion, but it may turn in place (user requests 2026-11-03):
                    # - toward the planning goal when turned away from it (stopped on Stair A facing south, it
                    #   only saw the 1F grass below the flight and stayed locked at the edge)
                    # - once facing it with the forbidden area straight ahead: scan right, and left after
                    #   150 deg without a clear view (it froze at the first walkway corner, the stairs sub-goal
                    #   straight across the grass, fear 0.55 for good). Scanning, once started, continues
                    #   until FEAR_STOP releases.
                    target_vx = 0.0
                    _to_goal = quat_rotate_inverse_wxyz(base_quat, np.array(
                        [planning_goal[0] - base_pos[0], planning_goal[1] - base_pos[1], 0.0], dtype=np.float32))
                    _goal_err = math.atan2(_to_goal[1], _to_goal[0])
                    _fwd = quat_rotate_wxyz(base_quat, np.array([1.0, 0.0, 0.0], dtype=np.float32))
                    _yaw = math.atan2(_fwd[1], _fwd[0])
                    _scan = _fear_stop_state.get("scan")
                    if _scan is None and abs(_goal_err) <= 0.3:
                        _scan = _fear_stop_state["scan"] = {"dir": -1.0, "start": _yaw}  # right first (user)
                    if _scan is not None:
                        _turned = abs(math.atan2(math.sin(_yaw - _scan["start"]), math.cos(_yaw - _scan["start"])))
                        if _turned > math.radians(150):
                            _scan["dir"], _scan["start"] = -_scan["dir"], _yaw
                        target_wz = 0.5 * _scan["dir"]
                    else:
                        target_wz = max(-MAX_YAW_RATE, min(MAX_YAW_RATE, YAW_GAIN * _goal_err))
                    if step % 100 == 0:
                        print(f"[viplanner] FEAR_STOP: fear {fear_val:.2f} (limit {_FEAR_STOP:.2f}), policy-denied "
                              f"{100 * _m2f_ros.get('denied_frac', 0.0):.0f}% of the frame, "
                              f"{_fear_stop_state['clear']} clear replans, goal {math.degrees(_goal_err):+.0f} deg, "
                              f"{'scanning ' + ('left' if _scan['dir'] > 0 else 'right') if _scan else 'turning to the goal'}, "
                              f"no forward motion at step {step}")

            # stair map looking / searching (2026-12-08, user: "為什麼它一開始會往左轉才想上樓梯"): "look" stands still while
            # the map fills, "search" turns on the spot (left, the way its sub-goal points) -- walking to the
            # search sub-goal took it 0.7 m left of the flight it faced at the start
            if GUIDANCE == "perception" and _percep_climbing and _percep_state in ("look", "search"):
                target_vx = 0.0
                target_wz = 0.0 if _percep_state == "look" else 0.5

            SMOOTH_RATE = 0.15
            vx += (target_vx - vx) * SMOOTH_RATE
            wz += (target_wz - wz) * SMOOTH_RATE
            if _GHOST:
                _t_g = timeline.get_current_time()
                _dt_g = max(0.0, min(_t_g - _ghost_prev_t, 0.1))
                _ghost_prev_t = _t_g
                _ghost_yaw += wz * _dt_g
                _nx = _ghost_pos[0] + vx * math.cos(_ghost_yaw) * _dt_g
                _ny = _ghost_pos[1] + vx * math.sin(_ghost_yaw) * _dt_g
                # ground under the new spot, searched from just above where a step up could be
                _gz_new = _ghost_ground_z(_nx, _ny, _ghost_pos[2] - _ghost_h + 0.5)
                if _gz_new is not None:
                    _ghost_pos[:] = (_nx, _ny, _gz_new + _ghost_h)
                else:  # nothing below (off an edge): fall straight down so FELL OUT still triggers
                    _ghost_pos[:] = (_nx, _ny, _ghost_pos[2] - 9.81 * _dt_g)
                _q = np.array([[math.cos(_ghost_yaw / 2), 0.0, 0.0, math.sin(_ghost_yaw / 2)]], dtype=np.float32)
                dog_art.set_world_poses(_ghost_pos[None, :].astype(np.float32), _q)
                dog_art.set_velocities(np.zeros((1, 6), dtype=np.float32))
                dog_art.set_joint_positions(DEFAULT_ANGLES[None, :], joint_indices=_JOINT_IDX)
                dog_art.set_joint_velocities(np.zeros((1, 12), dtype=np.float32), joint_indices=_JOINT_IDX)
                _ghost_path.append((step, _t_g, *_ghost_pos, _ghost_yaw, vx, wz, wp_idx))
            _diag_vx_deltas.append(abs(vx - _prev_vx))
            _diag_wz_deltas.append(abs(wz - _prev_wz))

            if step % 100 == 0:
                print(
                    f"[viplanner] episode {episode} step {step}: waypoint {wp_idx + 1}/{len(waypoints)} "
                    f"pos=({base_pos[0]:.2f},{base_pos[1]:.2f},{base_pos[2]:.2f}) "
                    f"dist={dist_to_goal:.2f} fear={fear_val:.2f} vx={vx:.2f} wz={wz:.2f} "
                    f"heading_err_deg={math.degrees(heading_error):.1f} "
                    f"seeking_stairs={seeking_stairs} near_stairs_entrance={near_stairs_entrance} "
                    f"on_stairs={on_stairs} planning_goal=({planning_goal[0]:.2f},{planning_goal[1]:.2f})"
                )
                _dts = np.array(_diag_dts) if _diag_dts else np.zeros(1)
                _fps = 1.0 / max(_dts.mean(), 1e-6)
                print(
                    f"[viplanner]   diag: frame_dt ms mean={_dts.mean()*1000:.1f} "
                    f"max={_dts.max()*1000:.1f} p95={np.percentile(_dts, 95)*1000:.1f} (~{_fps:.1f} fps) | "
                    f"vx_delta max={max(_diag_vx_deltas, default=0):.3f} wz_delta max={max(_diag_wz_deltas, default=0):.3f} | "
                    f"action_delta max={max(_diag_action_deltas, default=0):.3f} | "
                    f"fear_delta max={max(_diag_fear_deltas, default=0):.3f} mean={np.mean(_diag_fear_deltas) if _diag_fear_deltas else 0:.3f}"
                )
                _diag_dts.clear()
                _diag_vx_deltas.clear()
                _diag_wz_deltas.clear()
                _diag_action_deltas.clear()
                _diag_fear_deltas.clear()
            _z_matched = _STOP_ON_Z_MATCH and abs(base_pos[2] - goal_np[2]) < _Z_MATCH_THRESHOLD
            # fell off an open edge (Stair.usdc's 1F has no floor/wall past y=-2): nothing to recover,
            # don't burn the rest of max_steps free-falling
            # (judged on the sim's pose: falling out / over is the evaluation's call, not the robot's)
            if _true_base_pos[2] < -2.0:
                print(f"[viplanner] episode {episode}: FELL OUT of the scene at step {step} "
                      f"(base z={_true_base_pos[2]:.1f}), stuck on waypoint {wp_idx + 1}/{len(waypoints)}")
                break
            # Explicit user request ("它跌倒了"): tipped over on the stairs -- the policy can't get
            # back up, so end the episode instead of idling to max_steps. Body z-axis's world-z
            # component from the wxyz quaternion: 1 upright, 0 on its side (~0.34 = 70 deg tilt).
            _qw, _qx, _qy, _qz = _true_base_quat
            _body_up_z = 1.0 - 2.0 * (_qx * _qx + _qy * _qy)
            _tipped_steps = _tipped_steps + 1 if _body_up_z < 0.34 else 0
            if _tipped_steps >= 200:
                print(f"[viplanner] episode {episode}: FELL OVER at step {step} (body up_z={_body_up_z:.2f} "
                      f"at {base_pos[0]:.2f},{base_pos[1]:.2f},{base_pos[2]:.2f}), stuck on waypoint "
                      f"{wp_idx + 1}/{len(waypoints)}")
                break
            if dist_to_goal < REACH_THRESHOLD or _z_matched:
                if _z_matched and dist_to_goal >= REACH_THRESHOLD:
                    print(f"[viplanner] episode {episode}: Z MATCHED goal (base_z={base_pos[2]:.2f}, "
                          f"goal_z={goal_np[2]:.2f}) at step {step}, dist_to_goal={dist_to_goal:.2f} "
                          f"(XY not necessarily reached) -- VIPLANNER_STOP_ON_Z_MATCH=1")
                if wp_idx + 1 < len(waypoints):
                    print(f"[viplanner] episode {episode}: reached waypoint {wp_idx + 1}/{len(waypoints)} at step {step} -> advancing")
                    wp_idx += 1
                    goal_np = waypoints[wp_idx]
                    # force an immediate replan against the new goal instead of waiting for the
                    # next REPLAN_EVERY_N_STEPS tick -- also reset the smoothing vector so it
                    # doesn't keep pulling toward the old waypoint's stale heading for a moment
                    heading_error = 0.0
                    _heading_cos, _heading_sin = 1.0, 0.0
                    _stall_check_dist = None  # next check re-baselines against the new goal's distance
                else:
                    print(f"[viplanner] episode {episode}: REACHED FINAL GOAL at step {step}, dist={dist_to_goal:.2f}"
                          + (f" (estimate; true dist={float(np.linalg.norm(_true_base_pos - goal_np)):.2f})" if _POSE_ODOM else ""))
                    reached = True
                    break
        else:
            print(f"[viplanner] episode {episode}: stopped after max_steps={max_steps}, stuck on waypoint {wp_idx + 1}/{len(waypoints)}")

        if _GHOST:
            _gf = _os_check.path.join(_ghost_log_dir, f"episode_{episode:03d}.npz")  # (_os only exists when collecting)
            np.savez_compressed(
                _gf, path=np.asarray(_ghost_path, dtype=np.float64), reached=reached,
                waypoints=np.asarray(waypoints, dtype=np.float32),
                plan_steps=np.asarray([pl[0] for pl in _ghost_plans]),
                plan_wp=np.asarray([pl[1] for pl in _ghost_plans]),
                plan_fear=np.asarray([pl[2] for pl in _ghost_plans]),
                plan_pts=np.asarray([pl[3] for pl in _ghost_plans], dtype=np.float32),
                plan_goal=np.asarray([pl[4] for pl in _ghost_plans], dtype=np.float32))
            print(f"[viplanner] ghost: episode {episode} path ({len(_ghost_path)} steps, "
                  f"{len(_ghost_plans)} plans) -> {_gf}")

        if collecting:
            if _proprio:
                np.savez(_proprio_path, **{k: np.stack(v) for k, v in _proprio.items()})
            print(f"[viplanner] DATA COLLECTION: episode {episode}/{collect_episodes} done, "
                  f"{_sample_idx} samples saved so far to {collect_data_dir}")
            if episode >= collect_episodes:
                print(f"[viplanner] DATA COLLECTION complete: {_sample_idx} samples across {episode} episodes")
                return

        # brief pause at the goal so it's visually clear the walk finished, then loop again
        for _ in range(60):
            await app.next_update_async()
