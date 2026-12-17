#!/bin/bash
# Launch Isaac Sim (docker) with the user's Stair.usdc scene + Go2 + ViPlanner
# (home/open_scene_stair_usd.py). Same mounts as run_isaac_sim.sh plus ~/Downloads (Stair.usdc).
# Data collection: COLLECT=1 [EPISODES=30] [COLLECT_DIR=stair_usd_scene] ./run_stair_usd.sh
# Depth-only semantics (geometric_semantic_v2) for ViPlanner + saved data: GEO_V2=1
# ROBOT=leo (default here) | go2 | growin -- body USD + gait policy.
# CAM_TILT=<deg>: growin only -- tilt the front camera this many degrees down (default level).
# FEAR_STOP=<fear>: stand still while ViPlanner fear is above this (e.g. 0.5; default off).
# POLICY_WALL=1 (with M2F=ros): policy-denied pixels become a wall in the depth ViPlanner gets (quick policy check).
# REVERSE=1: start on 3F, goal on 1F (going down).
# GRASS=1: grass mat (visual only) on the first landing + every riser/tread of the first flight from step 10 (traversability policy test).
#   SCENE=ushape: grass everywhere but a walkway to the goal, plus one person at a random spot on the 1F walkway (PERSON_SEED=<n> to repeat it).
# Goal is the 3F point only; VIA_WAYPOINTS=1 adds the landing / 2F via points back.
# MODEL_NAME=<dir under training_data/models> loads that ViPlanner checkpoint instead of v3.
# GUIDANCE=full (default) | planner_steer (ViPlanner steers, still given the stairs sub-goal) | off (real goal, ViPlanner steers)
#   | hybrid (planner_steer on flat ground, full on the stairs)
#   | perception (stairs sub-goal from the semantic image + depth, no aabbs; use with M2F=1)
# MAX_STEPS=<n> caps one episode (default 26000).
# MULTICAM=1 (growin, 2026-11-17): the four cameras of viplanner2/"cameras 1.xacro" (front level, front-bottom,
#   left-bottom, right-bottom, each with its xacro depth range); with COLLECT=1 every sample also saves all four
#   cameras' rgb/depth/ground-truth semantics/pose to <COLLECT_DIR>/multicam/ (CAM_TILT is ignored).
# MC_POSE=legodom (with MULTICAM=1 M2F=ros, 2026-11-17): the fusion's camera poses from the leg odometry instead of
#   the sim's truth (ViPlanner / guidance keep the truth); use PHYSICS_HZ=500 (the leg odometry needs it).
# POSE=legodom (2026-11-17): ViPlanner and the guidance also use the leg-odometry base position (implies
#   MC_POSE=legodom; attitude, rendering and the fall checks stay at the truth); use PHYSICS_HZ=500.
# SAVE_RGB=1 (with COLLECT=1) also saves the camera colour image to <COLLECT_DIR>/rgb/N.png.
# M2F=1: semantics from Mask2Former (start training_data/tools/m2f_server.py on the host first).
# M2F=ros: the same over ROS2 topics (/camera/rgb -> /segmentation/raw -> traversability filter -> /segmentation/filtered);
#   start training_data/tools/run_seg_pipeline.sh [policy.yaml] on the host first.
#   M2F_ASYNC=1: do not wait for each frame's segmentation, use the newest one back (no hitch, not repeatable).
# Ghost dog (no gait, kinematic base; paths saved to training_data/ghost_logs/): GHOST=1 [GHOST_HEIGHT=0.30]
# Asynchronous sensor/planner rates (Hz, sim time) depth,semantics,planner: RATES=15,5,10 (not for collection)
xhost +local:docker >/dev/null 2>&1 || true
# SCENE=stair_usd (default, the Stair.usdc building) | ushape (open_scene_stairs.py: U-shaped stairs + 2F room)
#   | lshape (viplanner2/l_shaped_stair_scene_with_walls_viplanner.py: one-turn L stairs, 2F goal above the start)
#   | straight (viplanner2/straight_stair_scene_viplanner.py: one 10-step flight, 2F goal above the start)
#   | lab (open_scene.py: ~/Collected_lab_main lab room, one floor, dog by the door, goal far across the room)
#   | t3 (scenes/open_scene_t3.py: ~/Downloads/T3_fire_training_building.usd fire-training building, 2026-12-08; default start
#     outside the west door, goal 2F at the top of the U stair; T3_START="x,y,yaw_deg" moves the start)
#   T3_DOG=1 puts the dog in (default: scene only, with the camera tour of scenes/t3_tour.py, T3_TOUR=fire (default, fire-scene route up the U stair) / all (every room) / 0; T3_LIGHTS=1 adds ceiling + stair lights)
#   | fire (open_scene_fire.py: home/fire.usd from home/fire.py, two-floor concrete building, dog 1 m outside
#     the south door; GOAL=x,y,z, default the 1F main hall)
case "${SCENE:-stair_usd}" in
  stair_usd) SCENE_ENTRY=viplanner2/sim_launch/scenes/open_scene_stair_usd.py ;;
  ushape) SCENE_ENTRY=viplanner2/sim_launch/scenes/open_scene_stairs.py ;;
  lshape) SCENE_ENTRY=viplanner2/l_shaped_stair_scene_with_walls_viplanner.py ;;
  straight) SCENE_ENTRY=viplanner2/straight_stair_scene_viplanner.py ;;
  lab) SCENE_ENTRY=open_scene.py ;;
  fire) SCENE_ENTRY=viplanner2/sim_launch/scenes/open_scene_fire.py ;;
  t3) SCENE_ENTRY=viplanner2/sim_launch/scenes/open_scene_t3.py ;;
  b14) SCENE_ENTRY=viplanner2/sim_launch/scenes/open_scene_b14.py ;;   # 2026-12-15, scene only
  *) echo "Unknown SCENE=$SCENE (stair_usd | ushape | lshape | straight | lab | fire | t3 | b14)" >&2; exit 1 ;;
esac

# HEADLESS=1: no Isaac Sim window (--no-window); turns CHASE_VIEW on so the third-person view is on
#   /go2/chase_view for rviz. CHASE_VIEW=1 alone publishes it with the window open too.
# CHASE_DIST=m CHASE_HEIGHT=m: chase camera distance behind / height above the robot (default per robot, growin 3.2 / 1.8).
# FREE_CAMERA=1: the viewport no longer follows the dog -- move it yourself (/go2/chase_view still follows).
NOWIN=""; [ "${HEADLESS:-0}" = 1 ] && NOWIN="--no-window" && CHASE_VIEW=1

# NAV=1 (route 1, 2026-11-04): publish /clock /imu/data /camera/gray /camera/depth /camera/camera_info /tf_static
#   for the Jazzy nav stack (~/Desktop/viplanner2/nav_stack, elevation_mapping_cupy + OpenVINS); use PHYSICS_HZ=200 (>= 200 Hz IMU).
#   POSE=vio: guidance uses /vio/odom instead of the sim's base pose.
#   OBSTACLE=elevation: wall repulsion + edge safety from /elevation/height instead of the aabbs.
# SCENE_SRC=perception (2026-12-04, with GUIDANCE=perception M2F=ros): navigation reads no aabbs -- stairs and walls
#   from isaac_sim_bridge/scene_perception_node.py (run it on the host) over /perception/stairs + /perception/height.
# GOAL=x,y,z or GOAL=2f (ushape): goal for this launch instead of the one in open_scene_stairs.py.
# HIDE_GOALS=1[,2..] (fire scene, 2026-11-19): those waypoints (1-based) are not drawn in Isaac Sim or on /go2/route.
# EDGE_GUARD=0: no virtual edge-safety walls along the stair flights (no fall protection on unrailed stairs).
# TEXTURE=1 (ushape scene): concrete-like noise texture on every box so monocular VIO has features.
# ISAAC_SEM=1 (with M2F=ros, stair_usd / fire scene): /segmentation/gt from Isaac Sim's semantic camera (mesh labels), not the AABBs.
# MATERIALS=1 (ushape scene): concrete on the stairs + landing, slate stone tiles on the GRASS=1 walkway.
# DEBUG_PTRACE=1: allow py-spy / gdb to attach inside the container (debugging hangs only)
PTRACE_FLAG=""; [ "${DEBUG_PTRACE:-0}" = 1 ] && PTRACE_FLAG="--cap-add=SYS_PTRACE"
# T3 (2026-12-08): the run hung switching async rendering off before play (kit 100% CPU, as 2026-10-21). Keep the
# throttling extension from ever turning it on (the kit default is off), so nothing switches it. Only this flag:
# also passing --/app/asyncRendering=false crashed kit at start (HdxFreeCameraSceneDelegate).
KIT_ARGS=""; case "${SCENE:-}" in t3|b14) KIT_ARGS="--/exts/isaacsim.core.throttling/enable_async=false" ;; esac

docker run --name isaac-sim --rm --gpus all --network=host --runtime=nvidia $PTRACE_FLAG -u "$(id -u):$(id -g)" \
  -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e HOME=/home/isaacsim -e DISPLAY="${DISPLAY:-:0}" -e XDG_RUNTIME_DIR=/run/user/1000 \
  -e NVIDIA_DRIVER_CAPABILITIES=all -e ROS_DOMAIN_ID=60 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  -e CYCLONEDDS_URI=file:///home/isaacsim/cyclonedds.xml \
  -e VIPLANNER_USE_ORIGINAL_MODEL="${VIPLANNER_USE_ORIGINAL_MODEL:-0}" -e VIPLANNER_USE_GEOMETRIC_SEMANTIC=0 \
  -e VIPLANNER_COLLECT_DATA="${COLLECT:+/home/isaacsim/training_data/${COLLECT_DIR:-stair_usd_scene}}" \
  -e VIPLANNER_COLLECT_EPISODES="${EPISODES:-30}" \
  -e VIPLANNER_GEOMETRIC_SEMANTIC_V2="${GEO_V2:-0}" \
  -e VIPLANNER_RATES="${RATES:-}" \
  -e VIPLANNER_ROBOT="${ROBOT:-leo}" \
  -e VIPLANNER_HEADLESS="${HEADLESS:-0}" \
  -e VIPLANNER_CHASE_VIEW="${CHASE_VIEW:-0}" \
  -e VIPLANNER_CHASE_DIST="${CHASE_DIST:-}" -e VIPLANNER_CHASE_HEIGHT="${CHASE_HEIGHT:-}" \
  -e VIPLANNER_MULTICAM="${MULTICAM:-}" -e VIPLANNER_MC_POSE="${MC_POSE:-}" \
  -e VIPLANNER_FREE_CAMERA="${FREE_CAMERA:-0}" \
  -e VIPLANNER_CAM_TILT_DEG="${CAM_TILT:-}" \
  -e VIPLANNER_FEAR_STOP="${FEAR_STOP:-}" \
  -e VIPLANNER_POLICY_DEPTH_WALL="${POLICY_WALL:-0}" \
  -e VIPLANNER_GUIDANCE="${GUIDANCE:-full}" \
  -e VIPLANNER_MAX_STEPS="${MAX_STEPS:-}" \
  -e VIPLANNER_STOP_ON_Z_MATCH="${STOP_ON_Z:-0}" \
  -e VIPLANNER_SAVE_RGB="${SAVE_RGB:-0}" \
  -e VIPLANNER_M2F="${M2F:-0}" \
  -e VIPLANNER_ISAAC_SEM="${ISAAC_SEM:-0}" \
  -e VIPLANNER_M2F_ASYNC="${M2F_ASYNC:-0}" \
  -e VIPLANNER_GHOST="${GHOST:-0}" \
  -e VIPLANNER_MODEL_NAME="${MODEL_NAME:-}" \
  -e STAIR_USD_VIA_WAYPOINTS="${VIA_WAYPOINTS:-0}" \
  -e STAIR_USD_REVERSE="${REVERSE:-0}" \
  -e STAIR_USD_GRASS="${GRASS:-0}" \
  -e STAIR_USD_TEXTURE="${TEXTURE:-0}" \
  -e STAIR_USD_MATERIALS="${MATERIALS:-0}" \
  -e STAIR_USD_GOAL="${GOAL:-}" -e T3_START="${T3_START:-}" -e T3_DOG="${T3_DOG:-}" -e T3_TOUR="${T3_TOUR:-}" -e T3_LIGHTS="${T3_LIGHTS:-}" -e T3_LIGHT_GAIN="${T3_LIGHT_GAIN:-}" -e T3_CHASE="${T3_CHASE:-}" -e T3_CHASE_BACK="${T3_CHASE_BACK:-}" -e T3_CHASE_UP="${T3_CHASE_UP:-}" -e T3_EYE="${T3_EYE:-}" -e B14_TOUR="${B14_TOUR:-}" -e B14_EYE="${B14_EYE:-}" -e B14_ROUTE="${B14_ROUTE:-}" \
  -e VIPLANNER_HIDE_GOALS="${HIDE_GOALS:-}" -e VIPLANNER_ODOM_GHOST="${ODOM_GHOST:-}" -e VIPLANNER_STUCK_STEPS="${STUCK_STEPS:-}" -e VIPLANNER_STUCK_MOVE="${STUCK_MOVE:-}" \
  -e STAIR_USD_PERSON_SEED="${PERSON_SEED:-}" \
  -e VIPLANNER_PERCEP_DUMP="${PERCEP_DUMP:-}" \
  -e VIPLANNER_HEIGHT="${HEIGHT:-truth}" \
  -e VIPLANNER_LEGODOM_DUMP="${LEGODOM_DUMP:-}" -e VIPLANNER_LEG_XY_SCALE="${LEG_XY_SCALE:-}" \
  -e VIPLANNER_PHYSICS_HZ="${PHYSICS_HZ:-}" \
  -e VIPLANNER_NAV_STACK="${NAV:-0}" \
  -e VIPLANNER_POSE="${POSE:-truth}" \
  -e VIPLANNER_OBSTACLE="${OBSTACLE:-aabbs}" \
  -e VIPLANNER_SCENE_SRC="${SCENE_SRC:-aabb}" \
  -e VIPLANNER_EDGE_GUARD="${EDGE_GUARD:-1}" \
  -e VIPLANNER_CONTROL_HZ="${CONTROL_HZ:-50}" \
  -e VIPLANNER_EXTRA_CAMS="${EXTRA_CAMS:-1}" \
  -e VIPLANNER_GHOST_HEIGHT="${GHOST_HEIGHT:-}" \
  -e VIPLANNER_GHOST_LOG="${GHOST_LOG:+/home/isaacsim/training_data/ghost_logs/${GHOST_LOG}}" \
  -v /home/itri/Desktop/viplanner2/sim_launch/cyclonedds.xml:/home/isaacsim/cyclonedds.xml:ro \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw -v /run/user/1000:/run/user/1000:rw \
  -v /home/itri/isaac-sim-5.1.0:/isaac-sim:rw \
  -v /home/itri/fire_dog:/home/isaacsim/fire_dog:ro \
  -v /home/itri/Desktop/viplanner2:/home/isaacsim/viplanner2:ro \
  -v /media/itri/T7/viplanner/checkpoints:/home/isaacsim/viplanner_ckpt:ro \
  -v /home/itri/Desktop/viplanner2/training_data:/home/isaacsim/training_data:rw \
  -v /home/itri/isaac-sim-docker/home:/home/isaacsim:rw \
  -v /home/itri/Downloads:/home/isaacsim/Downloads:ro \
  -v /home/itri/Collected_lab_main/Collected_lab_main:/home/isaacsim/usd_scenes/Collected_lab_main:rw \
  isaac-sim-runtime:5.1.0 -c "cd /isaac-sim && ./isaac-sim.sh $NOWIN $KIT_ARGS --exec /home/isaacsim/${SCENE_ENTRY}"
