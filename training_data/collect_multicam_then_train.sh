#!/bin/bash
# 4-camera 3D semantic fusion -> retrain ViPlanner (user request 2026-11-17, history.md 11-17), end to end:
#   1. MULTICAM=1 COLLECT=1 in three scenes (3F stair_usd, fire -> 2F, U-shape -> 2F), growin, ground-truth
#      semantics driving v3 (as every collection); Isaac Sim is stopped once each log says the collection is done
#   2. cost maps for fire / U-shape from the aabbs.json each run exports (stair_usd reuses stair_usd_scene/maps)
#   3. build_multicam_dataset.py per scene (needs the Swin-S worker on port 8769, see that script) -> <scene>_mc
#   4. train_stair_usd.py from v3 on the three fused sets
# Usage: [EPISODES=15] [SCENES="stair_usd fire ushape"] [TRAIN_FILE_NAME=multicam_v1] nohup ./collect_multicam_then_train.sh > logs/multicam_chain.log 2>&1 &
EPS="${EPISODES:-15}"
SCENES="${SCENES:-stair_usd fire ushape}"
NAME="${TRAIN_FILE_NAME:-multicam_v1}"
TD=/home/itri/Desktop/viplanner2/training_data
PY=/home/itri/miniconda3/envs/viplanner_train/bin/python

collect() {   # <scene> <extra env...>
  local scene=$1; shift
  local log=/home/itri/isaac-sim-docker/launch_mc_${scene}.log
  echo "[chain] collecting $scene ($EPS episodes) $(date)"
  docker rm -f isaac-sim >/dev/null 2>&1
  (cd /home/itri/Desktop/viplanner2/sim_launch && env "$@" SCENE="$scene" ROBOT=growin MULTICAM=1 COLLECT=1 EPISODES="$EPS" \
     COLLECT_DIR="${scene}_mc_raw" GUIDANCE=hybrid CONTROL_HZ=50 MAX_STEPS=8000 ./run_stair_usd.sh > "$log" 2>&1) &
  sleep 120
  until grep -q "DATA COLLECTION complete" "$log"; do
    if ! docker ps -q -f name=^isaac-sim$ | grep -q .; then
      echo "[chain] WARNING: Isaac Sim exited before $scene finished collecting"; break
    fi
    sleep 60
  done
  docker stop isaac-sim >/dev/null 2>&1
  wait
}

costmap() {   # <raw dir> <aabbs.json the run exported>
  cp "$2" "$1/aabbs.json"
  $PY "$TD/build_cloud.py" "$1/aabbs.json" "$1/cloud.ply" && $PY "$TD/build_costmap.py" "$1"
}

for scene in $SCENES; do
  case $scene in
    stair_usd) collect stair_usd ;;
    fire) collect fire GOAL="2.15,5.4,0.35;1.5,6.95,3.35" && costmap "$TD/fire_mc_raw" "$TD/fire_scene/aabbs.json" ;;
    ushape) collect ushape GOAL=2f GRASS=1 MATERIALS=1 && costmap "$TD/ushape_mc_raw" "$TD/stairs_scene/aabbs.json" ;;
  esac
done
echo "[chain] collection finished $(date)"

ENVS=""
for scene in $SCENES; do
  maps="$TD/${scene}_mc_raw/maps"
  [ "$scene" = stair_usd ] && maps="$TD/stair_usd_scene/maps"
  echo "[chain] fusing $scene $(date)"
  python3 "$TD/tools/build_multicam_dataset.py" --src "$TD/${scene}_mc_raw" --dst "$TD/${scene}_mc" --maps "$maps" || continue
  $PY "$TD/filter_fallen_samples.py" "$TD/${scene}_mc"
  ln -sfn "$TD/${scene}_mc" "$TD/data/${scene}_mc"
  ENVS="${ENVS:+$ENVS,}${scene}_mc"
done
echo "[chain] training $NAME on $ENVS $(date)"
TRAIN_FILE_NAME="$NAME" TRAIN_ENVS="$ENVS" TRAIN_ROBOT_WIDTH=0.60 $PY "$TD/train_stair_usd.py" > "$TD/logs/train_stair_usd_${NAME}.log" 2>&1
echo "[chain] training exited with $? at $(date)"
