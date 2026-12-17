# sim_launch

Isaac Sim launch files for the semantic-vision dog (moved here from `~/isaac-sim-docker` on 2026-12-08).

| File | Use |
|---|---|
| `run_stair_usd.sh` | Starts the `isaac-sim` container with the chosen scene and `VIPLANNER_*` options (header comment lists them) |
| `cyclonedds.xml` | DDS config mounted into the container (also used by `~/isaac-sim-docker/run_isaac_sim.sh`, `run_combine.sh`, `nav_stack/run_nav.sh`) |
| `scenes/open_scene_stair_usd.py` | `SCENE=stair_usd`: Stair.usdc 3F building |
| `scenes/open_scene_stairs.py` | `SCENE=ushape`: U-shape stairs |
| `scenes/open_scene_fire.py` | `SCENE=fire` |
| `rviz/go2_odom_compare*.rviz` | Odometry vs. truth views for 3F / U-shape / fire / T3 |

Inside the container this folder is `/home/isaacsim/viplanner2/sim_launch` (read-only mount).
Assets stay where they were: growin USD in `~/isaac-sim-docker/home/robots/growin`, `~/Downloads/Stair.usdc`.

Current 3F perception run (no AABB for navigation):

```bash
cd ~/Desktop/viplanner2/sim_launch
SCENE=stair_usd ROBOT=growin M2F=ros ISAAC_SEM=1 GUIDANCE=perception SCENE_SRC=perception HEIGHT=odom \
  MAX_STEPS=8000 PHYSICS_HZ=500 CONTROL_HZ=50 POSE=legodom CHASE_DIST=1.6 CHASE_HEIGHT=0.9 \
  nohup ./run_stair_usd.sh > ~/isaac-sim-docker/launch_<name>.log 2>&1 &
# host side (ROS_DOMAIN_ID=60, rmw_cyclonedds_cpp):
#   isaac_sim_bridge/scene_perception_node.py, training_data/tools/{m2f_worker,m2f_ros_bridge,semantic_traversability_filter}.py
rviz2 -d ~/Desktop/viplanner2/sim_launch/rviz/go2_odom_compare.rviz
```
