# ViPlanner 機器狗語意視覺導航

Go2 / growin / leo 四足機器狗用 **ViPlanner**（視覺路徑規劃）+ **HIMLoco**（步態 policy）在 Isaac Sim 裡自主爬樓梯、走到目標樓層。
語意來源從模擬真值逐步換成 **Mask2Former** 分割 + **腿部里程計**，目標是搬到實機（Jetson AGX Orin）。

- 現況與下一步：[`notes/progress.md`](notes/progress.md)
- 決策與 debug 歷程：[`notes/history.md`](notes/history.md)
- 系統架構 / 困難與解決歷程（2026-12-15）：`notes/*.docx`

## 環境

| 項目 | 版本 / 位置 |
|---|---|
| 模擬 | Isaac Sim 5.1.0（Docker container `isaac-sim`，`~/isaac-sim-docker`） |
| ROS | ROS 2，`rmw_cyclonedds_cpp`，`ROS_DOMAIN_ID=60`（`sim_launch/cyclonedds.xml`） |
| 分割 | Mask2Former Swin-S / Swin-L（conda env `mask2former_env`） |
| 規劃 | `viplanner_core/`（ViPlanner 原始碼，`pip install -e viplanner_core`） |
| 實機 | Jetson AGX Orin |

## 目錄

| 路徑 | 內容 |
|---|---|
| `isaac_sim_bridge/` | 主控制迴圈 `viplanner_control.py`、樓梯地圖 `stair_map.py`、腿部里程計 `leg_odometry.py`、不用 AABB 的場景感知節點 `scene_perception_node.py`、深度幾何語意 `geometric_semantic_v2.py` |
| `sim_launch/` | Isaac Sim 啟動腳本 `run_stair_usd.sh`、各場景（stair_usd 三層樓、U 型、fire、T3、B14 導覽）、rviz 設定（見 [`sim_launch/README.md`](sim_launch/README.md)） |
| `training_data/` | 資料收集→cost map→訓練（`build_cloud.py`、`build_costmap.py`、`train_*.py`、`collect_*_then_train*.sh`）；實驗結果 `*.txt` |
| `training_data/tools/` | Mask2Former worker / ROS bridge、通行政策過濾 `semantic_traversability_filter.py`、四相機融合、語意體素融合、即時準確率與跑圖統計等工具 |
| `nav_stack/` | 實機路線：OpenVINS 單目 VIO + elevation_mapping_cupy（Jazzy Docker，`run_nav.sh`） |
| `viplanner_core/` | ViPlanner 原始碼（含本專案修改） |
| `stair_scene/`、`*_stair_scene*.py` | 早期自建樓梯場景 |
| `0908/`、`1013/`、`FINDINGS.md`、`himloco_navigation_actions.py` | HIMLoco 步態 policy 設定、robot 描述檔與驗證筆記 |
| `archives/` | 大檔壓縮包（模型、權重、meshes、場景、log），見下節 |

## 大檔還原

模型權重、robot meshes、場景 USD 和 log 不直接進 git，壓成 `archives/*.tar.xz.part*`（95 MB 分片）。在專案根目錄執行：

```bash
(cd archives && sha256sum -c SHA256SUMS)
for n in models robot_meshes scenes logs; do cat archives/$n.tar.xz.part* | tar -xJf -; done
cat archives/external_assets.tar.xz.part* | tar -xJf - -C ~   # go2 / growin 機器人與三層樓、B14、T3 場景（專案外路徑）
```

原始訓練資料（約 120 GB）不在 GitHub，留在本機 `~/Desktop/viplanner2_backups/`。詳見 [`archives/README.md`](archives/README.md)。

## 快速開始（三層樓、純感知導航）

```bash
cd sim_launch
SCENE=stair_usd ROBOT=growin M2F=ros ISAAC_SEM=1 GUIDANCE=perception SCENE_SRC=perception HEIGHT=odom \
  MAX_STEPS=8000 PHYSICS_HZ=500 CONTROL_HZ=50 POSE=legodom \
  nohup ./run_stair_usd.sh > ~/isaac-sim-docker/launch_<name>.log 2>&1 &

# host 端（ROS_DOMAIN_ID=60）
python3 isaac_sim_bridge/scene_perception_node.py
training_data/tools/run_seg_pipeline.sh            # Mask2Former worker + bridge + 通行政策過濾
rviz2 -d sim_launch/rviz/go2_odom_compare.rviz
```

`run_stair_usd.sh` 檔頭列出所有可用的環境變數（場景、機器人、導引模式、相機、收集資料等）。
