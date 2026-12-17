# 官方 ViPlanner 的位置／目標處理（2026-11-18 查證）

用戶要求：先記錄官方做法，**尚未改程式**。

來源：
- 官方 repo `leggedrobotics/viplanner`（clone 在 session scratchpad，不在專案內，可能會被清掉；線上版
  https://github.com/leggedrobotics/viplanner）
  - 實機節點 `ros/planner/src/viplanner_node.py`（ROS1 Noetic）
  - 設定 `ros/planner/config/anymal_mount.yaml`
  - 路徑追蹤 `ros/pathFollower/`
  - sim demo `omniverse/standalone/viplanner_demo.py`
- 論文 arXiv 2310.00982v3（全文讀過）
- 其他文獻只看過搜尋摘要（TSIF 相關）

## 1. 位置（odom）從哪來：不是模型學的，是外部狀態估測
- ViPlanner 模型只吃「深度 + 語意 + 相機座標下的目標」，輸出路徑 + fear，**不負責定位**。
- 實機節點自己不估位置，用 **TF** 拿：
  - 設定 `world_id: odom`、`robot_id: base_inverted`
  - `:523` `pubPath()`：`lookup_transform(world_id, robot_id, 深度圖時間戳)`，把路徑轉成 odom 座標
  - `:654/657` `poseCallback()`：查相機在 odom 的位置（TF 自動串 odom→base→相機）。結果只拿來畫 rviz 標記，以及給 `imageWarp`
    做 RGB 和深度對齊（`spin()` 裡 `if False:` 關掉）
  - 查不到 TF 就等 4 秒（目標 1 秒），再查不到就丟掉這張圖
- `odom → base` 由「ANYmal software stack」的原廠狀態估測發布：
  - `ros/README.md`：「After launching the ANYmal software stack, run the VIPlanner」
  - pathFollower 預設 odom topic 是 `/state_estimator/pose_in_odom`
  - **ViPlanner 的 repo 和論文都沒有寫定位方法。**
  - 「原廠估測 = TSIF（腿 + IMU）」是從其他論文推論來的：TSIF 有公開版 ethz-asl/ANYbotics two_state_information_filter，
    但無法確認出貨版是否相同。文獻提到它有高度漂移、yaw 偏差觀測差、打滑時變差的問題。
- **結論：照字面「一模一樣」做不到**，因為官方沒有提供估測程式，而且 ANYmal 的估測不能直接套到 growin。
  最貼近的做法是 ViPlanner 側照官方 TF 流程，位置來源在實機用 growin 原廠估測，在 sim 用我們的 legodom 發 TF 代替。

## 2. 目標
- 實機：rviz WaypointTool 點 → `/mp_waypoint`（PointStamped，frame 由發的人決定，一般是 rviz Fixed Frame = odom）
- 每張深度圖（`depthCallback` `:783`）：
  1. 用 TF 把目標轉到 `robot_id`（base）
  2. 第一次查一次 base→相機靜態偏移 `cam_offset`、`cam_rot`（`:826`）
  3. `goalProjection()`（`:325`）：目標平面距離超過 `max_goal_distance`（learning_cfg 預設 15 m）就沿同方向裁到一半
     → `goal_cam = cam_rot.T @ (goal_base − cam_offset)`，**z 不歸零**
- 到達：相機座標目標的平面距離 < `conv_dist` 0.5 m（`:272`）
- sim demo（`viplanner_demo.py`）：用**真值**相機位置，用 `goal_transformer`（世界座標 z 差**歸零**後再轉相機座標），
  目標超過最大距離就暫停、要人重選。我們的 `goal_transformer` 就是照這支抄的。
- 訓練（`viplanner_core/viplanner/utils/dataset.py:810`）：`goals = pp.Inv(odom) @ 其他相機位姿`，目標是其他取樣點的相機中心，
  大多同一層、同一相機高度，所以世界座標高度差接近 0，就是註解「trained with z difference of 0」的由來。
  - 官方 ROS 節點不歸零也還好，因為目標都在平地附近；我們連爬三層，高度差可到 3 m，不歸零就超出訓練範圍。

## 3. 規劃與控制
- 10 Hz 規劃；語意 Mask2Former（R50, mmdetection）約 3 Hz，非同步重用最新一張；Jetson Orin AGX
- fear：論文寫 collision prob < 0.5 才執行；節點在 fear > 0.7 時觸發恐懼反應（buffer_size 3）停下
- 輸出 `/viplanner/path`（base 座標，另發 odom 版 `_viz`），會刪掉已經走過的點
- CMU pathFollower（`path_follower.launch`）：lookAheadDis 0.25、maxSpeed 1.5、yawRateGain 4.0、stopDisThre 0.4、
  sensorOffsetX 0.4 → twist 給原廠步態控制器
- 官方**沒有**任何跨幀語意平滑或 3D 累積：單幀 Mask2Former 直接用。
  `depth_reconstruct.py` 的「深度投到世界」只在訓練前建地圖用，而且用的是真值位姿。

## 4. 論文的實機實驗
- 人行道 + 一段樓梯，zero-shot。沒有多樓層，沒有定位或漂移的討論。長距離是用「少量人工選的 waypoint」接力完成。

## 5. 跟我們目前的差異（2026-11-18）
| 項目 | 官方 | 我們 |
|---|---|---|
| 位置 | TF，來自原廠估測 | 程式內變數（`POSE=truth` 或 `POSE=legodom`） |
| 目標 | `/mp_waypoint` 手動點 | guidance 自動給中間目標，程式內 |
| 目標 z | ROS 節點不歸零；sim demo 歸零 | 歸零 |
| 控制 | pathFollower | `viplanner_control.py` 自己算 vx、wz |
| 語意平滑 | 無 | 第四格 3D 累積（用 sim **真值**相機位姿 `cam_world_pos`，`viplanner_control.py:2583`；只用於顯示） |

## 6. 若之後要改成官方流程（方案，**用戶尚未同意實作**）
- 用戶傾向：控制保留我們的。z 歸零、目標來源還沒定；我建議保留歸零，guidance 改發 `/mp_waypoint`，rviz 也能手動點。
- 改動：
  - legodom 發 TF `odom → base_link`，加 `base_link → 相機` 靜態 TF
  - ViPlanner 改用 TF 查位置，用影像時間戳
  - 目標改訂閱 `/mp_waypoint`，裁切和 `conv_dist` 照官方
  - 開關（例如 `POSE_SRC=tf`）保留舊做法
- 會新增 ROS topic 和 TF，屬於改對外介面，動手前要再確認。
