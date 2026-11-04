# 現況快照

## 主要目標
把 Go2 機器狗用 ViPlanner（視覺導航）+ HIMLoco（步態 policy）跑起來，自主爬樓梯走到 2F 房間目標點。
現行主線是 Isaac Sim 5.1.0 獨立 Docker 環境 + 自建雙截樓梯場景，Isaac Gym 版（09-09）已不再更新。

## 現況

### 2026-09-16 ~ 10-06 摘要（原文封存在 history.md「2026-10-14 封存」段）
- **09-16/17 自建雙截樓梯場景**：`isaac_sim_bridge/viplanner_control.py`（控制迴圈）+ `isaac-sim-docker/home/open_scene_stairs.py`。
  修好樓梯背面誤標、入口不敢轉彎、landing 卡住等 bug 後 20/20 通過。v3 模型（`..._stairs_finetune_v3`，val 10.14）是之後所有微調的起點。
  即時參數：`REPLAN_EVERY_N_STEPS=8`、`COMMAND_HOLD_STEPS=8`、`HEADING_SMOOTH_RATE=0.4`。`DISABLE_STAIR_SIDE_WALLS` 開關、虛擬邊界牆、高度可走性檢查。
- **09-22 L 型樓梯場景**（`l_shaped_stair_scene_with_walls_viplanner.py`）：單一目標點模式穩定跑通。
  語意原則（用戶確認）：太高不可一步跨上 → 牆；有高度差但可爬 → 樓梯；其餘地板。
- **10-01 Stair.usdc**（`~/Downloads/Stair.usdc`，折返樓梯間 1F→3F，階高 0.18 m）：入口 `open_scene_stair_usd.py`、啟動 `run_stair_usd.sh`
  （`COLLECT=1 EPISODES=n COLLECT_DIR=x` 收集）。Flight3/Landing2 的碰撞經用戶同意寫進原檔（備份 `Stair.usdc.bak`）。
  新語意 RAILING（=fence 顏色，cost 同牆）。跌出場景 / 傾斜 >70° 持續 200 步會結束 episode。v5、v6、v6_cont 已訓練（舊相機、含假牆資料）。
  串接腳本 `training_data/collect_then_train_stair_usd.sh`：收集完自動關 container → 過濾 → 訓練。
- **10-02 往實機推進（四階段）**：①深度語意 `geometric_semantic_v2.py`（`GEO_V2=1`，整體 88%）完成；②無標註 cost map 工具
  （`tools/export_collision_mesh.py`、`build_cloud_from_mesh.py`）完成；③控制不依賴 aabbs（未做）；④實機（未做）。
  相機修正 `CAMERA_NEAR_CLIP=0.2`。控制迴圈跟 Kit 畫面更新跑（約 60 Hz），不是訓練時的 50 Hz。
- **10-06 combine_without_BlendersWall 場景**：`run_combine.sh` → `open_scene_combine.py`。splat 需轉 NuRec 才顯示；
  深度相機看不到 splat → `VIPLANNER_PROXY_DEPTH=1` 用碰撞方塊算深度；桌子當實心。3/3 到達。

### 2026-10-13 ~ 10-22 摘要（原文封存在 history.md「2026-11-04 封存」段）
- 幽靈狗測試（`GHOST=1`）找到搖晃主因 = 卡住偵測誤判；換 leo、新增 growin（`ROBOT=`）；實機路線定案為 Mask2Former 語意 + 腿部里程計（10-14）。
- 腿部里程計需 500 Hz 物理；stair_map（`GUIDANCE=perception`）上下三層都走通；步態改 50 Hz；U/L 型場景接上啟動腳本；growin 啟動卡死修好（10-21）。

### 2026-10-28 — 備份 + 版本控制；討論往純視覺語意導航的方向
- **備份**：`~/Desktop/viplanner2_backups/viplanner2_2026-10-28.tar.gz`（3.3 GB；含程式碼、notes、models、cost map、aabbs.json、cloud.ply；
  排除 `training_data/*/depth`、`*/semantics`、`percep_debug_down`）。
- **git init**：commit `495db46`、tag `v2026-10-28`（只收程式碼/設定/notes，大檔見 `.gitignore`）。之後改動可用 `git diff v2026-10-28`。
- 方向討論（細節在 history.md 10-28）：aabbs 是模擬真值、實機不可用；用戶希望靠視覺語意自主導航，傾向減少場景專屬手寫規則。
- **WVN 第 1 步完成**：`viplanner_control.py` 加 `VIPLANNER_SAVE_WVN=1`（`run_stair_usd.sh`：`SAVE_WVN=1 [WVN_DIR=名稱]`），
  每 replan tick 存 `ep###/frame_#####.npz`（rgb/depth/sem/sem_truth/相機位姿/traj_cam/traj_world/fear），每步存 `ep###/state.npz`
  （真實機身位姿、實際/指令速度、腳位置）。預設設定錄 3 趟 → `training_data/wvn/stair_usd_try1/`（1.6 GB，948 幀，3/3 到 3F，約 2500 步/趟）。
  相機實際為直式 960×600、HFOV 78°。第一次啟動遇 Hydra 啟動 segfault（已知偶發），重跑即正常。
  第一次錄的沒有腳位置（`_foot_view` 原本只在 LEGODOM_DUMP 開）→ 改成 SAVE_WVN 也開，重錄（3/3 到 3F，1047 幀）；舊的留在 `stair_usd_try1_nofeet/`。
- **WVN 第 2 步完成**：精簡重寫 `training_data/tools/wvn_offline.py`（conda env `wvn`，複製自 mask2former_env + scikit-image/imageio）。
  輸出 `training_data/wvn/stair_usd_try1_out/`（ep00N.mp4、每幀 trav/conf/final npz、metrics.json、model.pt）。
  結果（對 aabbs 語意評估）：可走 vs 障礙 AUROC 0.89 / 0.92 / 0.91（ep1/2/3）；ep3 平均 final：牆 0.02、欄杆 0.05、樓梯 0.45、地板 0.30。
  可通行分數頭幾乎沒學到東西（全部約 0.7–0.8，因為三趟都走得順、沒有負樣本），區分能力全來自信心值（重建誤差）。
- **U 型場景防摔測試**（無欄杆）：加 `VIPLANNER_NO_EDGE_GUARD=1`（`run_stair_usd.sh`：`NO_EDGE_GUARD=1`）關掉虛擬邊緣牆。
  leo 在 U 型出生點陷進地板卡死（腳 z=-0.25，未修，資料留 `ushape_noguard_leo_stuck/`）→ 改 growin：
  **3 趟全失敗**：ep1 從第一段樓梯側邊（+y）掉下 2 次後翻倒、ep2 掉下翻倒、ep3 卡在第一段樓梯頂 (-1.4,-1.0) 到 13000 步。
  → 沒有虛擬邊緣牆，ViPlanner + 步態守不住無欄杆樓梯。資料 `training_data/wvn/ushape_noguard_growin/`。
- **WVN 在 U 型場景失效**：信心值幾乎全為 0（當前幀重建誤差是走過區域的 10–30 倍）；落差 vs 同層可走 AUROC 0.16–0.34（<0.5，落差反而分數較高）。
  加信心值標準差下限（`CONF_SD_MIN_REL`）無改善。結果 `ushape_noguard_growin_out(_v2)/`；`WVN_DEBUG=1` 印診斷。

### 2026-11-03 — 退回沒有 WVN 的版本
- 程式碼退回 tag `v2026-10-28`：`viplanner_control.py` 還原（SAVE_WVN 錄製、`_foot_view` 改動、`NO_EDGE_GUARD` 開關都拿掉）、刪 `wvn_offline.py`，
  `~/isaac-sim-docker/run_stair_usd.sh` 還原（WVN 版留在 `run_stair_usd.sh.wvn`）。
- WVN 全部程式留在 git 分支 `wvn-trial`（`45d03bc`）；錄製資料 `training_data/wvn/` 未動。

### 2026-11-03 — 通行政策表：Mask2Former ↔ ViPlanner 改走 ROS2 topic（`M2F=ros`）
- 新增（`training_data/tools/`）：`m2f_worker.py`（mask2former_env，本機 TCP 8766，回傳 ViPlanner 類別 ID）、
  `m2f_ros_bridge.py`（系統 python3 + foxy：`/camera/rgb` → `/segmentation/raw` mono8）、
  `semantic_traversability_filter.py`（`/segmentation/raw` + `/traversability/policy` JSON → `/segmentation/filtered`，禁止類別改成 static 黑色）、
  `policy.yaml`（起始政策 `deny`/`allow`）、`run_seg_pipeline.sh`（一次啟動三支）。
- `viplanner_control.py`：`VIPLANNER_M2F=ros` 時每次 replan 發 `/camera/rgb`、等同 stamp 的 `/segmentation/filtered`（5 s 逾時→真值語意），
  另發 `/camera/depth`（32FC1）、`/viplanner/waypoints`（nav_msgs/Path，world）。`M2F=1`（HTTP）保留不動；額外樓梯相機在 ros 模式不跑 M2F。
- 驗證：主機端換政策即時生效；模擬 leo/stair_usd 3000 步，960×600 全解析度 humble↔foxy 正常，200 幀平均來回 47 ms、0 失敗。
- 用法：主機 `training_data/tools/run_seg_pipeline.sh [policy.yaml]` → `M2F=ros ./run_stair_usd.sh`；
  換政策 `ros2 topic pub -t 3 /traversability/policy std_msgs/String "{data: '{\"deny\": [\"stairs\"]}'}"`。

### 2026-11-03 — 草地 + 通行政策實測（growin、M2F=ros、policy deny terrain）
- 場景 `open_scene_stair_usd.py` 加 `STAIR_USD_GRASS=1`（`run_stair_usd.sh`：`GRASS=1`）：第一個小平台 + 第一段最後一階踢面鋪草地貼圖
  （只有外觀、無碰撞；貼圖 `~/isaac-sim-docker/home/textures/grass.png` 取自 gazebo-11）。原本第 8 階踏面版本已移除（當時相機畫面完全看不到草地，原因未查明）。
- Mask2Former 把草地認成 COCO `grass-merged` → ViPlanner **`terrain`**（不是 grass），`policy.yaml` 改為 `deny: [terrain]`。
- 結果（600 步）：爬樓梯後段（約 step 180–290）有偵測到 terrain、被塗黑，fear 升到 0.2–0.3，但狗**沒停**，照樣走上小平台：
  ① `GUIDANCE=full` 用 aabbs 子目標一路帶上去；② 狗走近／站上平台後 Mask2Former 改判草地為 `floor`，就不會被擋。
  另：有一幀幾乎整張（含牆）都被判成 terrain，Mask2Former 在這場景不穩。
- 除錯工具（scratchpad，未入 repo）：每幀存 rgb + 類別 ID 的 ROS 訂閱腳本。
- `GUIDANCE=off VIA_WAYPOINTS=1`（第一目標 = 平台 (3.4,4.49)，在草地上）再跑：狗照樣走過草地，step 851 到達目標。
  爬樓梯時 terrain 只佔畫面下緣 1–15%（被塗黑、fear 0.4–0.5 減速），靠近平台後草地**跑出相機視野**（growin 相機水平安裝、
  爬樓梯機身仰起，畫面幾乎全是牆），ViPlanner 看不到腳下草地。另外 debug_draw 的路徑線會畫進相機影像（汙染 Mask2Former 輸入）。
- growin 相機加 `VIPLANNER_CAM_TILT_DEG`（`run_stair_usd.sh`：`CAM_TILT=度`，預設 0 = 水平）。`CAM_TILT=20` 再跑：
  草地從樓梯中段到站上平台**一路都看得到、都被塗黑**（terrain 判斷穩定很多），但狗照樣走上去，step 698 到達平台目標。
  → ViPlanner 不是硬性約束：目標在黑色區域裡、且黑色區域深度是平的，它仍會規劃穿過去。要「不准過」需要規劃後的檢查（路徑經過禁止像素就停）。
- rviz：`go2_route.rviz` 可正常開；另做含 `/camera/rgb` 的設定會讓 foxy rviz2 啟動即 double free，已刪。
- 草地改成第一段第 10 階起所有踏面＋踢面＋平台；政策加 `deny_as`（禁止類別改標成哪一類，`policy.yaml` 設 `wall`，所有障礙類成本同為 2.0，
  但模型訓練只看過 wall）；控制加 `VIPLANNER_FEAR_STOP`（`FEAR_STOP=0.5`，fear 超過就站住，M2F=ros 時另需本幀 ≥2% 像素被政策改掉）。
  第一版沒有這個門檻：狗在樓梯口就停（相機下傾近看米色台階，Mask2Former 判成 wall/furniture，fear 0.87）。
  加門檻後：狗走到約第 4 階 (2.7,0.9) 偏向欄杆側、原地轉 400 步沒前進，step 700 才觸發 FEAR_STOP（11% 被改）。
  **主要問題：Mask2Former 多數時候把鋪草的樓梯判成 `stairs`**（形狀優先），只有部分幀判 terrain → 政策時有時無。
- `GUIDANCE=full`（其餘同上）：這趟草地偵測穩定（約 30 幀 T），但 fear 最高只到 0.39（第 9 階），沒觸發 FEAR_STOP，狗走上草地。
  → 平的地面標成 wall，ViPlanner（只在有高度的牆上學過 wall）不夠怕；要「不能走」需重訓或在輸入端讓它看起來有高度。
- 方案 2 輸入端假牆 `VIPLANNER_POLICY_DEPTH_WALL=1`（`POLICY_WALL=1`，需 M2F=ros）：被禁止像素所在的每一欄，從最近禁止像素往上整欄
  改成同深度的牆、語意標 wall（只改送進 ViPlanner 的輸入）。第一版只改禁止像素本身 → 牆只有 10–20 cm 高。
  整欄版 GUIDANCE=full：step 353–401 牆蓋滿 100% 畫面、距 0.45–0.56 m，**fear 仍只有 0.06–0.27**，狗走上草地。
  → 這個模型（`stairs_finetune_v3`）的 fear 對正前方的牆幾乎沒反應，FEAR_STOP 靠 fear 判斷行不通；通行表→改標→送進 ViPlanner 這段已確認正常。
- 同設定改 `GUIDANCE=off VIA_WAYPOINTS=1`：**有效** — fear 隨假牆升到 0.60–0.84，step 400 在第 5–6 階 (y=1.36) 觸發 FEAR_STOP 停下。
  但之後慢慢往前蹭（y 1.36→2.63，step 800 到第 10 階）：Mask2Former 有約 1/5 的幀沒認出草地（禁止像素 <2%），門檻打開就走幾步。
  → off 模式下通行表能讓 ViPlanner 停；剩下要加停止的「遲滯／鎖定」（連續 N 幀沒看到禁止區才放行）。
- 加鎖定（`FEAR_STOP_CLEAR_TICKS=10` 次 replan 都沒停止理由才放行）再跑 off：step 400 在第 5 階 (y=1.31) 停下，**到 step 1400 都沒放行**
  （中間 Mask2Former 漏判 3 幀也撐住）。但指令 vx=wz=0 時 growin 步態在樓梯上自己慢慢滑/挪：y 1.31→2.26、偏航轉了約 85°，
  step 1400 停在第 9 階，離草地（y=2.43）約 17 cm。→ 通行表＋ViPlanner 判停已成立；剩下是步態零指令時在樓梯上站不穩（待查）。
- ADE20K 版 Mask2Former（`facebook/mask2former-swin-large-ade-semantic`，對應表 `training_data/tools/ade_vip_map.py`）離線比較，
  同一趟 181 幀：接近草地那段（第 30–99 幀）認出草地 COCO 40/70、ADE 29/70（ADE 認出時面積較大，T 25 vs 20）；兩者聯集 47/70。
  兩者都把遠處台階上的草判成 stairs。ADE 推論約 27 ms/幀。
- `m2f_worker.py` 支援 ADE20K（模型名含 ade → 語意分割 + ade_vip_map）；`run_seg_pipeline.sh` 用 `M2F_MODEL=...` 指定。
  ADE20K 實跑（off＋假牆＋鎖定）：step 400 在第 5–6 階停下；連續 10 幀沒認出草地 → step 529 放行一次，走到第 7 階 (y=1.78) 又停下；
  之後到 step 1400 都鎖住，期間步態滑到 y=2.11（離草地 32 cm，COCO 那趟滑到 17 cm）。最後約 80 幀幾乎每幀都認出草地。

### 2026-11-03 — U 型場景草地步道（`open_scene_stairs.py`，`GRASS=1`）
- 除步道外全鋪草：1F 從出生點 (6,4) 沿 y=4 往西、x≈-5.15 轉南、進 Stair A；平台迴轉；Stair B；2F 穿門到遠角目標 (-10.4,-4.3)。
  步道寬 `WALKWAY_WIDTH` 先 1.2 m（growin 0.6×2），用戶要求改 1.8 m（1.5 倍）→ 比樓梯 1.5 m 寬，樓梯與平台不再有草。
- `GUIDANCE=full`：aabbs 子目標直接斜切 → 狗一開始就走上草地。`planner_steer`＋ADE20K＋假牆＋FEAR_STOP：**沿步道走完整段 1F（含轉角）到 Stair A**。
  FEAR_STOP 門檻 2%→10%（出生點面對邊界牆、看到 4% 草就被鎖死）。
- 問題：上 Stair A 後身體偏轉朝南，相機看到樓梯外 1F 的草（70%+）→ FEAR_STOP 鎖住，停止也禁止轉向 → 永遠鎖在樓梯邊。
  1.2 m 那趟還在 y=-2.01 從樓梯側邊滑落 1F；1.8 m 這趟停在 y=-1.80（邊緣 -1.95）不動。
  → FEAR_STOP 需改：停止時允許原地轉向，或只看路徑前方的禁止像素。
- FEAR_STOP 改成鎖住時只禁前進、可原地轉向 planning_goal（偏差 >17° 才轉）。步道加行人（`_add_walkway_person`，`PERSON_SEED`）：
  隨機左右時行人在偏南 0.3 m → 狗從南側踩草繞過、在草地上被鎖；改成固定在行進方向右側 0.5 m → **從左側 1.1 m 空間繞過、沒踩草**。
- 但 Stair A 上不去：步道南段到樓梯口只有約 1 m 直線，狗要 90° 左轉才能對準第一階，轉過頭從樓梯北側擦過、卡在樓梯側面，
  看門狗退回後在入口前打轉（step 1700–2800）。上一趟同設定有爬上去，屬於不穩定。
  → 步道轉角往西移（`WALKWAY_TURN_BACK=1.8`），樓梯前留約 1.8 m 直線。
- 新增 `/go2/chase_view`（sensor_msgs/Image rgb8，480×270，約 6 Hz）：另一台算繪相機放在 viewport 追蹤位置，給 rviz 看。
  `run_stair_usd.sh`：`CHASE_VIEW=1` 開；`HEADLESS=1` 用 `--no-window` 不開 Isaac 視窗並自動開 CHASE_VIEW（headless 實測可跑、topic 有畫面）。
  注意：指令換行沒加 `\` 時，前半行的 SCENE/ROBOT 等不會傳進腳本 → 開成預設 stair_usd 場景。
- debug_draw 的 ViPlanner 路徑線會畫進所有 RTX 相機（含狗相機 → 汙染 Mask2Former）→ HEADLESS 或 M2F=ros 時不畫。
- 卡頓：headless 與有視窗速度差不多（~16 vs 17 步/秒，目標 50）；kit 只用約 2 核。每 8 步一次 replan 的那步最長 ~365 ms
  （M2F 來回 87 ms，其中模型 31 ms、其餘是 foxy Python 傳大圖；另有 /camera/depth 2.3 MB、點雲、ViPlanner 等），全部串行。
- headless 第 2 趟：轉角沒卡（自己沿步道走到 Stair A）；但 Stair A 上不去／掉下：第一次爬 1–2 階往北滑落側邊，
  第二次（step 3400–3700）爬到第 4 階往南掉到 1F。無欄杆樓梯上 planner_steer 守不住兩側。
- 效能改善：追蹤相機 960×540→640×360、直接發原尺寸；`/camera/depth` 每 2 次 replan 發一次且 2×2 縮小；
  新增 `VIPLANNER_M2F_ASYNC=1`（`M2F_ASYNC=1`）不等本幀分割、用最新回來的（raw 以 stamp 配對）。
  結果：每步平均 62→50 ms（~16→20 步/秒），replan 那步 p95 ~365→~270 ms；剩下的 270 ms 尚未分析來源。
  追蹤畫面改每 2 步更新＋發布（原本每 8 步，實際只有 ~2.5 張/秒）。
- ASYNC 那趟：轉角提早斜切上草地 (-3.6,2.3)，看門狗退回步道後才往南（step 2500 回到步道 (-5.4,0.0)）。
- 追蹤畫面每 2 步：rviz 2.5→6.7 張/秒，但每步 50→67 ms；改 480×270（未測）。新增 `GUIDANCE=hybrid`（平地 planner_steer、
  樓梯上或距樓梯子目標 <1.5 m 改 full），未測。待辦：測 hybrid、量 replan 那 270 ms 的來源、轉角加途經點。

### 2026-11-04 — 上實機路線定案：路線一（RGB-D + elevation_mapping_cupy + OpenVINS 單目 VIO）
- **備份**：git tag `v2026-11-04`、`~/Desktop/viplanner2_backups/viplanner2_code_2026-11-04.bundle`（git 全歷史）、
  `isaac-sim-docker_2026-11-04.tar.gz`（腳本/場景/rviz/robots/tools，不含 log 與快取）。
- 用戶決定：高度圖用 elevation_mapping_cupy（`ros2` 分支，只支援 Jazzy）、VIO 用 OpenVINS **單目**、高度圖與 VIO **一起換**、
  場景紋理做成開關（`TEXTURE=1`）、實機型號未定先做模擬。細節見 history.md 11-04。
- 新 Jazzy 容器（CUDA 12.8 + cupy + grid_map + elevation_mapping_cupy + OpenVINS）；用戶已同意新 topic：
  `/clock`、`/imu/data`、`/camera/camera_info`、`/camera/depth`、`/vio/odom`、`/elevation/height`（+ TF）；VIO 影像另加 `/camera/gray`（用戶選）。
- 已實作：`isaac_sim_bridge/nav_ros_io.py`（IMU/clock 由 PhysX 子步回呼、影像、VIO 對齊世界、高度圖障礙）；`nav_stack/`
  （Dockerfile、`run_nav.sh`、`nav_bridge.py` 單一程序含 OpenVINS 監控重啟、轉點雲、轉接）；開關 `NAV=1`、`POSE=vio`、
  `OBSTACLE=elevation`、`TEXTURE=1`（U 型場景紋理）。啟動：`NAV=1 PHYSICS_HZ=500 TEXTURE=1 ... ./run_stair_usd.sh` + `nav_stack/run_nav.sh`。
- 實測：VIO（真值導引時）爬到第一段樓梯頂誤差 ~5 cm；POSE=vio 平地 36 s 漂 0.4 m，但樓梯上曾發散（調查中）。
  高度圖方向正確、樓梯開放側被標成障礙。U 型場景外牆透明 → 相機看不到、高度圖也偵測不到（場景設定問題，待用戶決定）。
- 效能：nav 版一度卡到 9 fps，py-spy 查到 47% 時間在 rclpy 檢查 Image.data 的 bytes → 改 `array('B')`；物理改 200 Hz、影像降頻 → ~20 fps。
- U 型出生點改成面向建築物（`DOG_START_YAW_DEG=180`）。外牆紋理試過後**依用戶要求改回透明**（TEXTURE=1 也透明）。
- **暫停路線一（用戶 11-04）**：換回 aabbs 版（不帶 NAV/POSE/OBSTACLE），之後再回來。上次全程 VIO 導航（test15，20 fps）未跑完。
  回來時：`NAV=1 POSE=vio OBSTACLE=elevation PHYSICS_HZ=200 TEXTURE=1` + `nav_stack/run_nav.sh`；外牆透明時出生點附近 VIO 容易漂。
- 修過的坑（細節 history.md 11-04）：IMU 要平均不能取瞬間值；靜態初始化要「站著→起步」；ZUPT 只看影像會誤判；
  影像實際落後兩個控制步；大型 best-effort 深度影像收不到；DDS 參與者數量上限；cupy 14/torch CUDA 13 版本。

### 2026-11-04（下午）— 回到 aabbs 版：即時通行政策、目標點實驗、Swin-S vs Swin-L
- 拿掉步道上的人；rviz 改 `go2_route_seg.rviz`（點雲 `/go2/points`、路線 `/go2/route` 含樓梯/牆俯視框線、分割影像；深度關）。
- 通行政策 JSON 加選用欄位 `relabel`（`{"deny": [], "relabel": {"terrain": "floor"}}` = 草地當地板走）；只有被改成障礙類別的像素才算禁止
  （POLICY_WALL 假牆只對這些）。通行政策程式 log：`training_data/tools/policy_filter.log`。
  主機 foxy 的 ros2 指令**不要設 CYCLONEDDS_URI**（那份 xml 是 humble 用的，foxy 讀不懂）。
- 新開關：`EDGE_GUARD=0`（關虛擬邊緣牆）、`GOAL=x,y,z|2f`（單次啟動改目標）；轉向死區依導引模式 full 5° / hybrid 10° / 其他 15°。
- 目標點實驗（樓梯口、平台東側、樓梯南/北側、Stair B 底下）後**改回 2F 房間中央**；出生點面向建築物。
- Mask2Former Swin-S vs Swin-L（`tools/m2f_compare.py`，結果 `training_data/m2f_compare_2026-11-04.txt`）：
  三樓樓梯間 mIoU 70.8 vs 75.1%；U 型＋草地 49.1 vs 56.2%（可走地面認對 57 vs 79%）；5090 每張 20.5 vs 29.3 ms。維持用 Swin-L。
  U 型測試集 `training_data/ushape_rgb_test/`（423 張，M2F=0 錄真值，GOAL=2f）。真值沒有草地類別，只能分三組比。
- 現行指令：`SCENE=ushape ROBOT=growin GRASS=1 M2F=ros POLICY_WALL=1 GUIDANCE=hybrid CAM_TILT=20 MAX_STEPS=8000 CONTROL_HZ=50 ./run_stair_usd.sh`

## 活躍問題
| 問題 | 狀態 |
|---|---|
| 入口附近有時會有 ~10 秒的左右微調（繞到正確 y 位置對齊走廊）才真正踏進第一階，不是每次都直衝直入 | 不影響最終成功率，暫不處理，之後如果想更乾淨可以再調 |
| waypoint 2 → 3（跨過 landing、進入 Stair B）這段偶爾會拖很久（20 個 episode 裡約 5 個明顯變慢，~2000-3600 步 vs 平常 300-500 步），但最後都有走完，不是卡死；推測是這個路口視覺較複雜，ViPlanner 自己的 fear 訊號偏保守導致放慢速度，不是像入口/landing 那樣的「導引被誤關掉」問題 | 未深入查，成功率不受影響，暫不處理 |
| Isaac Gym 版（`play_stairs_viplanner.py`）路徑寫死 `"viplanner 2"`（多空格）指向不存在資料夾 | 未修，該版本已非主線，暫不處理 |
| 狗跌倒（base z≈0.1）時 `run_walk` 不會偵測、會一直耗到 max_steps 才重置 | 未處理，收集資料時會浪費時間 |
| PyTorch 必須在 `timeline.play()` 跑起來之後才能碰 CUDA，否則第一個 physics step 無聲卡死 | 已解決，`run_walk()` 的程式碼順序刻意维持，未來改動別打亂 |

## 下一步
- **待用戶選：只加開 front_bottom 一台 / 4 台額外相機全開**，再測下樓（三樓場景、60 Hz 物理、50 Hz 步態）。
- 俯仰角守衛誤判（樓梯上轉身）待修；growin 啟動卡死已修（10-21），再多重開幾次確認。
- **500 Hz 物理是否設為預設**（待用戶決定；影響所有模擬結果）。500 Hz 下 stair_map 在樓梯中段曾反覆「重新對正」左右擺約 1500 步（之後自行脫困），待查。
- **leo 上比較 v3 vs v8（10-14，中斷未完成）**：v8 + `planner_steer` 3/3 到 3F（6736/5616/6346 步，`full` 約 2600 步）；v3 + `off` 1 趟跌倒、沒上樓梯
  （`off` 時真正目標在出生點旁 1.2 m、高 9 m，ViPlanner 走到正下方打轉）。v3 `planner_steer`、v8 `off` 尚未跑。排隊腳本範本在 history 無，需重寫。
- v8 資料：`stair_usd_leo` 50 趟 17883 筆（49 趟到 3F）；v8 10-13 18:19 訓完（30 epoch，best val 14.75，`TRAIN_ROBOT_WIDTH=0.54`，cost map 沿用 `stair_usd_geo/maps`）。
  `stair_usd_leo_partial32/`（27 GB，中斷的舊收集）未用，待用戶決定是否刪。
- **growin 過夜測試（10-13~14，GUIDANCE=full、v3，204 趟）**：180 到 3F（88%，步數中位 3544）、19 趟卡到 26000 步上限、5 趟跌倒。卡住原因未查。
- growin 相機範圍（xacro 0.52~6.0 m）是否套用，待用戶決定。
- 深度語意加 RealSense 類雜訊評估；階段 3（局部高度圖取代 aabbs 導引）
- **（10-28 提出）** 檢查 `build_costmap.py` 是否把樓梯井空洞/平台邊緣標成高 cost（讓 ViPlanner 自己學避開落差）；
  評估 SAM3 vs Mask2Former 當語意來源（準確率用 aabbs 語意圖當標準答案，延遲在目標硬體量）。待用戶確認：可否接受 RGB-D、可否拿掉場景專屬導引規則。
