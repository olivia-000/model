# 決策與歷程記錄

## 2026-09-08 — HIMLoco checkpoint 架構確認 + IsaacLab 驗證

在 IsaacLab/PhysX 裡測試 `checkpoints/low_level_policies/user_gait_0908/policy.pt`，目的是
為了替移植到 Isaac Gym 做準備（見 `FINDINGS.md`，這份是當時整理帶去另一台機器的完整交接筆記，
建議直接看該檔案原文，這裡只記重點結論）：

- 這顆 checkpoint 是 `PolicyExporterHIM`（HIM = Hybrid Internal Model），不是單純 actor：
  estimator 吃 270 維（45 維 obs × 6 步歷史，time-major 排列）算出速度估計 + 16 維 latent，
  actor 再吃「最新一步 45 維 + 這兩個估計值」= 64 維輸出動作。**不要**自己拆開 estimator/actor
  分開重寫，整包當黑盒子丟 270 維進去就對了。
- 在 IsaacLab 裡要跟原始 legged_gym 訓練時一致，三個致命參數必須對齊，對錯任何一個都會導致
  「看起來wiring正確但高速就垮」：`stiffness=40/damping=1`（不是 IsaacLab 預設的 25/0.5）、
  `torque_limit=33.5`（不是預設 23.5）、且致動器模型必須是**平頭夾限 PD**，不能是 IsaacLab
  預設的 DC-motor 速度相關飽和曲線（換算成同樣數值也沒用，模型本身不同，這點是實測花時間才
  確認的，不是猜測）。
- 在 IsaacLab 裡速度越快越不穩（vx=0.6 直接反覆崩潰），懷疑是 PhysX 的 contact/friction
  solver 跟原始訓練環境（大概率是 Isaac Gym/legged_gym 本身）有 sim-to-sim 落差 —— 這正是
  「拿去 Isaac Gym 上驗證同一顆 checkpoint 在高速還穩不穩」這件事本身的動機。

## 2026-09-09 — Isaac Gym 完整整合（play_stairs_viplanner.py）

在 `/home/itri/HIMLoco/legged_gym/` 這個 legged_gym repo 裡，把上面驗證過的 checkpoint
接上 ViPlanner 視覺導航，實際在 `go2_stairs` 任務（U 型雙截樓梯 + 2F 房間）裡跑通。

### 為什麼拿掉 PathFollower，改成直接用相機座標軌跡點轉向
消融實驗 `play_stairs_viplanner_minimal.py`（拿掉整個拓樸層/PathFollower，單一固定目標點）
爬得比原本這支腳本（有 PathFollower）高很多：z 從 0.42 爬到 1.17，而原本版本卡在底部附近。
heading error 平均只有 0.09 度（~600 次 replan），證明 ViPlanner 自己的輸出方向沒問題，
問題出在 PathFollower 的 lookahead 搜尋 + world-frame 來回轉換 + 過高的 yaw gain。所以後來
把「直接讀相機座標系軌跡上第 15 個點算 heading_error = atan2(py, px)」直接搬進正式版，
PathFollower 整層拔掉。拓樸層（MultiFloorGoalManager/SubgoalSequencer，決定「現在該往哪個
subgoal 走」）保留不變。

### 為什麼指令改成「每 2 秒才更新一次 + 15 度死區」
這顆 checkpoint 本身有天生 yaw drift（`test_inherent_yaw_drift.py` 證實：即使指令是
「完全不轉」wz=0，機器人自己還是會固定往一個方向偏 10-22 度 —— 這是步態本身的不對稱，不是
控制邏輯的 bug）。原本每次 replan（~0.1秒）都送一次新指令，還加了 EMA 平滑（alpha=0.3）想
讓動作更穩，結果平滑把 70% 的修正指令都濾掉了，天生漂移就贏了，反而讓機器人卡住不動。拿掉
平滑後改善但還沒到最好。真正找到答案是對照 `play_stairs.py`（wz 永遠鎖 0，什麼都不修正）
反而爬得更高（z 到 1.16-1.84）——差別不在數值大小，而在**指令改變的頻率**：訓練時
`commands.resampling_time=10.0`，指令十秒才變一次，這支腳本卻每 0.1 秒就變一次，是訓練時
從沒見過的指令變化率。所以最終方案：vision 還是每 `REPLAN_EVERY_N_STEPS` 算一次估計值，
但真正送給機器人的指令 `(vx, wz)` 每 `COMMAND_HOLD_STEPS`（~2秒）才「決定」一次，且
heading error 在 15 度死區內就直接鎖 wz=0（不做小幅度連續修正），刻意貼近訓練時「指令很少變」
的分布。

### fear 值為什麼沒接安全門檻
這顆 checkpoint 是用真實世界資料訓練的，對這裡的合成方塊樓梯場景幾乎持續回報 fear≈0.97，
如果真的拿 fear>threshold 當急停條件，機器人會永遠卡住不動。所以目前只把 fear 記錄下來看，
不拿來做控制決策。

## 2026-09-10 — Isaac Sim 版本（獨立 Docker 環境，另開一條線）

同一天另外在 Isaac Sim 5.1.0 裡也把這顆 HIMLoco+ViPlanner 組合跑起來，但這是**完全獨立的
第二套實作**，不是沿用 `play_stairs_viplanner.py`：

- **為什麼另外建一個全新 Docker 環境，而不是用機器上既有的 `isaac-lab-base` container**：
  用戶明確給過最高等級規定——不准碰任何 session 開始前就已經存在的東西（container、
  docker-compose 設定、已安裝軟體等），即使改動看起來很小很安全也一樣。因此才有
  `/home/itri/isaac-sim-docker/`（image `isaac-sim-runtime:5.1.0`）這個全新環境，跟
  `isaac-lab-base` 完全不相干、互不影響。
- **場景跟狗模型都換了**：沒有用 `go2_stairs` 那個程式化樓梯場景，改用一般房間場景
  `Collected_lab_main/lab_main.usd`；狗也沒用 legged_gym 那支 `go2.urdf` 轉出來的模型，
  改用現成的 `/home/itri/fire_dog/go2.usd`。目前這條線**還沒**在樓梯場景裡驗證過。
- **`viplanner_bridge_isaacsim.py` / `camera_semantics_lab.py` 是重新移植的版本**：
  原本 `viplanner_bridge.py`/`camera_semantics.py` 依賴 Isaac Gym 的 API，Isaac Sim 環境
  沒有這些，所以重寫成不依賴 Isaac Gym 的版本；`camera_semantics_lab.py` 的語意分類邏輯也
  改成針對這個房間場景自己的 Wall/Cabinet/Floor bounding box，而不是樓梯場景的
  `ramp_cfg.yml`。
- **踩到的坑（花了約1小時才查出來，之後改這支控制迴圈務必保持順序）**：`viplanner_control.py`
  的 `run_walk()` 裡，PyTorch 絕對不能在 `omni.timeline...play()` 真正跑起來、且模擬跑過
  幾個 app-update 之後，之前碰 CUDA（連 `torch.cuda.is_available()` 都不行）——碰了的話
  第一個 physics step 會無聲無息卡死（沒有任何 log、CPU 卡在 100%）。這是 PhysX 跟 PyTorch
  的 CUDA context 衝突，不是 physics cooking 或 shader 編譯的問題（兩者都各自獨立測過，
  都在 1 秒內就完成，排除嫌疑）。所以目前程式碼順序刻意是：先建 physics scene → 呼叫
  `timeline.play()` → 跑幾個 warm-up update → 再建 Articulation/Camera → 最後才碰任何
  torch/CUDA/ViPlanner 相關程式碼。改這支檔案時不要打亂這個順序。
- **對本專案資料夾的直接影響**：`viplanner_core/viplanner/config/costmap_cfg.py` 和
  `learning_cfg.py` 這兩個檔案被直接改過——dataclass 裡原本用 mutable default（例如
  `field: dict = {...}` 這種寫法）在 Python 3.11 下會直接報錯，改成
  `field(default_factory=...)`。原因是這個包當初是寫給 Python 3.7-3.9 的，Isaac Sim
  這個 docker 環境跑的是 3.11。這兩個檔案現在看到的內容**已經是修好的版本**。

## 2026-09-16 — 樓梯入口「不敢轉彎、繞一大圈」的除錯過程

機器狗接近樓梯 A 入口時，會放棄直線走向入口，改繞一個很大的圈子才（有時）進去，用戶一開始
描述成「不敢轉彎到樓梯」。這是一次先後嘗試了三個假設、前兩個都被實測數據推翻的除錯過程，
記下來是因為結論違反直覺：**表面上看起來像轉向/安全邊界問題，實際根本原因跟牆壁安全邊界
完全無關**。

### 假設一（錯）：身體對角線安全邊界太保守，把整條走廊都算成太靠近牆
`viplanner_control.py` 的 wall-repulsion 邏輯原本對所有 `SEG_ID_WALL` 類物件統一套用
`GO2_HALF_DIAGONAL`（身體半對角線，任何朝向都成立的保守值，約 0.5m 有效邊界）。1.5m 寬的
樓梯走廊兩側都是護欄（薄扶手，真正危險性低），套用這個保守邊界後幾乎整條走廊都會觸發
「離牆太近」。第一次修正：把牆分成「護欄」（護欄/landing 分隔牆）跟「真牆」（房間牆/門框/
邊界牆）兩類，護欄改用方向性投影（沿當下朝向算，比較不保守），後來甚至改成護欄完全跳過
這層安全邊界（USD 實體碰撞還在，只是拿掉這層「軟性」提前迴避）。**結果：用戶回報「還是
一樣」。**

### 驗證假設一是否真的無關：加診斷 log 直接印出每次匹配到的牆是不是護欄
沒有再憑感覺改參數，而是在 wall-repulsion 觸發點加一行 log，印出匹配到的牆是不是護欄、
安全邊界有沒有真的被跳過。實測整段入口逼近路徑上，**每一次匹配到的牆都正確判定成護欄、
安全邊界確實被跳過**，但機器狗還是繞了一大圈。這證明了假設一从頭到尾就是錯的——問題完全
不在牆壁安全邊界這層。這步很關鍵：如果沒有加診斷直接驗證，很容易一直在同一個錯誤方向上
反覆調參數（事實上前兩次「改邊界公式」「乾脆跳過」都沒用，就是因為根本沒對到問題）。

### 假設二（對，但實作有 bug）：入口 waypoint 跟地面同高，樓梯導引機制沒有機會介入
場景裡樓梯導引的機制（一發現「當前 waypoint 的 z 跟機器人現在的 z 差很多」就直接用幾何方式
算朝向、完全不信任 ViPlanner 自己的原始軌跡預測）只有在 `z_gap > 0.3` 時才會啟動。查
`open_scene_stairs.py` 的 waypoint 定義才發現：入口 waypoint 本身就設在「樓梯前方 0.2m、
z=0.35」——幾乎跟地面同高，整段逼近路徑上 `z_gap` 永遠不會超過 0.3。也就是說，在機器狗真正
開始爬樓梯之前，這整段完全交給 ViPlanner 自己的原始預測在決定要往哪走，而它自己就是不想
直線靠近樓梯（可能是訓練資料裡樓梯本身帶有一定 cost，或訓練沒充分覆蓋「正對樓梯直線接近」
這個角度）。加了一個新條件：只要「當前 waypoint 本身」離某個樓梯 footprint 很近（1.5m 內），
不管有沒有高度差，一樣觸發幾何導引。**但第一次實作漏改了一個既有的 `not on_floor_reaching_goal`
guard**（這個 guard 原本是用來過濾「純粹因為 waypoint 標記本身的裝飾性高度誤差造成的假觸發」，
但機器狗本來就站在正確樓層上，這個 guard 幾乎永遠是 True，把新加的判斷整個蓋掉了，等於完全
沒生效）。同樣是先加 log 印出新判斷的值才抓到——印出來發現全程都是 False，才回頭發現是
guard 邏輯的問題，不是判斷本身的距離門檻設錯。

### 假設二實作 bug 修好之後又冒出來的新問題：目標點在兩種選擇策略之間亂跳
guard 修好、機器狗真的會被幾何導引拉向入口之後，測試發現又卡在門檻前原地繞：`dist_to_goal`
在 1.26～2.3 公尺之間震盪超過 3000 步不收斂。根本原因是機器狗的 XY 位置剛好卡在第一階樓梯
AABB 的邊界上，`on_stairs` 這個布林值每次 replan 之間 True/False 來回跳，而目標點選擇邏輯
剛好用 `on_stairs` 分兩套完全不同的策略（已經在爬樓梯時選「下一階」；還沒上樓梯時選「離
機器人當下位置最近的任一階」），兩套策略解出來的目標點常常不是同一階樓梯，導致瞄準方向
每次 replan 都跳來跳去。修法：入口逼近（尚未真正踏上樓梯）這個情境不要再從樓梯幾何重新
推導目標，直接瞄準 waypoint 本身（反正 waypoint 就設在入口前 0.2m），完全繞開會亂跳的
選擇邏輯。修好後連續跑了 7 個 episode 都順利通過入口、爬完整段樓梯。

### 這次除錯的方法論教訓
三個假設裡，只有第一個是靠「加診斷 log 直接驗證」才被推翻的；第二、三個問題也都是靠印出
中間變數的實際值才抓到（分別是 `on_floor_reaching_goal` guard 蓋掉判斷、`on_stairs` 邊界
抖動）。單純看代碼邏輯推理容易漏掉這種「條件組合出來剛好互相抵消」或「邊界值抖動」的情況，
之後遇到類似「看起來合理但實測不符預期」的行為，直接加 log 印真實運行時的中間值，比反覆
猜測調參數快得多。

## 2026-09-22 — L 型單轉角樓梯場景：接上狗 + ViPlanner，一連串除錯

新場景 `l_shaped_stair_scene_with_walls_viplanner.py`（專案根目錄）：把使用者自建的
`l_shaped_stair_scene_with_walls.py`（`FixedCuboid`版，無狗無控制）的座標數學搬到
`UsdGeom.Cube + UsdPhysics.CollisionAPI`，逐箱標 `SEG_ID_FLOOR/STAIRS/WALL`，加狗、算
waypoint、呼叫既有的 `isaac_sim_bridge/viplanner_control.py::run_walk()`（沿用 v3 模型 +
HIMLoco checkpoint）。單轉角樓梯：1.5m 寬、N=6 階、landing 1.5x1.5m、TOP_Z=1.20m。
`aabbs.json` 寫到獨立的 `training_data/l_shaped_stairs_scene/`，不覆蓋主線雙截樓梯自己的
`training_data/stairs_scene/`。手動組的 docker run 指令要記得帶上
`isaac-sim-docker/home:/home/isaacsim:rw`（HOME 掛載，沒這個 texture cache 寫入會失敗導致
整個啟動失敗）、`fire_dog:ro`、`viplanner_ckpt:ro`、`training_data:rw`。

### Bug 1：Stair B（轉 90 度沿 +Y 爬升那段）從側面摔下去
`viplanner_control.py` 的「虛擬邊界牆」（防止機器狗踩空側邊摔下樓梯）原本用「相鄰階梯是否
共用同一個 Y 座標」判斷是不是同一段樓梯——主線雙截樓梯兩段都沿 X 方向，這個假設一直成立。
這個新場景的 Stair B 沿 +Y 爬升，每一階 Y 座標都不同，被誤判成 6 段各自獨立的單階樓梯，
左右安全邊界完全沒作用。爬到 2/3 高度時從側面摔下去，摔回一樓後再也找不回樓梯，超時失敗。

用戶明確要求「樓梯不可以有牆壁」（比照真機沒有護欄），所以沒有在場景裡加實體護欄，改成
直接修 `viplanner_control.py`：用「階梯 AABB 是否真的緊鄰（重疊要達到較窄那個 box 寬度的
至少 50%，不只是 `_AABB_MARGIN` 造成的角落重疊）」做 union-find 分群，再用每群的 X/Y 延伸
長度自動判斷這段樓梯是沿 X 還是沿 Y 爬升，據此算出正確的左右安全邊界。
（第一版分群邏輯只看 AABB 有無重疊，導致 Stair A 和 Stair B 因為兩者角落 boxes 的
`_AABB_MARGIN` padding 剛好重疊 0.06m 被誤判成同一段樓梯——改成上面「50% 寬度重疊」才修對。）

### Bug 2：走去一樓樓梯口途中卡在 Stair A 最高一階附近原地震盪
拿掉護欄、修好分群邏輯後，狗改在「往 waypoint 1（一樓樓梯口）前進」階段卡住——牠從東側遠角
出發，直線路徑會先經過 Stair A 最後一階（最高、離牆很近）附近，那裡有語意補丁
（`_tag_wall_region`，標記「這面其實是牆不是樓梯」），牠被這塊補丁的軟性避牆推力和導航
目標的拉力卡在原地反覆震盪。用戶指出通用原則：「樓梯要在它可以上的高度才可以走，前方標記
是樓梯但高度太高要繞過去」——查到 `viplanner_control.py` 其實已有同樣訴求的舊功能
（`_CLIMB_RISE_LIMIT`，選瞄準哪個樓梯 footprint 時只挑爬得上去的），但只在「z 落差夠大」
那個分支生效，waypoint 1 走的是另一分支（`near_stairs_entrance`，直接瞄準 waypoint 本身，
沒有高度過濾，過去為了修另一個震盪 bug 刻意這樣分開）。修法：新增一段疊加在任何分支選定的
瞄準點之上的「側向閃避」——每步找離狗目前位置最近、但高度超過可爬範圍（0.35m）的樓梯
footprint，若在 1.2m 內就把瞄準點往旁邊推開（不是整個換一套選點策略，避免重蹈舊震盪回歸）。

驗證：4-waypoint 版本連續 3 個 episode 全部成功走到二樓目標（第 8131/8039/8041 步）。

### Bug 3：RViz 觀察到樓梯側面被標記成綠色（可走），逼它繞更大圈
用戶即時看 RViz 語意圖，發現從側面靠近樓梯時，樓梯的左右側面（每一階 box 是實心方塊，側面
其實是垂直牆面，不是能爬的踏面）仍是 `SEG_ID_STAIRS` 綠色，跟真正可走的踏面同色，網路自己
的路徑預測分不出「這個綠色是可爬的」還是「這個綠色只是同一個 class 但角度不對」。
`viplanner_control.py` 的虛擬邊界牆只影響控制迴圈的軟性安全邊界，刻意不寫進 `aabbs`（不
改變網路自己看到的語意圖）——這正是問題所在：物理防摔有了，但感知端沒有对应的修正。
修法：在場景腳本裡對 Stair A / Stair B 各自的左右側面加**語意專用**（無碰撞，複用
`_tag_wall_region`）WALL 補丁，整段長度、固定高度（避免鋸齒輪廓的舊 bug）。加上後 4-waypoint
版本從 ~8100 步大幅加速到 4419 步（幾乎快一倍）。

### Bug 4：用戶要求「上不去的地方都要改成牆壁」，樓梯最高一階背面補丁的間隙太寬
用戶指出樓梯最高一階朝 landing 方向外露的那面（Bug 2 提到的補丁）留的安全間隙太寬
（原本 2 階高度 ≈0.2m，讓機器狗有時會摔在樓梯轉平台的交界處），把間隙縮小成只留 1 階
（≈0.1m），兩段樓梯都改。驗證：4-waypoint 版本第 4696 步到達，z 軌跡平滑爬升無摔落。

### 單一目標點模式（L_SHAPED_SINGLE_GOAL）：從只給 4 waypoint 改成完全自主找路
用戶要求測試「只給二樓目標點，不給任何中間 waypoint，讓機器狗自己判斷 Z 軸落差、自己找
樓梯口」。第一次測試（沿用遠角出生點 (6,5)）第 9819 步成功，但比 4-waypoint 版本慢，且
之後用戶要求把出生點改到「二樓目標點正下方、Z=0」（讓 XY 距離目標幾乎為零，唯一真正的路
要繞一大圈走樓梯間），並把 waypoint 永久改成只有二樓那一個（不再是切換式的環境變數）。

改出生點後接連暴露出三個新 bug（全部是「舊機制隱含假設『出生點在樓梯西側、遠離二樓正下方』
這個前提，被新出生點打破」造成的）：

1. **`_stair_a_cleared` latch 提前誤觸發，一開場就把 Stair A 標成牆**：為了讓「已爬過的
   Stair A 不會被拉回去」這件事在沒有 waypoint index 可判斷的單一目標點模式下也成立，加了
   一個「機器狗 X 座標若曾經超過 Stair A 自己的最大 X」就永久鎖定「Stair A 已清空」的機制。
   但新出生點的 X 本來就在 Stair A 的東側（超過那個門檻），第一步就滿足條件，Stair A 從
   開場就被標成牆——用戶直接在 RViz 上看到、問「為什麼把一樓樓梯標記成牆」。修法：加一個
   `_stair_a_ever_climbed` 旗標，只有機器狗真的進過 Stair A 的 XY 範圍**而且**高度明顯高於
   正常站立基準（>0.45m，站在平地基準約 0.28-0.35m）才算「真的爬過」，latch 才准生效。

2. **`on_floor_reaching_goal` 只比對目標高度、沒比對機器狗自己的高度**：機器狗一開始完全
   不去找樓梯（`seeking_stairs` 全程 False），用戶反映「它應該要去找樓梯口啊」。查出
   `on_floor_reaching_goal`（判斷「目前站的地板本身高度範圍已經涵蓋目標高度，不需要爬樓梯」）
   只檢查目標的 Z 是否落在地板 tag 的 Z 範圍 ± 0.8m margin 內，從來沒檢查機器狗**自己**的
   Z——新出生點的 XY 剛好落在二樓地板（Floor_2）的 XY 範圍正下方，即使人站在一樓地面
   （z=0.29，離 Floor_2 實際表面 1.2m 遠、中間隔著一整片實體樓板），這個判斷依然因為 XY
   對得上而誤判為 True。修法：额外要求機器狗自己的 z 也要落在該地板 tag 的 Z 範圍內——但
   第一版沿用同一個 0.8m margin 還是不夠緊（0.29 仍落在 Floor_2 的 [1.05-0.8, 1.23+0.8]=
   [0.25,2.03] 內），改用不對稱的更緊 margin（下緣只留 0.15m 吸收 AABB padding 誤差、
   上緣留 0.5m 涵蓋機器狗站立高度+ waypoint 標記的 cosmetic 偏移）才真正排除這個假陽性。

3. **entrance-cluster 選點邏輯在兩段樓梯的入口之間來回拉扯 / 爬到一半被拉回自己樓梯的入口**：
   為了讓機器狗能自己找到正確入口（不是隨便選「XY 最近的某一階」，見 Bug 2 之後延伸出的
   `_CLIMB_RISE_LIMIT` 那條線），改成把目前有效的樓梯 AABB 依連通性分群成一段段樓梯，每段
   取「高度最低的那一階」當作該段的天然入口，取離機器狗最近的入口當目標。這個邏輯本身
   後來又暴露兩個子問題：
   (a) 已經在爬某一段樓梯、但暫時找不到「更前面」的下一階時（`ahead` 為空），這套入口選點
       邏輯會被觸發，而機器狗自己所在那段樓梯的入口往往正是離它「最近」的入口，於是被拉回
       自己剛爬上來的樓梯底部，反覆「爬一半、退回底部」循環好幾輪才碰運氣脫困。修法：入口
       選點只在完全不在任何樓梯上（`not on_stairs`）時才觸發；`on_stairs` 但找不到下一階時，
       改用原本的「附近爬得上去的最近一階」邏輯（比較不會跳到很遠的別段樓梯入口）。
   (b) 入口選點沒有做可爬性過濾：從地面某些位置看，Stair B 自己的入口（第一階，高度 0.70m）
       在 XY 直線距離上可能比 Stair A 的入口（第一階，高度 0.10m，真正從地面可爬）更近，
       即使 Stair B 的入口其實得先爬完 Stair A、穿過 landing 才碰得到。機器狗因此在兩段
       樓梯的入口之間來回拉扯，整個 13000 步都卡住沒進展。修法：入口候選也套用跟
       `_CLIMB_RISE_LIMIT` 一樣的可爬性過濾（高度需在機器狗目前高度 +0.35m 內），過濾後
       再挑最近的。

全部三個修好後，單一目標點模式第 3767 步順利到達目標，z 軌跡從頭到尾單調爬升，完全沒有
再摔落或來回拉扯。

### 這次的方法論教訓（延續上面 09-16 那次的心得）
好幾個 bug 都是「舊機制當初的設計假設，被之後的新需求悄悄打破」造成的：
`_stair_a_cleared` 假設出生點在樓梯西側、`on_floor_reaching_goal` 假設不同樓層的地板 XY
不會互相重疊、entrance-cluster 選點假設「最近的入口=可爬的入口」。改動機制本身時，要
特別去想「這個判斷背後偷偷假設了什麼場景/出生點配置」，不能只看新需求本身合不合理。

### 後續兩個追加請求：徹底拿掉緩衝間隙 + 平台邊緣摔落
用戶重申「太高狗爬不過去都要改成語意標籤標記牆」，把 Bug 4 留的 1 階間隙也拿掉，兩段樓梯
最高一階外露面補丁改成涵蓋完整外露高度（`HALF_Z`/`TOP_Z`，不再減去任何 `STEP_H`）。安全性
確認：跨過去那一刻機器狗實際高度（landing/Floor_2 上約 0.87-0.90m / 1.46-1.49m）本來就高於
補丁範圍（含 0.15m Z-margin 後上限 0.75m / 1.35m），所以補丁再怎麼加高都不會蓋到機器狗真正
站上平台那一刻的高度，不會重演 open_scene_stairs.py 那次「補太滿導致在頂端反覆震盪」的舊坑。

改完後用戶接著回報：機器狗成功爬上平台，但**從平台邊緣踩空掉下去**。平台（landing）四邊
只有兩邊跟 Stair A 出口 / Stair B 入口相接，另外兩邊（遠離 Stair A 的 +X 邊、遠離 Stair B
入口的 -Y 邊）完全沒有東西接著，踩下去就是直落 ~0.5m 到一樓地板。這兩邊原本因為「樓梯不可以
有牆壁」的要求被拿掉了實體護欄（見上面主要條目），但沒有補上語意標記，導致地板類的
`SEG_ID_FLOOR` 一路延伸到邊緣，機器狗的感知完全看不出邊界在哪。

修法：跟樓梯外露面/側面同一套邏輯——語意專用（`_tag_wall_region`，無碰撞）WALL 補丁，貼在
平台這兩個懸空邊。**這裡踩了一個新坑**：一開始把補丁高度設成只涵蓋「平台下方到地面的落差」
（0 到 `HALF_Z`），結果完全沒用——因為 `viplanner_control.py` 的 wall-proximity 檢查是拿
「機器狗自己當下的 z」去比對補丁的 Z 範圍（±0.15m margin），機器狗真正走在平台上時的高度是
~0.87-0.90m（平台面 HALF_Z=0.60 加自己站立的體態偏移 ~0.28m），遠高於補丁只到 0.60+0.15=0.75
的範圍，兩者完全對不上，等於補丁形同虛設。改成補丁高度用 `HALF_Z + 0.4`（=1.0m），確保機器狗
真正站在平台上巡邏時的高度落在補丁的匹配範圍內，這樣避牆機制才會真的生效。

修好後驗證：機器狗爬上平台後 z 穩定停在 0.85-0.90m（沒有再摔回地面），即使在平台上繞了
~2000 步找 Stair B 入口也沒有意外掉落，最後第 4756 步順利到達二樓目標。

**教訓**：語意補丁的「高度覆蓋範圍」不能只從幾何直覺（「這個空間有多高」）去設，要對照
`viplanner_control.py` 實際拿什麼值去比對（這裡是機器狗自己當下的 z，不是補丁底下空出來的
落差空間），否則補丁看起來合理，實際上永遠不會被觸發。


## 2026-10-01 — Stair.usdc 場景接入 + 欄杆語意

### Flight4 被當成「下一階」把狗拉回頭
一開始 Flight3 沒碰撞（只到 2F），但 Flight4 有標 STAIRS。狗爬到 Flight2 頂端、還沒踩上 2F 地板
（`on_floor_reaching_goal` 仍 False）時，「選下一個可爬的樓梯 footprint」挑到了跟 Flight2 XY 重疊的 Flight4，
planning_goal 被拉回身後，狗在樓梯井欄杆邊打轉。**原則：走不到的樓梯不能標 STAIRS**；另外目標點離任何
STAIRS footprint < 1.5m（`_ENTRANCE_SEEK_MARGIN`）會被當成樓梯口目標。

### 欄杆端柱卡死
平台目標點放在平台正中 (2.2, y) 時，狗爬完 Flight1 會斜切過去，撞上欄杆末端柱子 (2.2, 3.42) 卡 5000+ 步。
改成目標點在樓梯正前方 (3.4, 4.49)，讓狗先直走上平台再迴轉，迴轉路徑離柱子夠遠。

### 踏面數算錯（13 階高 ≠ 13 踏面）
每段樓梯 13 個 riser，但最後一個 riser 直接上平台，所以只有 12 個踏面（3.24m = 12×0.27）。一開始用 13 個
踏面標 STAIRS，Flight1 的標註伸進平台 0.27m、Flight2/4 整段錯位一格。從 mesh 頂點 z/y 的 unique 值才看出來。

### 欄杆 → ViPlanner 的 fence 類別
ViPlanner 原本的 `VIPLANNER_SEM_META` 就有 `fence`（OBSTACLE_LOSS），沿用它的顏色就不需要改網路輸入；
cost map 端在 `build_costmap.py` 跟 wall 一起把 loss 拉到 20。

### 環境注意
- 主機原生 `isaacsim-5.1.0` 因 glibc 太舊跑不起來，一律用 docker。
- 在 docker 裡用 `python.sh` 跑 pxr 腳本：檔名不能叫 `inspect.py`（跟 stdlib 撞名導致 SimulationApp 循環 import）；
  `SimulationApp` 會吃掉 stdout，要把 `sys.stdout` 導到檔案。
- 啟動偶發 Hydra `HdRenderIndex::_InsertSprim` segfault（exit 139），跟腳本無關，重跑即可。

### 疊層樓梯間（Flight1 正上方是 Flight3）讓「挑下一階」邏輯出錯（2026-10-01）
`viplanner_control.py` 的 flight 分群、入口挑選原本只看 XY 相鄰與「高度爬得上去（上限）」，在 XY 完全重疊的
疊層樓梯間會：(1) 從 Flight3 頂挑到隔著欄杆的 Flight4 第一階 → 撞欄杆；(2) 只改 `_flood_flight` 加高度連續後，
入口分群仍只看 XY，入口被選成正下方樓層的 Flight2 第一階，真正要爬的 Flight4 被「太高樓梯要繞開」nudge 推開
→ 入口前來回 12000 步。**教訓：同一個「flight」概念在檔案裡有好幾份實作（_flood_flight、入口分群、
_cluster_stair_flights、nudge 的 target flight），改一處要全部一致**；候選台階要有上下限（不能是正下方樓層的）。

## 2026-10-02 — 深度語意除錯紀錄（重要結論）
- **Isaac Camera 沒設 clipping range → 近端裁切 1 m**：1 m 內的幾何被切掉變透明，射線穿過樓板頂面打到樓板底面，
  深度看起來比地板低 0.2 m（樓板厚度）→ 平地出現假台階。用「固定相機拍水平地板」的控制實驗定位（深度 min 剛好 1.0）。
  深度確實是 distance_to_image_plane（垂直距離），中間一度誤判成直線距離，已更正。
- 用收集資料反推相機參數（HFOV、pitch、fy）都擬合不出來，因為混了多種誤差；**控制實驗**才是快速定位的方法。
- **AABB 標準答案在疊層樓梯間有先天錯誤**：上方樓梯底面落在其樓梯盒子內 → 被標成樓梯；樓板側面落在地板盒子內 → 標成地板；
  欄杆盒子包到踏面邊緣。評估時排除頭頂以上像素、排除欄杆。
- 相機在頭後面（0.15,0,0.15）時被自己的頭擋；移到 URDF front_camera 後，0.2~0.35 m 的深度是真實台階，min_range 要 0.21 不是 0.35。
- 踢腳板頂端是 17 cm 高的窄水平條 → 被當成一階 → 修法「窄條且緊貼高牆才排除」+「立面只歸屬樓梯」。
  只用窄條條件會把斜看的細長踏面也濾掉（樓梯辨識 90%→44%）。
- mesh 點雲：法向量正負號可分頂面/底面（Stair.usdc winding 一致）；地墊/色帶是零厚度薄片，其底面不能當天花板；
  實心樓梯底下的地板被蓋住 → 不可輸出成障礙物（2D cost map 會把整段樓梯變高成本）。


## 2026-10-06 — combine_without_BlendersWall：Gaussian splat 在 Isaac Sim 5.1 不顯示 → 轉 NuRec
- 場景 `Lab_scene_v1.usdc`：可見層只有 `OfficeSplat`（payload `3DGUT/office_bounded_room_zup.usdz`，
  `ParticleField3DGaussianSplat`，OpenUSD 26 的 schema，76 萬顆、SH 3 階）；`PhysicsLayer` 碰撞方塊在原檔就是 invisible，
  而且沒有顏色（displayColor 欄位存在但沒有值）。
- Isaac Sim 5.1 只認 NuRec（`UsdVol.Volume` + `OmniNuRecFieldAsset` + `.nurec` msgpack/gzip）。3DGRUT README 寫明
  NuRec 支援 Kit 107.3–110.1 / Isaac Sim 5.0–6.0；ParticleField 要 Isaac Sim 6.0。
- 轉檔：`isaac-sim-docker/home/tools/splat_to_nurec.py`，用 Isaac 的 python（`docker exec isaac-sim /isaac-sim/python.sh
  splat_to_nurec.py in.usdz out.usdz`）跑官方 `threedgrut.export.scripts.transcode --format nurec`。
  - Isaac 的 pxr 沒有 ParticleField schema class → monkeypatch importer，改用 `prim.GetAttribute()` 直接讀屬性
    （四元數照官方 importer 轉成 [w,x,y,z]）。post→pre activation 的轉換交給官方 adapter。
  - 3DGRUT 的 import 鏈會拉進訓練用套件（ncore、datasets、simplejpeg、tensorboard…）→ 用 meta_path finder 換成空殼模組。
    額外套件裝在 `tools/pylibs`（msgpack、plyfile、omegaconf、rich、tqdm、einops、kornia）。**不要讓 pip 把 numpy 裝進
    pylibs**（曾裝到 numpy 2.4，已刪除，會跟 Isaac 的 torch 衝突）。
  - 座標：官方輸出把原本 usdz 內的 local-to-world（含 roomAlignment）寫在 volume 的 `xformOp:transform:sourcePose`，
    payload 到 OfficeSplat 後位置跟原本一致（截圖確認狗站在 splat 地板上）。
  - NuRec 要求的 rtx render settings 存在它自己 layer 的 customLayerData，只有當 root layer 才生效 → 場景腳本用 carb 設定。
- 深度：NuRec splat 只出現在畫面，`distance_to_image_plane` 深度看不到 → splat 模式 ViPlanner fear≈1.0。
  `SHOW_PHYSICS=1`（顯示碰撞方塊）時 fear≈0.1、650 步到達。
- 解法（用戶選擇「畫面 splat＋深度用方塊算」）：`depth_from_aabbs()` 對 75 個 AABB 做 slab 光線求交，投影模型跟
  `reproject_depth_to_world` 完全相反（來回測試誤差 < 0.01mm）；命中距離 +1mm，避免點剛好落在面上時被
  `classify_world_points` 的邊界判斷因浮點誤差漏掉（不加的話約 6600/36864 像素沒有類別）。
  修改前的 `viplanner_control.py` 備份在 session scratchpad（`viplanner_control.py.before_proxy_depth`，暫存）。
- 偶發：關掉 container 後馬上重開，Isaac Sim 常在開場景前崩潰（`pure virtual method called`），多等約 10 秒再開就正常。

## 2026-10-13 — 換 leo 的踩坑紀錄
- 用戶隨身碟複製的大檔損毀：`base.STL`（54 MB，189 萬個頂點是亂碼）、權重一度 0 bytes。機身改用 HIMLoco 內同一份（md5 不同但大小相同、
  URDF 完全一致）。未動用戶 `1013/` 內檔案，轉檔來源另組在 `robots/leo/src/`。
- `fire_dog/leo.usd` 是另一套定義（LF_HAA 命名、軸向/小腿零點/機身前後都不同），不能直接配 HIMLoco 權重；一律用訓練同一份 URDF 轉 USD。
- 機身 108 萬面：PhysX 啟動時現算凸包會卡死在 timeline.play() 後（>7 分鐘）。離線先算凸包（492 面）當碰撞，外觀仍用原檔。
- **URDF 匯入器預設 drive type = acceleration**：力矩 = 慣量×kp×誤差，70 kg 的 leo 只出 ~40 Nm 直接趴下。轉檔後改成 force。
- Articulation 用 `joint_names=` 會把固定關節也算進編號（leo USD 保留腳掌等固定關節）→ index 12 越界。改用從 dof_names 算的 `joint_indices`。
- 無 inertial 的 link（base、imu_link）PhysX 會各補 1 kg → 設 0.01 kg。出生高度不能用零姿勢 bbox（腿伸直 0.82 m），leo 直接放 0.60 m。

## 2026-10-14 — 從 progress.md 封存的舊段落（09-16 ~ 10-06 原文）

### 2026-09-16 — 自建樓梯場景 + v3 模型 + 入口轉彎修正（本次）
- 場景/控制程式碼已搬到本專案內：`isaac_sim_bridge/viplanner_control.py`（控制迴圈）+
  `/home/itri/isaac-sim-docker/home/open_scene_stairs.py`（場景建置，掛載進容器，不在本專案內）。
  場景是自建的兩段式樓梯（Stair A → landing → Stair B → 2F 房間），不是 09-10 那個一般房間場景。
- 修過的重大 bug（細節見 history.md）：
  - 樓梯背面「露出的最後一階正面」被誤判成可走地板 → 用 `_tag_wall_region`（純語意標記，
    無實體碰撞）補上牆標記，且刻意在頂部留 ~0.3m 的 Z 間隙避免又卡在每段樓梯頂端來回震盪。
  - `wp_idx` 判斷 Stair A 該不該重標成牆的門檻，跟 5-waypoint 版本對不起來。
  - `_nearest_wall` 原本只看 XY，會把 2F 房間門框誤判成就在 Stair A 入口正上方 3 公尺處的近牆
    → 加了 `_WALL_Z_MARGIN`（目前 0.15）。
  - 機器狗在樓梯入口「不敢轉彎進去、繞一大圈」→ 根本原因不是牆壁安全邊界，是入口 waypoint
    幾乎與地面同高（z_gap 太小），完全沒有觸發樓梯導引，整段路交給 ViPlanner 自己的原始預測，
    而它就是不想直線靠近樓梯。已修正（見 history.md 完整除錯過程）。
- v3 微調模型：`training_data/models/plannernet_envstairs_scene_ep30_..._stairs_finetune_v3`
  （實際訓練了 60 epoch，目錄名字沒改到，val_loss=10.14，已確認收斂）。v2 整條訓練資料
  （點雲/cost map/rollout）都是修好「樓梯背面」bug 之前收集的，等於沒學到正確語意，
  v3 是用修好之後重新收集的資料全部重跑一次（build_cloud → build_costmap → 收集 rollout
  → 微調）。v2 模型跟最原始的 base checkpoint 都保留著沒刪。
- 目前用的即時互動參數（`viplanner_control.py`）：`REPLAN_EVERY_N_STEPS=8`、
  `COMMAND_HOLD_STEPS=8`、`HEADING_SMOOTH_RATE=0.4`。
- 又修了兩個相關 bug（同一天，入口修正之後才發現）：
  - 樓梯護欄原本高度跟著每一階「局部」升高（鋸齒狀輪廓），機器狗爬到比較高的階梯往後看時，
    視線會直接越過矮的護欄段看到走廊外的地板 → 改成整段樓梯護欄統一用最高高度（不再鋸齒狀）。
  - 機器狗爬完 Stair A 站上 landing 後常常卡住不動、常常正對著牆 2000+ 步才繼續 → 跟入口那個
    bug 是同一種模式：`near_stairs_entrance` 的判斷也錯誤地被 `on_stairs` 這個會抖動的布林值
    擋住，站在平台上時 XY 偶爾跟樓梯的判定框重疊，讓幾何導引被誤關掉。已拿掉這個門檻。
  - 兩個修正都是用「在控制迴圈裡存下語意圖片、直接用眼睛看」抓到的，不是純靠猜參數。
- 實測驗證：入口 + landing 修正後，連續跑了 20 個 episode，**全部順利通過入口、平台、爬完
  整段樓梯到 waypoint 4/5**，成功率 100%，沒有再卡住或貼牆。這是目前為止最穩定的一次驗證批次。

### 2026-09-17 — 護欄安全邊界加回對角線
- 之前為了解決入口轉彎的問題，把樓梯護欄（guardrail）的軟性避牆邏輯直接整個跳過
  （`effective_wall_dist=0.0`），只靠 PhysX 實體碰撞擋。現在確認真正的入口/landing 根因
  （見上面 09-16 那兩個 bug）已經修好，這個跳過就不再需要，而且會讓機器狗貼著護欄蹭過去
  （沒有任何提前的軟性推開）。已改回跟真牆一樣的保守半對角線邊界（`GO2_HALF_DIAGONAL`）。
- 實測：改回後連續 8 個 episode 都順利通過，沒有回歸。

### 2026-09-17 — 暫時拆掉樓梯/平台的牆做觀察，補了兩個安全機制
- 用戶要求暫時拆掉樓梯兩側護欄跟平台四周的牆（`open_scene_stairs.py` 新增
  `DISABLE_STAIR_SIDE_WALLS` 開關，目前設 `True`，要恢復正式跑就改回 `False`）純粹是為了
  觀察機器狗在沒有實體牆擋著時的原始行為。
- 拆牆後發現機器狗會走出樓梯側邊掉下去，因此補了兩個機制（純控制邏輯，不影響場景本身/
  語意圖片）：
  1. **高度可走性檢查**：選擇要爬的下一個樓梯 footprint 時，不再單純選「XY 最近的」，優先選
     「從目前高度爬得上去的」（高度差在 0.35m 內），避免瞄準語意標記是樓梯、但實際高度差太大
     爬不上去的目標。
  2. **虛擬邊界牆**：重用原本護欄用的同一套安全邊界機制（半對角線 + 逐步推離 + 嚴重時強制
     轉向），但不建實體物件——直接從樓梯階梯本身的真實寬度算出左右邊界，餵進控制迴圈的
     `wall_boxes_xy`（不進 `aabbs`，所以機器狗自己看到的語意圖片不會多出假牆）。兩段樓梯各
     自算，不寫死寬度常數。
- 實測：拆牆後連續 2 個 episode 都順利爬完整段樓梯、通過平台，沒有再掉下去。

### 2026-09-17 — 往「實機也可以用」的方向推進，決定先用深度分類器這條路
- 用戶明確要求這套系統之後也要能上真實硬體，不能只在模擬裡跑。現在的架構有個根本問題：
  控制迴圈幾乎所有安全機制（牆壁邊界、樓梯導引、虛擬邊界牆）都是直接查場景腳本自己記錄的
  真實座標（`aabbs`），真實機器人沒有這種上帝視角的標準答案可查，只有深度相機 + 語意分割。
- 查了 `viplanner_core`（ViPlanner 原始庫）本身，發現它已經內建一個為真實部署設計的方案：
  `viplanner/utils/geometric_semantic.py` 的 `compute_geometric_semantic()`——純靠深度算高度，
  不用場景標籤、不用訓練模型，天生就能上真機。缺點是只有「地板／障礙物」兩類，沒有樓梯專屬
  類別（樓梯在它眼裡是一條條「可走／不可走」交錯的高度條紋，不是一整塊）。
- **決策（用戶明確拍板，記錄備查）**：先走這條「深度分類器」路線——把 `viplanner_control.py`
  的語意輸入換成 `compute_geometric_semantic()`（已完成，`VIPLANNER_USE_GEOMETRIC_SEMANTIC=1`
  開關），收集新的訓練資料（`training_data/stairs_scene_geometric/`，拆牆狀態下收集，因為
  真機也不會有護欄），從最原始的 base checkpoint（不是 v3）重新微調出一版新模型。
  **如果這樣效果不夠好，再考慮訓練一個真正的語意分割模型**（用 RGB／深度辨認「這是樓梯」的
  形狀，而不是只看高度）——這是更大的工程（要自己訓練一個分割網路，還要處理模擬訓練、真實
  相機測試之間的 sim-to-real 落差），先不做，除非深度分類器這條路驗證不夠用。
- 目前進度：資料收集中（30 episode，拆牆狀態），收集完後接著微調。

### 2026-09-22 — 新的單轉角 L 型樓梯場景，接上狗 + 整套 ViPlanner，一連串除錯後單一目標點模式穩定跑通
- 新增 `l_shaped_stair_scene_with_walls_viplanner.py`（專案根目錄）：把使用者自建的
  `l_shaped_stair_scene_with_walls.py` 場景改用 `UsdGeom.Cube + UsdPhysics.CollisionAPI` 重建、逐箱標
  `SEG_ID_FLOOR/STAIRS/WALL`，加狗、接上既有的 `isaac_sim_bridge/viplanner_control.py::run_walk()`（v3
  模型 + HIMLoco checkpoint）。單轉角樓梯：1.5m 寬、N=6 階、landing 1.5x1.5m、TOP_Z=1.20m。
  `aabbs.json` 寫到獨立的 `training_data/l_shaped_stairs_scene/`，不影響主線場景自己的訓練資料。
- 手動組 docker run 指令時記得帶上 `isaac-sim-docker/home:/home/isaacsim:rw`（HOME 掛載，缺少會導致
  texture cache 寫入失敗、整個啟動失敗）、`fire_dog:ro`、`viplanner_ckpt:ro`、`training_data:rw`。
- 接上後陸續修了 7 個問題（樓梯側面摔落、入口震盪、RViz 側面誤標綠色、最高一階背面補丁間隙太寬後來
  乾脆完全拿掉、單一目標點模式下的三個新 bug、平台懸空邊緣踩空摔落），完整除錯過程見 `history.md`
  同日條目（含一個補丁高度設錯導致形同虛設的教訓：要對照 `viplanner_control.py` 實際拿什麼值比對）。
- **目前狀態**：4-waypoint 版本與單一目標點版本（`L_SHAPED_SINGLE_GOAL`，現已改成永久只用二樓目標點
  這一個 waypoint，出生點也改到二樓目標點正下方 z=0）都已驗證穩定成功，z 軌跡全程單調爬升無摔落。
- 語意標記原則（用戶確認）：太高（不可一步跨上去）一律標記牆；有高度差但可爬的才是樓梯；其餘是地板。
  目前場景的標法已符合這個原則（含兩段樓梯的最高一階外露面、左右側面補丁）。

### 2026-10-01 — 使用者提供的 Stair.usdc 場景接上狗 + ViPlanner、新增「欄杆」語意、重新訓練 v5（進行中）
- 場景：`~/Downloads/Stair.usdc`（折返樓梯間 1F→Flight1→平台→Flight2→2F→Flight3→平台2→Flight4→3F，
  階高 0.18m／踏面 0.27m，13 階高、12 個踏面）。原檔的 Flight3、Landing2 只有外觀沒有碰撞，經用戶同意
  **直接寫進 Stair.usdc**（複製 Flight2/Landing 的碰撞設定，原檔備份為 `Stair.usdc.bak`）。
- 入口腳本 `/home/itri/isaac-sim-docker/home/open_scene_stair_usd.py`；啟動 `isaac-sim-docker/run_stair_usd.sh`
  （`COLLECT=1 EPISODES=30` 為收集模式）。場景照原檔載入，不另外加燈／牆／碰撞（用戶明確要求）。
- 目標點：平台 (3.4,4.49) → 2F 中間 (2.2,-1.32) → 平台2 → **3F 中間 (2.2,-1.0,z 9.71)**；`max_steps=26000`。
- **新語意 RAILING（欄杆）**：`SEG_ID_RAILING=4` → ViPlanner 原有的 `fence` 顏色 [76,0,153]，cost 跟 wall
  一樣 20；控制迴圈的牆壁安全邊界也包含欄杆。改了 `camera_semantics_lab.py`、`viplanner_control.py`、
  `build_cloud.py`、`build_costmap.py`（`ROOT` 可用 argv[1] 指定場景）。
- **控制邏輯修正（`viplanner_control.py`，疊層樓梯間）**：選下一階/入口時加「視線被牆或欄杆擋住就不選」
  (`_los_blocked`)；flight 分群（`_flood_flight` 與入口分群）加高度連續條件；入口/下一段候選排除低於狗 1m 以上
  的台階；「太高樓梯要繞開」略過頭頂上方的樓梯。修改前原檔：scratchpad `viplanner_control.py.orig`（暫存）。
- 2026-10-01 追加（狗從樓梯井縫掉到 1F，再從 1F 無牆的 y=-2 邊緣掉出場景）：`viplanner_control.py` 加
  (a) 入口直線碰到牆/欄杆時，先走到入口前 0.8m 的準備點 (`_entrance_approach`)；(b) base z < -2m 直接結束 episode。
  欄杆語意 AABB 前後各加 5cm。**這兩項在 30 episode 收集中途才改，本批資料是用舊控制收的**（資料本身有效）；
  墜落中的樣本由 `training_data/filter_fallen_samples.py` 在訓練前自動刪除（串接腳本已加這步）。
- 驗證：修正後收集的前 3 個 episode **3/3 走到 3F**（6849~12208 步）。修正前會卡在 Flight3 頂欄杆、
  Flight3/4 入口前來回。v3 爬 0.18m 階時偶爾會中途轉身（fear 偏高），靠重新訓練改善。
- 訓練（用戶選擇）：只用此場景資料、從 v3 微調、收集 30 episode → `train_stair_usd.py`
  → `models/..._stair_usd_railing_v5`。串接腳本 `training_data/collect_then_train_stair_usd.sh` 收集完自動訓練，
  log 在 `training_data/logs/`。**若沒收斂：補收到 50 個 episode 再重訓**（用戶指示）。

- **資料與模型（2026-10-01）**：第 1 批 `stair_usd_scene` 19 ep（舊控制）、第 2 批 `stair_usd_scene_b` 11 ep（新控制）
  → v5（從 v3 微調 30 epoch，best val 21.72 @ epoch 26，最後 3 epoch 無進步，接近但未完全收斂）。
  用戶決定補到 50 ep：第 3 批 `stair_usd_scene_c` 20 ep（含跌倒偵測）→ 三批一起從 v3 重訓 **v6**（進行中）。
  串接腳本 `collect_then_train_stair_usd.sh` 會在 log 出現「DATA COLLECTION complete」時自動關 container
  （Isaac Sim 收完資料不會自己關）。`run_walk` 另加：機身傾斜 >70° 持續 200 步 → FELL OVER 結束 episode。
- 控制迴圈是跟著 Kit 畫面更新跑（約 60Hz），不是訓練時的 50Hz（dt 0.005 × decimation 4），步態在 0.18m
  階梯偶爾跌倒可能與此有關。

### 2026-10-02 — 往實機推進：深度語意（階段 1）完成、無標註 cost map（階段 2）進行中
- 用戶目標：**要能上真實機器狗**。分四階段：①深度語意 ②無標註訓練流程 ③控制不依賴 aabbs（局部高度圖）④實機（定位、相機規格、雜訊）。
- **相機修正（影響所有之後的資料/模型）**：`CAMERA_NEAR_CLIP=0.2`（原本沒設 → Isaac 預設 1 m 近端裁切，1 m 內被切成透明，
  會看穿樓板）；相機移到 URDF `front_camera` (0.327, 0, 0.043)、仍往下 8.6°（原本在頭後面會被頭擋）。v3~v6_cont 都是舊相機。
- **`geometric_semantic_v2.py`**（isaac_sim_bridge）：純深度 → 地板/樓梯/障礙物。重力轉正 + 每幀地面平面校正、法向量分水平/垂直、
  以狗為中心 5 cm 高度格、從腳底層 flood fill（高度差 ≤0.22）、短距離台階邊緣 + 擴散整個踏面、窄邊（踢腳板）過濾、
  立面只歸屬樓梯。乾淨評估資料 `stair_usd_eval_clip02_v2`：整體 88%，地板 69%，樓梯 90%，障礙物被判可走 4.4%（欄杆不計分，
  用戶決定欄杆就是細柱子）。評估腳本 `eval_geometric_semantic_v2.py`。
- 控制程式開關 `VIPLANNER_GEOMETRIC_SEMANTIC_V2=1`（`run_stair_usd.sh` 用 `GEO_V2=1`）；腳底高度用關節 FK。導引/防撞仍查 aabbs（階段 3 才改）。
- **修 bug**：`run_walk` 的「封鎖 Stair A」用 y 中心挑台階，在 Stair.usdc 把 Flight4 最上一階在最後一段改標成牆 → 新參數
  `block_first_flight_after_wp`（預設 3 不變，Stair.usdc 傳 None）。v5/v6 訓練資料最後一段有此假牆。
- **無標註 cost map**：`training_data/tools/export_collision_mesh.py`（docker 匯出碰撞三角形）+ `build_cloud_from_mesh.py`
  （朝上面才可站、上方 0.3 m 需淨空、從出生點 flood fill、藏在 ≤2.1 m 可走面下方的東西丟掉）。
- v6_cont（v6 再 30 epoch）best val 20.59，已接近收斂，但資料有假牆/舊相機問題。
- **進行中**：`stair_usd_geo` 收 50 episode（GEO_V2=1、新相機）→ 自動從 v3 訓練 `stair_usd_geo_v7`（`logs/chain_stair_usd_geo_v7.log`）。

### 2026-10-06 — 開啟新場景 combine_without_BlendersWall
- `combine_without_BlendersWall 1.zip` 解壓到 `scenes/combine_without_BlendersWall/`（`Lab_scene_v1.usdc` + `3DGUT/office_bounded_room_zup.usdz`）。
- 啟動：`isaac-sim-docker/run_combine.sh` → `home/open_scene_combine.py`（只開場景，無狗/ViPlanner）。已成功開啟（246 prims）。
- 已接上 Go2 + ViPlanner（原始 base 模型，T7 外接碟沒掛載 → `run_combine.sh` 改掛 `base_checkpoint/`）。
  出生 (1.2,-3.8) → 目標 (-0.9,3.0)，episode 1 在 2670 步到達。語意 AABB 由碰撞方塊產生（地板/其他全部是牆）。
- **畫面全黑的原因**：唯一可見的是 `ParticleField3DGaussianSplat`（新版 OpenUSD 的 splat schema），Isaac Sim 5.1
  的 log 沒有任何 splat 相關訊息，畫面也沒畫出來；碰撞層又設成隱形 → 畫面上幾乎沒東西。深度相機一樣看不到 splat →
  ViPlanner 等於沒看見任何東西（fear 一直 0.99），能到達目標是靠 aabbs 防撞。替代方案：`SHOW_PHYSICS=1` 改看碰撞方塊。
- `SHOW_PHYSICS=1` 重跑（碰撞方塊沒有材質 → 腳本在記憶體裡依群組上 displayColor）：fear 降到 ~0.1、速度 0.5~0.6，
  episode 1/2 分別 650/675 步到達（splat 模式要 2670 步）→ 之後這個場景用 SHOW_PHYSICS=1 跑。
- **splat 顯示出來了（2026-10-06）**：Isaac Sim 5.1 只支援 NuRec 格式（`omni_nurec_types`），用官方 3DGRUT `transcode`
  把 ParticleField 轉成 NuRec → `3DGUT/office_bounded_room_zup_nurec.usdz`（原檔保留），`open_scene_combine.py` 把
  OfficeSplat 的 payload 換成這個。轉檔工具：`isaac-sim-docker/home/tools/splat_to_nurec.py`（細節見 history.md）。
- 深度相機看不到 NuRec splat → 新增 `VIPLANNER_PROXY_DEPTH=1`（`viplanner_control.py::_get_depth` +
  `camera_semantics_lab.depth_from_aabbs`）：畫面顯示 splat，ViPlanner 深度用碰撞方塊光線求交算。預設關閉，其他場景不受影響；
  `run_combine.sh` 在 splat 模式預設開啟。實測 3/3 episode 到達（636/653/653 步，fear 0.05~0.2）。
  代價：幀率從 ~47 掉到 ~27 fps（raycast 在 CPU 上每次約 73ms），有需要可改成 GPU/torch。
- 起終點（用戶要求拉遠、再換一組、不要在桌子下）：現在 出生 (3.4,4.0) yaw -135° → 目標 (1.0,-3.5)，路徑約 11 m。
  之前用過 (1.2,-3.8)→(-0.9,3.0)、(-2.5,-3.4)→(3.4,3.8)。
- **桌子當實心**（用戶要求不要在桌子下）：`_build_aabbs` 把 `/World/PhysicsLayer/Table/*` 每張桌子合成一個從地板到桌面的
  WALL 方塊（語意＋proxy 深度都看成實心，物理碰撞不變）。實測 2 個 episode 軌跡都沒進到任何桌子 0.3m 內，ep1 2397 步到達。
- 小問題：DomeLight 貼圖路徑寫死 `./lab_alignment_v4/textures/color_0C0C0C.exr`（zip 內實際在 `3DGUT/textures/`），只影響環境光背景。


## 2026-10-14 — 10-13/14 的踩坑紀錄
- 串接腳本 `collect_then_train_stair_usd.sh`：container 還沒起來就掛上去會立刻誤判「收集結束」而去訓練（FileNotFoundError）；停收集前要先殺串接腳本，否則它會拿不完整資料訓練。
- 在同一行指令裡用 `pkill -f`/`pgrep -f` 找某腳本名，會比對到自己那行 shell 而把自己殺掉（exit 144）；把邏輯寫進獨立腳本、用 PID 殺。
- growin 開不起來：腿部碰撞網格 6~10 萬面，PhysX 在 timeline.play() 後 cooking 卡死。用 scipy ConvexHull 事先算 `*_hull.STL`，URDF 副本的 collision 指過去再轉 USD（跟 leo 機身同一招）。
- Isaac Gym 依名稱排序同層關節 → policy 的關節順序固定是 FL, FR, RL, RR，跟 URDF 內順序無關。
- 關掉 container 後馬上重開的啟動崩潰又出現一次（10-14，停掉後約 10 秒重開，當在 Hydra `HdxTaskController` 建立時），重開一次就正常。

## 2026-10-14 — GUIDANCE=perception 下樓除錯紀錄（stair_perception.py 每條規則的由來）
- 相機看不到腳邊台階：在樓梯上時可見的最低樓梯點常在腳上方 0.5~0.7 m → REACH_FROM_FEET 0.45 → 1.0。
- 爬到頂前 3 階就切成「同一層」：目標點浮在地板上 0.35 m → 加「機身水平一段時間」才切換（狗斜切撞中間牆、腳卡住）。
- 機身一水平就原地轉找下一段 → 後腳還在台階上就轉而卡住 → 不在台階上原地轉（blind 直走）、改用「水平後走出 0.9 m」判斷走完（時間判斷在下樓快速時會衝出 2.5 m）。
- 平台上一直水平 → 走向下一段途中一轉身就丟掉偵測 → 水平規則只在「已經上過這段樓梯」後才生效（on_flight）。
- 撞牆時機身仰起被當成「還在台階上」直走 → 只算順方向的傾斜（下樓低頭、上樓抬頭）。
- 坡度 0.25 會收進遠處半看見的樓梯（0.3~0.4）把狗帶走 → MIN_SLOPE 0.45。
- 側/後相機在樓梯上就看到下一段 → 中途改目標、在台階上掉頭 → 還在這段的台階上時忽略不同方向的偵測。
- 全速下樓一次掉 3~4 階、前傾 35° 步態卡死 → 下樓限速 0.3 m/s。
- 1F–2F 平台：剛下來那段和下一段同向相鄰 → 走回頭路 → 記住走過的樓梯（方向 + 橫向位置 + 高度範圍；高度必要，因為折返樓梯每隔一段同向疊在正上方）；連通判斷高度差 0.45 → 0.25 避免兩段樓梯被併成一段。
- 「走完」只在看不到樓梯時檢查 → 還看得到最後幾階就一直往前撞牆 → 先檢查走完再收偵測。
- 結論：逐幀判斷 + 一堆規則在平台這種多段樓梯同時可見的地方很脆弱；下一步建議改成持久的樓梯地圖。

## 2026-10-14 — 樓梯地圖上樓修正、腿部里程計重寫

### 上樓時一直往下走（stair_map.py）
- 原因：折返梯兩段在平台相接，某幀兩段的點被分成同一組，擬合出歪掉的斜面（方向 (-0.3,-0.9)），最低點被拉到 1.7 m（平台約 2.4 m）。
  沿這條歪中線走時實際踩在剛爬完的第一段上 → 一路往下。
- 修正：`_fit_flight` 內點比例 <60% 丟掉（MIN_INLIER_FRAC）；`_match` 加平面高度比對（存 `z_c`，平面 z = slope*s + z_c）；
  walk 階段腳高往反方向超過 0.3 m（WRONG_WAY_DROP）就把該段標成走過、換一段。
- 接著發現：2F→3F 那段被拆成兩段（中心線差 1.5 m，一條在牆裡）→ `_merge()` 合併同向、同平面、側向相鄰的兩段（正在 walk 的那段不合併，否則雜片把終點拉遠、永遠走不完）。
- 再發現：第二段最低點仍被雜點拉低，與腳高差 0.7 m > 0.6 容許 → 平台上找 1600 步。改成入口 = 平面上與「選定時的腳高」等高處（`frame(..., entry_z)`），候選要求再往上/下 ≥1.5 m（MIN_RISE）。
- 再發現：狗在第一階偏中線 0.9 m 貼隔牆卡住 → 開始 walk 要離中線 0.4 m 內（LINE_TOL）；入口附近 50 次沒前進就退回 approach 重新對正（WALK_STALL_TICKS）。
- 結果：上樓 3/3 到 3F（old_logs/launch_growin_up_run5_3of3.log）。離線驗證腳本 scratchpad/map_test.py（用 growin_rgb_test 錄影）。

### 腿部里程計
- 舊的 `go2_foot_positions_body_frame` 用 Go2 尺寸與軸向，且用機身 z 而非重力方向 → growin 上真爬 +8.6 m 估成 −10.6 m。
- 新 `leg_odometry.py`：URDF 讀關節鏈（growin 大腿 0.35、小腿 0.30，各腳軸向正負不同）；腳相對機身高度 h = -(p·g_body)，g_body 來自 IMU。
  用真值驗證 h 與模擬世界座標相符（誤差 5e-8 m）→ 幾何正確，誤差全來自「哪隻腳算支撐」。
- 接觸來源比較（錄檔 up1_ep1，整趟真爬 +8.60 m，積分支撐腳的 Δh）：
  模擬 ContactSensor −21.3 m（12% 時間四腳全 0，且起腳時仍報接觸）；PD 指令力矩算腳力 >60 N −4.7、>150 N −1.46、力加權(>100) −1.40；
  「最低兩腳」−11.3；加「腳不在上升」條件反而高估 +2~4 m。誤差集中在樓梯（−1.64 m / 8.5 m = 19%），平地 +0.28 m。
  原因：樓梯上推蹬腳在受力時已經上升。模擬回報的量測力矩（get_measured_joint_efforts）總和平均 588 N 較合理但平地就漂 +1.5 m/600 步。
- IMU(真實加速度+雜訊)+腿速度的垂直卡爾曼濾波初版（scratchpad/legodom_kf.py）多數發散，腿速度量測雜訊設太小、門檻待調。

### 腿部里程計（10-15 續）— 濾波器、500 Hz 物理、出生高度
- 用戶選「IMU + 腿的濾波器」（要部署實機）。過程中發現的根因，依序：
  1. 我 10-14 說「FK 與真值誤差 5e-8」是自己跟自己比（兩邊都用 FK），不算驗證。後來錄模擬腳 prim 世界座標（XFormPrim）比對：四腳相對位置誤差 0，FK 才真正確認正確。
  2. 「腳一直滑」：腳是半徑 ~6 cm 的球，站立時小腿轉動讓球心水平移動 ~0.18 m/s（滾動，不是打滑）；高度只看垂直分量。
  3. 物理只有 60 Hz（Kit 預設，每控制步一次物理步；步態訓練是 dt 0.002 × decimation 10）。新增 `PHYSICS_HZ`（PhysxSceneAPI.timeStepsPerSecond）。
  4. 500 Hz 一開始就翻倒：growin 出生 prim 高 0.55 在零位姿（腿伸直）時腳插進地板 ~10 cm，被彈到 0.87 m。改用通用探測高度。
- 用真值當「理想接觸判斷」的上限：3.1 m 爬升誤差 −0.09 m → 方法可行，瓶頸在接觸判斷。量測力矩 >200 N：precision 97%、recall 89%。
- 最終：垂直 2 狀態 KF（高度、速度），IMU 加速度預測，踩地腳的 −Δh/dt 取中位數當速度量測，3σ 門檻；加速度加 0.5 m/s² 雜訊 + 0.1 偏差仍 <0.15 m。
  60 Hz 錄檔同算法誤差 5~6 m（力矩不準）→ 必須 500 Hz。
- 線上 IMU 加速度先用 articulation 線速度差分，平台上漂 −0.5 m；改用機身高度二次差分（與離線一致）後閉迴路爬 9 m 誤差 −0.34 m，到 3F。

### 10-15 樓梯地圖：在平台一直撞牆
- 第 2 個平台上 approach 第 4 段 600+ 步，前方淨空 0.22 m。原因：該段中線（across）0.9→0.3→1.0 跳動，偏到 x=0.3 時對正點落在平台角落貼牆。
  從平台斜看常只看到樓梯寬度的一部分，中心偏一側，但每次觀測都以 SMOOTH=0.3 拉中線。
- 修正 `_integrate`：權重 = SMOOTH × min(1, 觀測半寬/地圖半寬)²，窄（不完整）的觀測幾乎不動中線。
- 結果（M2F + 500 Hz + HEIGHT=odom）：第 1 趟 4244 步到 3F，平台上沒有再長時間撞牆。
- 同時新增 `/go2/semantic_truth`（M2F=1 時發完美語意給 rviz 對照；ViPlanner 仍吃 M2F），rviz 設定加 SemanticTruth 顯示；M2F=0 時額外相機改用完美語意。

### 10-15 下樓走回頭路 → 上下樓都不走回頭（stair_map + 腿部里程計）
- 走回頭原因：腿部里程計下樓一段就 +1.07 m（剛落地仍在下沉的腳被當靜止；共用 3σ 門檻把正確量測也擋掉），
  加上地圖點用真實相機高度、腳高用里程計 → 一個 4 次觀測的碎片被當成下一段，對正點在剛下來的樓梯上 → 爬回去。
- 修正：
  1. stair_map.update()：IMU 俯仰角往反方向 >15° 連續 8 次 → 丟掉目標（標 walked）、往機身後方走（state "back"）。不依賴高度。
  2. leg_odometry：逐腳判斷「用 IMU 預測的機身速度 + 腳相對速度 ≈ 0（<0.2 m/s）」才算靜止；有受力腳但連續 15 次都不靜止 → 直接採用（避免發散）。
     5 份 500 Hz 錄檔最壞誤差 ~0.58 m（上樓系統性少 ~6%，可能是球形腳在階緣滾動）；參數幾乎不影響。
  3. HEIGHT=odom 時地圖點高度加上里程計誤差（模擬實機：點和腳高同一座標）。
  4. 下樓候選只要求往下 ≥0.6 m（MIN_DROP；從上往下斜看只看得到前幾階，原 1.5 m 讓 2F 找不到下一段、走出場景）。
  5. 同層門檻 = 0.8 + 0.10 × 已走垂直距離（爬 9 m 後里程計仍少 0.88 m，曾在 3F 繼續找樓梯走出場景邊緣）。
- 結果（M2F + 500 Hz + HEIGHT=odom）：下樓 4887 / 5049 步到 1F；上樓 4101 步到 3F；都沒有走回頭。

## 2026-10-21 — growin 在 L/U 型場景啟動卡死：非同步渲染在 PLAY 事件裡切換
症狀：`timeline.play()` 後第一次 app update 永不返回，kit 主執行緒 100% CPU（使用者空間），其餘執行緒全在 futex/sleep。
growin + 用 UsdGeom.Cube 搭的場景（L 型連 3/3、U 型約一半）會中；go2 同場景、growin 在三樓 Stair.usdc 場景都沒中。
查法：主機 ptrace_scope=1、無 sudo、perf_event_paranoid=4，只能在容器裡看。`run_stair_usd.sh` 加 `DEBUG_PTRACE=1`（`--cap-add=SYS_PTRACE`），
py-spy（pip download 的 wheel 拆出 binary，`docker cp` 進去）要用 `docker exec -u 0` 跑（容器以 uid 1000 執行時 capability 不生效），
`py-spy dump --native --pid 1`。主執行緒堆疊：timeline 事件 → `isaacsim.core.throttling/extension.py:117 on_stop_play`
（`_settings.set("/app/asyncRendering", False)`）→ carb.dictionary → libomni.usd 內反覆 lock/unlock。
`isaacsim.exp.full.kit` 設 `exts."isaacsim.core.throttling".enable_async = true`：啟動時開非同步渲染，PLAY 時關、STOP 後再開。
修法（`viplanner_control.run_walk`，play 之前）：`enable_async=False`、`/app/asyncRendering=False`、`asyncRenderingLowLatency=False`，再跑 2 次 app update。
PLAY 事件因此不再切換。為什麼只有 growin + 方塊場景會中，未查明（推測與渲染時序有關）。

## 2026-10-28 — 備份/版本控制；aabbs 在實機的替代方向討論
- **備份方式**：專案 104 GB，其中 103 GB 是 `training_data/*/depth`（收集的深度圖）。用戶選「程式碼＋模型」→
  `~/Desktop/viplanner2_backups/viplanner2_2026-10-28.tar.gz`（3.3 GB）。同時 `git init`，commit `495db46` + tag `v2026-10-28`，
  `.gitignore` 排除 training_data 大型資料夾、模型權重、USD 場景、mesh、壓縮檔。
- **aabbs 的兩種用途**：A. 產生 ViPlanner 語意圖（`viplanner_control.py:1878`）——已有 GEO_V2 / Mask2Former 替代，SAM3 也可候選；
  B. 控制迴圈導引/防撞/樓梯分群/是否在樓梯上（`:997`、`:1073`、`:1219`、`:2010` 等）——需要世界座標 3D 資訊，2D 遮罩模型單獨無法取代。
- **用戶目標**：狗靠「視覺語意」自主導航。討論結論（待用戶確認）：
  - `geometric_semantic_v2` 的語意來自深度，嚴格說不算視覺語意；語意應來自 RGB（SAM3/M2F），深度只提供距離——RGB-D 仍屬視覺語意導航，且 ViPlanner 本身就吃深度。
  - 控制迴圈裡的場景專屬規則（Stair A 中線、封鎖、挑下一階）與「網路自主決策」的目標相衝突；方向是逐步拿掉，改靠：
    ① cost map 把空洞/落差標高 cost（`build_costmap.py`），② 語意加邊緣/欄杆，③ HIMLoco 處理腳下，④ 保留通用安全層（落差偵測），
    ⑤ 長期可考慮自監督可通行性（如 Wild Visual Navigation）。
  - 窄牆：TrajCost 已用 `robot_width`（go2 0.28 / leo 0.54）算路徑 cost，網路能學，但前提是訓練資料有窄通道且相機看得到。

## 2026-10-28 — 加入 WVN（Wild Visual Navigation）：只當規劃後的安全層
- 用戶選 B 方案：ViPlanner 照舊（RGB 語意 + 深度），WVN 的可通行圖投影成以狗為中心的 2.5D 局部地圖，
  用來檢查 ViPlanner 輸出的 `traj_cam`（`viplanner_control.py:2649` 之後），穿過低可通行格子 → 減速/停/重規劃；
  目標是取代查 aabbs 的牆壁排斥（`:997`）、卡住偵測（`:2199`）。落差/樓梯井仍靠深度幾何偵測（WVN 學不到踩空）。
- **明確不做**：把 WVN 結果疊進 ViPlanner 的語意圖（規劃前改輸入）——用戶否決。
- WVN 跑在獨立程序/conda 環境，經 ROS2 與控制迴圈溝通（新 topic 屆時需用戶確認）。官方套件 vs 精簡重寫：待用戶決定。
- 順序：①錄資料（`VIPLANNER_SAVE_WVN=1`）→ ②離線跑 WVN → ③離線重播安全層 → ④線上接入。

## 2026-10-28 — WVN 精簡重寫與第一次離線結果
- 用戶選精簡重寫（不裝官方 ROS1 套件）。`training_data/tools/wvn_offline.py`：DINOv2 ViT-S/14（原版 DINO ViT-S/8）+ SLIC 200 塊，
  腳印監督（未來 8 s 的四腳 + 兩兩中點，各用自己的高度，深度比對排除被擋住的點），速度追蹤分數 exp(-e²/2·0.25²)，
  因果式線上學習（一幀 8 s 後才拿來訓練），MLP 可通行頭 + 只用走過的超像素訓練的重建頭，final = trav × conf。
- **踩過的坑**：①錄製沒存腳位置（`_foot_view` 只在 LEGODOM_DUMP 開）→ 重錄。②腳印原本用單一地面高度的矩形，在樓梯上前緣會插進下一階、
  被判成遮擋 → 改用每隻腳自己的高度。③監看程式 `tail -n +1 -F` 讀到上一次的 log，誤觸發 docker stop（當時新 container 尚未啟動，沒影響）；
  重跑同一個 log 檔時要用 `tail -n 0 -F`。
- **結果解讀**：成功趟次沒有「走不好」的樣本，可通行頭學不出區分（牆也 0.77）；有用的是信心值——沒走過、長得不像走過的地方 → 低信心。
  牆/欄杆被正確壓到 ~0.02–0.05；樓梯 0.45、地板 0.30 偏低（多數腳印在樓梯上；平台/3F 地板外觀不同）。AUROC ~0.9，但 0.5 門檻太高，
  門檻約 0.02 時平衡準確率 0.86（ep2/3）。ep1 前約 100 幀沒有標籤（冷啟動 + 8 s 延遲）。
- 未驗證：樓梯井/落差（aabbs 語意沒標空洞）、換場景的泛化（三趟同一場景）。

## 2026-10-28 — U 型無欄杆樓梯：防摔測試 + WVN 失效
- 用戶要求用 U 型場景（`SCENE=ushape`，`DISABLE_STAIR_SIDE_WALLS=True`，無欄杆）測「會不會掉下去」，選 A+B：
  新增 `VIPLANNER_NO_EDGE_GUARD=1` 只關虛擬邊緣牆（`viplanner_control.py` 的 `_NO_EDGE_GUARD`），其餘照舊。
- leo 在 U 型出生點 (6,4) 腳陷到 z=-0.25（地板頂 0、厚 0.2），機身卡 0.3 m 原地轉；推測是靠角落兩面邊界牆、PhysX 往下推出，未驗證。改用 growin（用戶選）。
- growin 3 趟全失敗：兩趟從第一段樓梯 +y 側掉下（掉下時常是四腳著地，FELL OVER 不會觸發，要等翻倒）；一趟卡在第一段樓梯頂。
  **結論：防摔目前完全靠 aabbs 虛擬邊緣牆**，拿掉 aabbs 前必須有替代（深度落差偵測）。
- WVN（精簡版）在這個場景失效：U 型場景是單色方塊、幾乎無紋理，當前幀每個超像素的重建誤差都是走過區域平均的 10–30 倍 → 信心值全 0。
  加標準差下限沒用，所以不是標準差塌縮；可能是 DINOv2 特徵在無紋理場景隨視角/位置變化大、自編碼器過擬合 buffer（未驗證）。
  更根本的問題：落差 vs 同層可走 AUROC < 0.5——樓梯下方的 1F 地板跟走過的地板長得一樣，外觀式方法本來就看不出落差。

## 2026-11-03 — 退回沒有 WVN 的版本（用戶決定）
- 起因：WVN 精簡版在 U 型無紋理場景失效，且外觀式方法本質上看不出落差（見上段）。用戶要求回到沒有 WVN 的版本。
- 做法：建分支 `wvn-trial` 保留 WVN 全部程式（f2a5a3d / 58eee37 / 45d03bc），master 上把 `viplanner_control.py` 還原成 `v2026-10-28`、刪 `wvn_offline.py`；
  notes 保留 WVN 的紀錄。`run_stair_usd.sh`（repo 外）還原，WVN 版另存 `run_stair_usd.sh.wvn`。`NO_EDGE_GUARD` 開關也一併退掉（要防摔測試可從 wvn-trial 撿回）。

## 2026-11-03 — 通行政策表 + Mask2Former 改走 ROS2（用戶設計）
- 用戶要求 Mask2Former 與 ViPlanner 之間完全用 ROS2 topic、中間加動態通行政策表（不能走的類別塗黑 = ViPlanner 的 "static"，OBSTACLE_LOSS）。
- 傳類別 ID（mono8，VIPLANNER_SEM_META 索引）而非彩色圖（用戶指定）；ViPlanner 端再轉顏色。
- 環境限制：主機只有 ROS2 foxy（Python 3.8），RTX 5090 的 torch≥2.7 不支援 3.8，mask2former_env（3.10）載不了 foxy rclpy
  → 用戶選「保留 mask2former_env + 獨立 ROS2 橋接程序」：模型在 m2f_worker.py，foxy 的 m2f_ros_bridge.py 用本機 TCP 跟它要結果。
- `/viplanner/waypoints` 用 nav_msgs/Path 不做自訂訊息（容器內不方便 colcon build）。模擬裡 ViPlanner/控制器仍在同一程序，
  深度直接用、`/camera/depth` 只是發布；每次 replan 用 header stamp 同步等語意圖（跟原本 HTTP 一樣阻塞，結果可重現）。
- 政策 subscriber 用 volatile QoS（transient_local 會跟 volatile 的 publisher 不相容）；`ros2 topic pub --once` 可能在 discovery 前就送出而遺失，用 `-t 3`。
- 先前擔心的 CycloneDDS 65500B 訊息上限：實測 960×600 rgb8（1.7 MB）在 foxy↔humble 間正常傳輸。

## 2026-11-04 — 上實機路線：RGB-D + elevation_mapping_cupy + OpenVINS（用戶決定）
- 討論過程：WVN 無法取代 aabbs（只能補牆壁排斥/卡住偵測，看不出落差、無紋理場景失效）；純 RGB 方案（單眼深度、雙目、語意擴充、teacher–student）
  實機成熟度較低 → 用戶選「路線一」：深度相機 + 局部高度圖 + VIO，語意仍用 Mask2Former + 通行政策表。
- 用戶選擇：①高度圖用 elevation_mapping_cupy（不自寫）；②高度圖與 VIO 一起換（不分階段）；③VIO 單目（不加第二顆相機）；
  ④U 型場景加紋理但做成開關；⑤實機型號/感測器/運算平台未定。
- 事實：elevation_mapping_cupy 維護中的是 `ros2` 分支（2026-10 最新），只標 ROS 2 Jazzy + CUDA 12；`main` 是 ROS 1 舊版。
  主機 foxy、Isaac 容器 humble 都不能跑 → 新增 Jazzy 容器（上游 Dockerfile.x64 基底 cuda 12.6，RTX 5090 需改 12.8）。
  OpenVINS 吃 IMU + 灰階影像，不用深度。
- aabbs 仍在用的地方（要被取代）：牆壁排斥 `wall_boxes_xy`、樓梯邊緣虛擬牆、卡住偵測、hybrid/full 的樓梯子目標與中心線、機身 x/y/yaw 真值。
  已有的非 aabbs 元件：`stair_map.py`（GUIDANCE=perception）、`leg_odometry.py`（只有垂直高度）。
- 風險：IMU 需 ≥200 Hz 模擬時間取樣（現在一控制步發一次，可能要 PHYSICS_HZ=500）；單目 VIO 在無紋理 U 型場景可能追不到特徵。
- 備份：tag `v2026-11-04`、`~/Desktop/viplanner2_backups/viplanner2_code_2026-11-04.bundle`、`isaac-sim-docker_2026-11-04.tar.gz`。

## 2026-11-04 — 路線一實作與除錯（nav_stack + nav_ros_io）
- 映像 `viplanner-nav:jazzy`：cupy 須 <14（14 版拉 numpy 2，Jazzy 的 cv_bridge/ros2_numpy 是 numpy 1.26）；torch 只能從 cu128 索引裝
  （加 PyPI 當 extra index 時 pip 選了 CUDA 13 版，驅動 570 只到 12.8）；elevation_mapping_cupy 的 traversability filter 一定要 torch；
  OpenVINS 在 Jazzy 要把 image_transport / tf2_geometry_msgs / cv_bridge 的 `.h` 改 `.hpp`；Dockerfile 裡 `colcon ... | tail` 會吃掉錯誤碼。
- OpenVINS 設定檔第一行必須是 `%YAML:1.0`（前面加註解會 "Input file is invalid"）。
- IMU：500 Hz 物理步的速度差分取「瞬間值」每兩步發一次 → 腳著地衝擊 aliasing，VIO 在狗靜止時算出走了 8 m。改發兩次訊息間的平均（Δv/Δt）。
- 靜態初始化需要「靜止一段 → 起步衝擊」：狗一開始就原地轉 → 在轉動中初始化、重力估錯（z 以 ~2g 掉）。改成 VIO 未啟動前「站 3 s、原地轉 1 s」循環
  （原本往前走 1 s，但 U 型出生點面向透明外牆，看出去沒特徵、又一直撞那面牆）。`NAV_HOLD_STEPS` / `NAV_WAIT_MAX_STEPS`。
- ZUPT `zupt_chi2_multipler: 0` = 只看影像位移 → 沒特徵時位移 0，走路中被鎖成靜止（誤差每 2 s 多 1.2 m = 步行速度）。改為 IMU 卡方 + 位移都要過。
- 影像時間：OpenVINS 線上校正把相機-IMU 時間差估在 -0.018~-0.021 s → 畫面是「兩個控制步前」擺放相機時的位姿（原以為一步），已改 `set_camera_time`。
- 深度 640×360 float（920 KB）用 best-effort 訂閱完全收不到（CycloneDDS 掉一個片段就丟整個樣本；`ros2 topic hz` 用 reliable 收得到）→
  自寫 `depth_to_points.py`（reliable、每 4 像素取 1）取代 depth_image_proc。灰階 230 KB best-effort 正常。
- 主機 CycloneDDS 參與者上限（約 10）：容器 6 個程序 + Isaac + M2F 兩個 + ros2 CLI 超過 → 重啟的 OpenVINS 建不了 node（exit 250）。
  合併成 `nav_bridge.py` 一個程序（同一 context 共用一個參與者）；跑的時候少開 ros2 CLI。共用的 cyclonedds.xml 沒改。
- 模擬瞬移重置（下一趟）會讓 VIO 發散 → OvSupervisor 估計速度 >3 m/s 就重啟並清高度圖；模擬端 `reset_vio()` 丟掉舊 session；
  掉出場景/翻倒判斷改用模擬真值（是評估不是機器人決策）。
- U 型外牆透明（用戶 11-03 要求）但有碰撞：相機看不到 → 高度圖、Mask2Former 都偵測不到；aabbs 有。

## 2026-11-04 封存（progress.md 10-13 ~ 10-22 原文）
### 2026-10-13 — 幽靈狗測試找到搖晃主因、目標點只留 3F、換成 leo
- **幽靈狗模式**（`GHOST=1`，`run_walk` 內）：ViPlanner + 導引照常算出 vx/wz，但機身用運動學直接移動、不經步態；
  每 episode 的路線與每次規劃存到 `training_data/ghost_logs/<name>/`，`tools/run_ghost_test.sh <name> [N]` 一鍵跑完並畫圖
  （`tools/plot_ghost_paths.py`）。`GHOST_HEIGHT` 可調飄浮高度。
- **搖晃主因 = 卡住偵測誤判**（不是步態、不是 ViPlanner）：原本只看「200 步內有沒有更靠近 planning_goal」，爬樓梯時目標是
  「下一階」會跟著往前移 → 每 200 步誤判一次 → 強制最大轉速反向轉 80 步。改成還要「實際位移（含高度）< 0.15 m」。
  幽靈狗前後：總轉向 3310° → 656°、步數 6101 → 3642、卡住觸發 54 → 0。
- **在 Stair.usdc，`seeking_stairs` 100% 為 True → 轉向完全由導引的 planning_goal 決定，ViPlanner 的路徑只被畫出來、
  只有 fear 影響速度**。所以換模型（v3/v5/v6/v7）在此場景幾乎不改變走法；要評估 ViPlanner 本身需另加「轉向聽 ViPlanner」開關（未做）。
- **目標點只留 3F**（用戶要求；`VIA_WAYPOINTS=1` 可加回中繼點）。配合修正：爬完一段樓梯改朝「頂階再往前 0.8 m」走
  （原本朝最終目標 XY，目標在身後時會在樓梯頂掉頭繞圈）。
- **換成 leo**（用戶提供 `viplanner2/1013/`：`leo/urdf/leo_description.urdf`、`policy_3800.pt`、`env_config.json`）：
  `ROBOT=leo`（`run_stair_usd.sh` 預設）/ `go2`。USD 由 `tools/urdf_to_usd.py` 轉到 `isaac-sim-docker/home/robots/leo/`。
  規格：關節順序同 Go2；站姿 (0,±0.6,∓1.3)/(0,±0.7,∓1.3)；KP 970、KD 26.2162；動作比例髖 0.125 其餘 0.25；站高 0.58 m。
  導引邏輯的高度判斷一律換算回 0.30 m 基準（`ROBOT_LOGIC_Z_OFFSET`）。相機（用戶提供實機規格）：位置 (0.51,0,-0.08)、水平朝前不下傾、**直式** 寬 600×高 960、FOV 水平 78°×垂直 105°、
  範圍 0.2~20 m；跟拍鏡頭 2.0/1.05 m。實跑 1 episode：2610 步到 3F、0 次卡住（橫式 960×600/105° 那版也跑過 1 次：2715 步到 3F）。
  注意：模型輸入固定 640×360 橫式，直式影像會被壓扁；既有模型（v3/v7）都是 87°、下傾 8.6°、橫式資料訓練的。
  第一次完整測試（真步態、v3、標準答案語意、只有 3F 目標）：3474 步到 3F、0 次卡住。
- 之後一律用**標準答案語意**（用戶決定，不開 GEO_V2）。`MODEL_NAME=<models 下資料夾>` 可換 ViPlanner 模型。
- v7（`stair_usd_geo_v7`，深度語意、50 ep、從 v3）已訓練完：best val 17.36 @ epoch 28。

- **rviz 即時路線圖 + 深度圖**（10-13 新增、已實測 rviz 端收得到）：
  `/go2/depth_view`（灰階深度，近亮遠暗、無效全黑）、`/go2/route`（Marker：走過路線依高度上色、ViPlanner 路徑依 fear 黃→紅、
  planning_goal、起點、目標、牆/樓梯外框）。rviz 設定另存 `isaac-sim-docker/go2_route.rviz`（俯視），舊的 `go2_pointcloud.rviz` 沒動。
  實測 432 KB 的影像訊息在本機收得到，`make_image_msg` 註解說的 65500B 上限不是硬限制。

### 2026-10-13（下午）— 新增第三隻狗 growin
- 用戶把 leo 的權重與 json 搬到 `1013/leo/`（程式路徑已跟著改），新增 `1013/growin_description/`（URDF、`weight/policy_1001_111828_8940.pt`、`env_config.json`）。
- `ROBOT=growin ./run_stair_usd.sh`。USD 在 `isaac-sim-docker/home/robots/growin/`；腿部碰撞網格（6~10 萬面，物理啟動卡死）換成事先算的凸包 `*_hull.STL`，
  機身碰撞 URDF 本來就是方塊。原始 `1013/` 檔案沒動。
- 設定：KP 1100、KD 25、動作比例髖 0.125 其餘 0.25、站姿 thigh ∓0.6（前）/∓0.7（後）calf -1.3、出生高 0.55、站高 0.53。
  相機取自 `xacro/cameras_real.xacro` 的 cam_front：(0.495,0,0.105)、水平、640×360、87°；xacro 的量測範圍 0.52~6.0 m **尚未套用**（仍用 0.2 m 近端），待用戶決定。

### 2026-10-14 — 實機路線定案：Mask2Former 語意 + 腿部里程計估高度，狗用 growin
- 用戶決定：語意改用 **Mask2Former**（不用深度語意）；高度用**腿部里程計累計**（出發 0，跟目標高度直接比，差距大就找樓梯）；狗用 **growin**。
- 環境：conda `mask2former_env`（py3.10、torch 2.7 cu128、HF transformers；不裝 mmdet）。模擬新增 `SAVE_RGB=1`（配 `COLLECT=1`）存 `rgb/N.png`。
- 測試腳本 `training_data/tools/m2f_test.py`（類別對照用 `viplanner_core/viplanner/config/coco_sem_meta.py`）。資料 `training_data/growin_rgb_test/`（617 張，取 155 張）：
  | COCO panoptic 現成權重 | 樓梯認成樓梯 | 地板認成可走 | 牆認成障礙 | 有樓梯的 63 張中找到 | 速度 (5090, 640×360) |
  |---|---|---|---|---|---|
  | swin-tiny | 68% | 49% | 89% | 39 | 21 ms |
  | swin-large | 87% | 59% | 92% | 56 | 34 ms |
  弱點：地板常被認成牆或沒類別、欄杆 20~26% 被認成樓梯、貼很近的台階有破洞。對照圖在 `growin_rgb_test/m2f_*/`。
- **已接進控制迴圈**：主機先開 `conda run -n mask2former_env python training_data/tools/m2f_server.py`（127.0.0.1:8765，swin-large，log 在 `training_data/logs/m2f_server.log`），
  再 `ROBOT=growin M2F=1 ./run_stair_usd.sh`。只換掉 ViPlanner 看到的語意（及 `/go2/semantic_view`、收集存檔）；導引/防撞仍查 aabbs。來回 34 ms，失敗時該幀退回標準答案語意。
  換地板顏色實驗（離線改像素）：地板 59% → 65~67%，主因是視角（爬樓梯時地板只剩畫面底部窄條），不是顏色。
- **`GUIDANCE=perception`（10-14）**：樓梯子目標改由 `isaac_sim_bridge/stair_perception.py` 算（Mask2Former 樓梯像素 + 深度 → 斜面擬合得方向/坡度 → 入口、對正點、沿中線前進；
  看不到時沿記憶走、機身水平且走出 0.9 m 或前方 <1.1 m 才算走完；找不到時原地左轉）。高度差仍用模擬真值（腿部里程計未做）；防撞/邊緣/卡住偵測仍查 aabbs。
  - **上樓**（`ROBOT=growin M2F=1 GUIDANCE=perception`）：18 趟 16 趟到 3F（4486~6696 步），2 趟卡到上限。
  - **下樓**（`REVERSE=1`：3F 出發、1F 目標，`open_scene_stair_usd.py` 新增）：仍不穩，最好一次走完 3 段；卡在平台（相鄰同向樓梯混淆、走回頭路、找不到下一段）。
  - growin 另外 4 台相機（xacro：front_bottom/left_bottom/right_bottom 下傾 45°、rear 120°）已加，只用來找樓梯（`EXTRA_CAMS=0` 關），rviz `/go2/semantic_extra` 2×2 拼圖；幀率約 13 fps。
  - 下樓限速 0.3 m/s（全速時一次掉 3~4 階卡死）。除錯：`PERCEP_DUMP=<dir>` 存幀到 `training_data/<dir>/`。
- **樓梯地圖 `isaac_sim_bridge/stair_map.py`（10-14，取代 stair_perception.py）**：每幀樓梯點分組擬合斜面，累積成持久地圖（方向/中線/寬/高度/走過與否），挑下一段走。
  rviz 方塊已拿掉（用戶要求）。修正：混合兩段的觀測丟掉、合併前比對平面高度、走反方向高度降 0.3 m 就丟掉該段、同一段被拆兩半會合併、入口改用「平面與腳同高處」、入口卡住重新對正。
  **上樓 3/3 到 3F**（6536/4865/5272 步）。下樓（`REVERSE=1`）用地圖後曾走完 4 段到 1F，但一趟在 2F 跌倒（未查）。
- **腿部里程計（10-14~15）**：`isaac_sim_bridge/leg_odometry.py`：URDF 腿部運動學（已用模擬真實腳位置驗證，誤差 0）+ 關節力矩算腳受力（>200 N 算踩地）
  + **IMU 垂直加速度與腳速度的卡爾曼濾波**（中位數、3σ 門檻剔除）。`HEIGHT=odom` 導航改用估算高度。
  **必須 `PHYSICS_HZ=500`**（步態訓練是 500 Hz；預設 60 Hz 時力矩太粗，誤差 5~6 m）。
  **閉迴路結果（10-15）：只靠腿部里程計高度，上樓 4101 步到 3F、下樓 4887/5049 步到 1F，不再走回頭**（細節 history「上下樓都不走回頭」）。
  里程計上樓系統性少 ~6%（9 m 少 ~0.6 m），同層門檻隨垂直距離放寬（0.8 + 10%）。
  模擬裡的 IMU 加速度 = 機身高度二次差分（articulation 速度讀值會在平台漂 0.5 m，不用）。錄檔 `LEGODOM_DUMP=<名>`（training_data/legodom/，up2_* 為 60 Hz 舊資料可刪）。
- **growin 出生高度修正（10-15）**：`open_scene_stair_usd.py` 原本 growin 寫死 0.55 → 腳插進地板、被彈到 0.87 m 前傾（60 Hz 時前傾 15°，500 Hz 直接翻倒）。改用通用探測（腳離地 2 cm）。
- 尚未做：500 Hz 下導航成功率統計、下樓測試、樓梯地圖的 3D 點仍用真實相機位姿（實機要換成里程計位姿）、實機影像測試。

### 2026-10-16 — 步態改 50 Hz、U 型場景、只用前方相機下樓失敗
- **對照組（60 Hz 步態、500 Hz 物理、odom、4 台額外相機、下樓）100 趟：59 到 1F、27 超時、11 翻倒、3 掉出場景**（log 存 `training_data/logs/launch_growin_down_60hz_2026-10-16.log`）。
- **步態 50 Hz**：原本每次 Kit 更新跑一步 = 60 Hz（訓練是 50 Hz）。新增 `VIPLANNER_CONTROL_HZ`（`CONTROL_HZ=`，預設 50，0 = Kit 預設），
  做法同 `SimulationContext.set_simulation_dt(rendering_dt)`（loop runner manual step + time codes）。三樓場景實測每步 0.0200 s。步數類計時（REPLAN 8 步等）變長 60/50。
- **U 型場景**（`SCENE=ushape ./run_stair_usd.sh` → `open_scene_stairs.py`）：可選 ROBOT、出生改遠角 (6,4)、目標 2F 房間中心 (-8.05,0,3.35)、單位設公尺。
  growin 在這場景隨機卡在 timeline.play() 後第一次 app update（CPU 100%）→ 10-21 已找到原因並修好（見下段）。
- `stair_map.MIN_RISE` 1.5 → 1.0（U 型每段只升 1.5 m）。`EXTRA_CAMS=` 傳進容器。
- **三樓、60 Hz 物理、50 Hz 步態、只前方相機（EXTRA_CAMS=0）、真值高度、下樓：3 趟 0 到達**（摔下樓梯井 / 平台卡住 / 2F 找不到往 1F）。
  只用前方相機從上往下看樓梯點太少；另發現俯仰角守衛會把「在樓梯上轉身」誤判成走錯樓梯。log `launch_growin_down_60phys.log`。
- **同設定改上樓（REVERSE=0）：48 趟 44 到 3F**（中位 ~4280 步）。失敗：18（第 2 段頂端卡住）、38/45（第 1 段入口卡住，
  z 0.40~0.42 整趟不動，重新對正 20+ 次無效）、44（入口滑下 0.31 m 觸發 WRONG_WAY_DROP 把正確的第 1 段丟掉 → blind 數千步）。
  待用戶決定：脫困動作（後退再對正）、WRONG_WAY_DROP 只在爬升 >0.5 m 後生效或改為重新對正、物理 100 Hz 對照。第 4 趟在第 2 段頂端停滯 ~1800 步後脫困；
  第 18 趟同處卡住 3500 步（全速前進但不動），轉身後機頭朝下 52° 卡死到超時（物理卡住，非導航；疑 60 Hz 物理/50 Hz 步態不整除，未驗證）。log `launch_growin_up_60phys.log`。
- Mask2Former：HF `facebook/mask2former-swin-large-coco-panoptic` 快照 `85b5359…`，transformers 4.57.6 / torch 2.7.0+cu128 / FP32，輸入縮成 384×384。
  5090 一張 33 ms（推論 29.5 ms，與模擬共用 GPU 時量）。ViPlanner 規劃：模擬 6.25 次/秒、真實約 2.1 次/秒（模擬約真實 1/3 速）。

### 2026-10-21 — L 型場景接上啟動腳本；growin 啟動卡死找到原因並修好
- `SCENE=lshape ./run_stair_usd.sh` → `viplanner2/l_shaped_stair_scene_with_walls_viplanner.py`（加 `ROBOT=`、`MAX_STEPS=`）；新增 `STOP_ON_Z=`（→ `VIPLANNER_STOP_ON_Z_MATCH`）、
  `DEBUG_PTRACE=1`（加 `--cap-add=SYS_PTRACE`，py-spy 要 `docker exec -u 0`）。用 GUIDANCE=full（L 型坡度 0.33、每段 0.6 m，stair_map 門檻篩掉）、目標維持起點正上方 2F + STOP_ON_Z=1。
- **卡死原因**：full.kit 預設開非同步渲染，throttling 擴充在 PLAY 事件裡關它（`/app/asyncRendering=False`），主執行緒在 libomni.usd 裡空轉、渲染執行緒全睡。
  growin + 方塊搭的場景（L/U）會中，go2 不會；L 型 growin 連 3 次卡。修法：`run_walk` 在 play 前先關非同步渲染 + `enable_async=False`。修後 L 型 2/2、U 型 1/1 正常啟動。
- 新增 `SCENE=straight`（`straight_stair_scene_viplanner.py`，也加 `ROBOT=`/`MAX_STEPS=`，尚未實跑）。U 型目標改到 2F 離門口最遠角 (-10.4,-4.3,3.35)，約 7.9 m。

### 2026-10-22 — 筆記轉 Word
- `機器狗紀錄viplanner` → `機器狗紀錄viplanner.docx`（44 頁，含新章「關於腳步里程」），舊版留 `.docx.bak`。
  轉檔腳本在 session scratchpad `txt2docx.py`（python-docx；圖用 Noto CJK 畫成 PNG，► ◄ 字型沒有→改畫 ▶ ◀）。


## 2026-11-05 — 分割時間融合（m2f_temporal.py）的設計
- 為什麼不用單純 EMA：狗在動，同一像素前後幀看到不同東西，直接平均會拖影。改成先用 DIS 光流（CPU、半解析度 320×180）
  把上一幀的**融合後分數**（遞迴）warp 到當前幀再混合；對齊後灰階差 >30 的像素只用當前幀（遮擋/新進入畫面的東西不拖影）。
- 為什麼改用 semantic 分數而不是 panoptic：融合需要每類別的機率，panoptic 輸出是離散的段。semantic 分數來自同一次前向
  （class softmax × mask sigmoid），不多花推論時間；直接在 ViPlanner 類別空間（COCO 類別經 lut 加總）融合，argmax 就是 worker 要回傳的 ID。
  副作用：panoptic 的「沒標到 → static」不再出現（semantic 每個像素都有類別）。光 semantic 本身閃爍率就從 8.57% 降到 7.23%、mIoU 不降。
- 清晰度權重在模擬裡幾乎沒作用（渲染沒有動態模糊），實機才有意義。
- 重置：worker 收到的幀間隔 >1 s（episode 重置/暫停）或過半像素對不齊（瞬移）就丟掉歷史；新的 TCP 連線也重置。
- 閃爍率指標（m2f_compare）：前後幀真值相同的像素中，預測組別改變的比例 —— 排除了因移動造成的真值變化。

## 2026-11-06 — 參考 CARLAtoreal（github.com/Terbz98/CARLAtoreal）的 Mask2Former 用法
- 它的用法：HF `Mask2FormerImageProcessor.from_pretrained(..., do_resize=False)`，自己把影像縮到 1024×512（32 的倍數）再送；
  模型挑資料集對口的（Cityscapes-semantic 做駕駛標籤、Mapillary-Vistas-panoptic 拿 instance 邊界）；unknown(255) 要映射掉。
- 唯一能直接套到我們的：輸入解析度（我們的 COCO 處理器預設把 640×360 壓成 384×384 正方形）。`m2f_compare.py --sizes` 實測
  （Swin-L + 融合，結果 `training_data/m2f_inputsize_2026-11-06.txt`，模擬同時佔 GPU，時間偏高）：
  預設 384² mIoU 78.3/55.7%；640×352 79.4/55.1%（U 型樓梯 IoU 44→50 但可走地面 81→75）；960×544 77.6/54.8；1280×704 74.5/52.7，
  閃爍都變多、速度慢 1.3~4 倍。**不採用**：COCO 模型是在 384 附近微調/評估的，放大反而變差。

## 2026-11-06 — 用戶帶來的「CARLAtoreal 時間穩定」建議（FIR、前後向 flow 檢查、motion/texture gate、分類別強度）實測
- 全做進 `m2f_temporal.MotionCompensatedFusion`（選項，預設 = 11-05 版），`m2f_compare.py --variants` 一次只改一個變數比較；
  新指標 flip-flop（t-1==t+1!=t）、ghost、**fixed / broke**（用真值：融合把當前幀原始預測改對 / 改錯的像素比例）。
  結果 `training_data/m2f_stabilizer_2026-11-06.txt`、`m2f_stabilizer2_2026-11-06.txt`（U 型集）：
  | 版本 | 閃爍 | flip-flop | fixed / broke | 樓梯 IoU | mIoU |
  | 不融合 semantic | 7.23 | 2.16 | – | 46.5 | 56.4 |
  | iir（現行）| 4.25~4.33 | 0.86 | 2.03 / 2.15 | 44.1 | 55.7 |
  | fir | 5.22 | 1.01 | 1.29 / 1.54 | 47.3 | 56.4 |
  | +fb 1.5/4/8 px | 6.7/6.2/5.8 | 1.9/1.6/1.4 | 0.45 / 0.47（fb4）| ≈46.5 | ≈56.3 |
  | +motion8、+tex4 | ≈ 不融合 | | | | |
- 結論：**所有版本 fixed ≈ broke —— 光流融合只把錯誤「穩定住」，不會讓分割更準**。前後向檢查在模擬的無紋理表面幾乎全部不信任
  （幀距 ~7 cm，DIS 光流在白牆/地板上前後不一致），等於關掉融合；motion gate 同理（幀間位移常 > 8 px）。
- 分組閃爍（U 型、不融合）：樓梯 14%（佔 8% 畫面）、障礙 10.5%（34%）、可走 4.4%（58%）——貢獻最大的是障礙，沒有證據支持分類別強度，未做。
- 下一步候選（貼文第 6 點的延伸）：模擬有深度 + 相機位姿，用重投影取代光流（無紋理也準）；測試集也有 depth/ 和 camera_extrinsic.txt 可離線驗證。

## 2026-11-06 — 分割錯在哪（ViPlanner 類別層級混淆，`training_data/m2f_vip_confusion_2026-11-06.txt`）
- U 型集真值「樓梯」像素：stairs 51%、**wall 27% + building 13%（= 障礙，cost 2.0）**、floor 4%。→ 樓梯被當牆是持續性系統錯誤（融合修不了）。
  三樓樓梯間：stairs 86%、wall 10%。U 型（戶外、白背景、草地）明顯比室內差。
- 真值「可走」（含草地，真值沒有草地類別）：terrain 41%、floor 28%、sidewalk 12%、**furniture 11%（障礙）**、wall 3%。terrain cost 1.0、floor 0。
- 天空→sky/wall 都是 cost 2.0，對規劃沒差別。
- 分組 fixed/broke：**IIR 在樓梯上改壞 3.9% / 改好 1.9%**（樓梯 IoU 掉的來源）；**FIR 樓梯改好 2.0% / 改壞 1.2%** → FIR 對樓梯是淨正。
- 即時頻率更正：每 REPLAN_EVERY_N_STEPS=8 控制步（50 Hz）分割一次 = 6.25 Hz，0.6 m/s 時每幀 ~10 cm，比測試集（~7 cm）還大，
  不是 30 fps / 1.7 cm；所以光流門檻的結論在即時頻率下只會更不利。

## 2026-11-10 — Query 層平滑（MinVIS 式，`m2f_temporal.QuerySmoothing`）
- 動機：光流融合在模擬無紋理面不可靠、會拖影。改成在 Mask2Former 的 query 層做：每幀 200 個 decoder query 的 embedding
  （`transformer_decoder_last_hidden_state`）用 cosine 相似度 + 匈牙利配對到前一幀，相似度 ≥ sim 的才把類別機率做 EMA
  （`alpha·當前 + (1-alpha)·前一幀平滑後`），mask 一律用當幀的 → 沒有空間對齊，不會拖影。修得到「同一塊 mask 類別搖擺」，修不到「mask 邊界搖擺」。
- U 型測試集（Swin-L，423 張，`training_data/m2f_query_2026-11-10.txt`）：
  | 方法 | acc | mIoU | 樓梯 IoU | 閃爍 | flip-flop | fixed/broke |
  |---|---|---|---|---|---|---|
  | semantic（無平滑） | 78.4 | 56.4 | 46.5 | 7.23 | 2.16 | – |
  | 光流 FIR（11-06，即時在用） | 78.1 | 56.4 | 47.3 | 5.22 | 1.01 | 1.29/1.54，ghost 3.26 |
  | query a0.5 emb | 78.1 | 56.5 | 48.1 | 4.38 | 0.74 | 1.32/1.58 |
  | query a0.5 index（不配對，同編號） | 77.7 | 56.3 | 48.4 | 4.81 | 1.03 | 0.99/1.61 |
  | **query a0.5 emb+sim0.8** | 78.4 | **57.0** | **48.9** | 4.89 | 1.04 | 1.14/1.09 |
  | query a0.3 emb | 77.9 | 55.5 | 44.8 | 4.35 | 1.40 | 1.65/2.15 |
- 結論：閃爍降幅跟光流融合差不多或更好、沒有 ghost、mIoU/樓梯 IoU 小幅最好；但仍是 fixed≈broke，**持續認錯（樓梯→wall）一樣修不了**。
  延遲 +5~7 ms（匈牙利在 CPU）。emb 配對比 index 好 → embedding 配對有意義。worker 預設 sim=0.8。
- IMU 旋轉預對齊（光流融合前用 IMU 旋轉做 homography 預對齊）未做：需 `/imu/data`，NAV=1 才有（2026-11-06 記）。

## 2026-11-10 — Swin-L / Swin-S 並排即時比較
- 用戶要求：rviz 看狗視角 RGB 疊半透明（alpha 0.5）通行政策前 seg + 類別名，L、S 同時跑。平滑關掉（worker 不加 --temporal）。
- 架構：L 照舊（worker 8766 → `/segmentation/raw` → filter → ViPlanner）。S 另開 worker `--port 8767` + bridge
  `--out /segmentation/raw_s --name m2f_ros_bridge_s`（bridge 新增的可選參數，預設不變）。`seg_overlay_view.py`（主機 python3 + foxy）
  用 header stamp 配對 /camera/rgb 和兩路 seg，發 `/go2/seg_overlay_l/_s`。疊圖放在主機節點而不是 sim 裡，因為 sim 不知道 S 的結果；
  /go2/semantic_view 保留不動。Pillow 7（foxy python3）沒有 anchor="mm"，改用 textsize 自己置中。
- 第一張即時畫面（三樓樓梯）：L 把整片樓梯判成 sand，S 判成 wall/static，兩個都錯但錯法不同。
- 同日加真值疊圖：`viplanner_control.py` 的 `_m2f_segment_ros` 發 /camera/rgb 時，把 fallback（= M2F 替換前的真值 sem 彩色圖）
  轉成 ViPlanner ID（未知顏色 → static）發 `/segmentation/gt`，header 同 /camera/rgb；`seg_overlay_view.py` 第三路 → `/go2/seg_overlay_gt`。
  只在 M2F=ros 時有。改前備份在 scratchpad `viplanner_control.py.bak_20261110`。
- 同日改用 **Isaac Sim 內建語意相機** 當 rviz 真值（`ISAAC_SEM=1` → `VIPLANNER_ISAAC_SEM`）：Stair.usdc 原本沒有任何語意標籤，
  `open_scene_stair_usd.py` 的 `_label_semantics` 用 `isaacsim.core.utils.semantics.add_labels` 給每個 mesh 貼 ViPlanner 類別名
  （floor 11 / stairs 6（Flight1-4 + Nosing）/ fence 2（Balusters、RailFlanges）/ 其餘 196 個 = wall，分法同 AABB 但用網格形狀）。
  狗相機掛 `semantic_segmentation` annotator，`_isaac_semantic_ids()` 把 idToLabels 的 class 名稱轉 ViPlanner ID（沒標籤的機器人/背景 → static）。
  只影響 /segmentation/gt（看用）；ViPlanner、導引仍用 AABB 語意。U 型場景還沒貼標籤。備份：`open_scene_stair_usd.py.bak_20261110`、`run_stair_usd.sh.bak_20261110`。
- 同日改成比較平滑：port 8766 的 worker 換成 `--model swin-small --query-smooth`（→ /segmentation/raw → filter → ViPlanner，rviz 疊圖仍走
  /go2/seg_overlay_l，標題用 `seg_overlay_view.py --titles` 改成 "Swin-S + query smoothing"），8767 維持 Swin-S 原始，Swin-L 停掉。topic 名稱沒改。

## 2026-11-10 — Query 平滑 + 像素層（光流 FIR）平滑疊加（Swin-S）
- worker `--query-smooth --temporal --history fir`：先 query 平滑類別機率，再把組好的分數交給 MotionCompensatedFusion。
  `m2f_compare.py --modes query+temporal`（variant = "<像素>|<query>"）。結果 `training_data/m2f_query_pixel_2026-11-10.txt`：
  | Swin-S | U 型 mIoU | 閃爍 | flip-flop | ghost | fixed/broke | 三樓 mIoU | 閃爍 | fixed/broke |
  |---|---|---|---|---|---|---|---|---|
  | 不平滑 | 43.5 | 8.91 | 2.86 | – | – | 67.1 | 2.02 | – |
  | query | 42.0 | 6.09 | 1.78 | – | 0.97/2.35 | 66.8 | 1.79 | 0.31/0.30 |
  | 像素 FIR | 42.9 | 7.22 | 2.29 | 3.29 | 1.48/2.25 | 67.3 | 1.62 | 0.37/0.32 |
  | query+像素 | 41.7 | **4.81** | **1.01** | 4.80 | 1.91/3.63 | 67.3 | **1.47** | 0.60/0.49 |
- 疊加閃爍最低，但 U 型（戶外、Swin-S 本身準確率低）改壞 > 改好、mIoU 掉 1.8；三樓幾乎不影響準確率。Swin-S 上 query 平滑不像 Swin-L 那樣有正收益。
- 同日新增 `seg_live_accuracy.py`（只訂閱、不發 topic）：用 stamp 配對 /segmentation/raw、/segmentation/raw_s 和 /segmentation/gt，
  累計三組（stairs/walkable/obstacle，同 m2f_compare）混淆矩陣和每個真值類別被判成什麼；真值 static（機器人本體、背景）不計。
  第一次 50 幀：狗卡在三樓樓梯井欄杆旁（step ~20000、z 7.09），Swin-S 兩路都把 floor/stairs 判成 wall（floor→wall 96~100%），pixel acc 39%。
- 同日 L/S 不平滑並排（L 餵 ViPlanner）：episode 1~3 都到 3F（3369/4001/4696 步），episode 4 卡在 Flight4（2F→3F）中段欄杆旁
  (1.2~1.7, 1.6~1.7, z 8.2~8.3) 直到 max_steps=26000，episode 5 又卡在同一處（"physically wedged"，wz 打滿 -0.9）。
  那裡 L、S 都把整片樓梯判成 wall（真值 stairs）。累計 6600 幀：L pixel acc 45.6% / mIoU 30.3%（stairs → wall 41%、vehicle 21%），
  S 62.2% / 42.2%（stairs → stairs 51%、wall 38%）；但大半是卡住時同一個畫面，偏差大。
  另發現 Isaac 沒標籤的背景是 "BACKGROUND" → 轉成 ViPlanner 的 background 類，原本被算進分數；seg_live_accuracy.py 改成和 static 一起忽略。
- 同日真值改細分類（用戶：「類別怎麼有少」）：`open_scene_stair_usd.py` 的 `SEM_RULES` 依 mesh 名稱分
  static 63 / furniture 63 / wall 32 / door 22 / floor 11 / traffic_sign 10 / stairs 6 / pole 5 / fence 2 / ceiling 1。
  因為 static 變成真的類別（小物件），sim 端沒標籤的像素（機器人本體、天空）改成 background，seg_live_accuracy 只忽略 background，
  並加逐類別 IoU / class mIoU。舊統計存 `live_accuracy_2026-11-10_run1_stuck.txt`、`_run2_4class.txt`。

## 2026-11-11 — 隔夜統計、ViPlanner 改吃真值、第四格 Swin-S + 像素平滑
- 隔夜（11-10 晚 ~ 11-11 01:49，sim 之後自己結束）L/S 都不平滑、10 類真值，73200 幀（`training_data/live_accuracy_2026-11-10_run3_fine.txt`）：
  L pixel acc 82.5% / 三組 mIoU 69.2% / class acc 74.4% / class mIoU 24.2%；S 79.6 / 63.1 / 69.6 / 20.2。
  導航相關：L 的樓梯→障礙 25.7%（→ wall 16%）、地板→障礙 23.7%；小物件/柱子/門大多→wall；furniture→vehicle 19%、dynamic 14%（室內不可能的類別）。
- 用戶問「是不是只有像素層平滑有改善導航」：沒有做過有/無平滑的導航成功率 A/B，所有平滑比較都是離線分割指標，且 fixed≈broke（不會變更準）。
- 用戶要求：ViPlanner 改用真值、多一格像素平滑畫面（選 Swin-S、真值照舊經通行政策）。
  `semantic_traversability_filter.py` 加可選 `--in`（預設 /segmentation/raw 不變），這次跑 `--in /segmentation/gt` → /segmentation/filtered → ViPlanner。
  sim 本身不用改（仍等 /segmentation/filtered；/segmentation/raw 照舊由 Swin-L 發，只拿來看）。
  新 worker `--port 8768 --model swin-small --temporal --history fir` + bridge `--out /segmentation/raw_t --name m2f_ros_bridge_t`；
  `seg_overlay_view.py` 第四路 → `/go2/seg_overlay_t`（`--titles` 改成可給 1~4 個）；`seg_live_accuracy.py` 改三路（`--names` 三個）；rviz `go2_seg_overlay_ls.rviz` 加第四格，L 那格改名 view only。
  sim 重開（同 11-10 設定，log `launch_3f_gt.log`），五個 topic 都 ~2.4 Hz。
- 同日用戶要求重開：吃真值的第 1 趟在 step ~5600 起卡在 (2.67, 3.02, z 2.22)（一樓→二樓第一段樓梯上，貼 wall_box (1.97~2.43, -0.19~3.47)，wz 打滿 -0.9、heading_err -58°）。
  舊 log 存 `launch_3f_gt_run1.log`。真值語意下也卡 → 這次卡住不是 Mask2Former 認錯造成的。準確率統計沒歸零（持續累計）。

## 2026-11-11 — 新場景 fire（用戶提供的生成腳本）
- 用戶貼上 `fire.py`（pxr 生成兩層混凝土建築：中央 CS03 8+4 三角旋轉階+8、右側 CS02 直梯 20 階、級高 0.15 m），原樣存到
  `~/isaac-sim-docker/home/fire.py`，用一次性容器（kit python + omni.usd.libs）生成 `home/fire.usd`（容器內 /home/isaacsim/fire.usd）。
- 檢視：`run_view_fire.sh` → `home/view_fire.py`（只 open_stage，不放狗）。
- 看程式碼發現的問題（未改，等用戶決定）：二樓 CS03 開口西側 (x=3.2, y 5.48~6.42) 沒擋牆，會掉到下段樓梯；CS02 第一階 y=0.55 離南牆內面只剩 0.35 m；
  CS02 隔間牆的門 (y 0.70~1.60) 一樓開在台階側面、二樓開向樓梯井；北/東外牆的門外面沒有地板；沒有語意標籤。
- 同日三樓模擬約 13:49 自行結束（log 尾端是 physics view 讀取錯誤），未重開。
- 同日加材質與燈光（用戶要水泥材質）：原檔備份 `home/fire.py.bak_20261111`。`make_material` 加 OmniPBR（世界座標投影，方塊沒有 UV），
  貼圖用 `home/textures/concrete_rough.png` + `_n.png`（NVIDIA Base Masonry/Concrete_Rough，與 open_scene_stairs.py 共用），
  地板/牆/台階/柱/屋頂各自 tint、tile（1~3 m）、旋轉不同；UsdPreviewSurface 保留給非 RTX。本機 vMaterials Concrete_Precast 貼圖是空白測試圖，不能用。
  燈光：太陽 450→1500（5800 K）、加 DomeLight 250 補光、每層 10 盞 1.2×0.6 m 天花板 RectLight（6000、4500 K，每間房 + 兩座樓梯），
  高度改在樓板下 3 cm（原本 L2 燈在屋頂上方 6.0 m、L1 貼在樓板面）。
- 同日加戶外地面（用戶：狗要從門口外走進去）：`fire.py` 9B 節，建築四周各 10 m 的水泥地（Concrete_Ground，tile 4 m），頂面 Z=0 與一樓地板齊平，
  分 South/North/West/East 四塊不與室內地板重疊（避免 z-fighting）。建議出生點 RobotSpawn_L1 改到南門 (x 1.15~2.05) 外 3 m：(1.6, -3.0, 0)、朝 +Y。
  北/東外牆的門外面現在也有地。`view_fire.py` 開場後把鏡頭放在西南方鳥瞰。
- 同日放狗試看：`view_fire.py` 參考 growin.usd 到 `/World/growin`，南門外 1 m (1.6, -1.0)、yaw 90°（朝 +Y 進門），
  用 open_scene_stair_usd.py 同樣的「先放、量腳底、抬到離地 2 cm」→ z 0.657。只擺著看，不 Play（沒步態會倒）。fire.py 出生點標記也改成 y = -1.0。
  截圖發現：二樓外牆也照一樓開了門（南 1 個、北 2 個、東 1 個），二樓門外是 3 m 落差。
- 同日接步態 + ViPlanner：新 `home/open_scene_fire.py`（照 open_scene_stair_usd.py：參考 fire.usd、AABB、探高放狗、run_walk），
  `run_stair_usd.sh` 加 `SCENE=fire`（備份 `.bak_20261111`），GOAL=x,y,z 走 STAIR_USD_GOAL，預設一樓大廳 (5.2, 2.5, 0.35)。
  AABB 依 prim 路徑分類：Ground/Floor → FLOOR(28)、Staircases 的 Step_/Winder_ → STAIRS(40)、其他（牆、柱、樓梯護牆）→ WALL(90)，屋頂略過。
  坑：fire.usd 自帶 /World/PhysicsScene（純 UsdPhysics、沒有 PhysxSceneAPI），run_walk 看到已有就不建，isaacsim ContactSensor(dt=None)
  找 PhysxSceneAPI 找不到 → UnboundLocalError current_physics_prim。解法：open_scene_fire.py 把參考進來的 PhysicsScene SetActive(False)，讓 run_walk 自建。
  第一次跑（ROBOT=growin GUIDANCE=off CONTROL_HZ=50，AABB 語意、不開 M2F）：從 (1.6,-1.0) 穿過南門（step 200 在 (1.76, 0.55)），
  step 1091 到達目標（中途在目標附近繞了一圈）。log `~/isaac-sim-docker/launch_fire.log`。
- 同日目標設二樓 (1.5, 6.5, 3.35)，GUIDANCE=hybrid：
  1) 直接設目標：導引直指樓梯口 (3.34, 5.97)，狗從大廳側卡在樓梯南護牆前 → open_scene_fire.py 的 GOAL 支援多途經點（`;` 分隔），
     先經大廳→餐廳門 (2.15, 5.4, 0.35)。
  2) 二樓開口西側補擋牆 `L2/InnerWalls/CS03_WestGuard`（x 3.12, y 5.38~6.42）。
  3) 狗爬過旋轉階到上段 z 2.24 後從上段內側掉到下段（兩段並排無間隙，往西高差 ~1 m）→ 補中央隔牆 `CS03_Winder/SpineWall`
     （y = cy, x 3.2~5.48, 厚 0.10, 0~4.0 m，二樓那段兼樓梯口中間欄杆）。log `launch_fire_2f_fell.log`。
  4) 加隔牆後：入口（0.9 m 夾兩牆）卡一陣子後自己對正爬上，但在旋轉階 (5.3~5.8, 6.5~6.9, z 1.86~2.26) 來回到 step 6300 都上不去。
     log `launch_fire_2f_spine.log`。旋轉階內角踏面深度為 0、寬 0.9 m，是目前的瓶頸。
- 同日用戶要鏡頭近一點：viplanner_control.py 加 `VIPLANNER_CHASE_DIST/HEIGHT` 覆寫（未設 = 各機器人原值，growin 3.2/1.8），
  run_stair_usd.sh 加 `CHASE_DIST=` `CHASE_HEIGHT=`；這次用 1.6 / 0.9 重開。
  近鏡頭那趟（舊樓梯）到 step 4920 仍在旋轉階 (5.85, 6.77, z 1.98) 來回，log `launch_fire_2f_closecam.log`。
- 同日用戶指定樓梯尺寸：寬 96 cm、深 27~28 cm、高 ~19 cm。fire.py（備份 `fire.py.bak_20261111_stairs`）：
  STAIR_WIDTH 0.90→0.96、MAIN_TREAD_DEPTH 0.285→0.275、主梯 8+4+8→6+4+6（16 階，級高 3.0/16 = 0.1875）、
  側梯 CS02 SIDE_TREAD_DEPTH 0.22→0.275、20→16 階（終點 y 4.95）。19 cm 取 16 階剛好整除層高。
  主梯範圍變 x 3.2~5.81、y 5.52~7.44（上段出口 y 6.48~7.44），檢查過與周圍牆柱無新重疊。
  二樓目標改 (1.5, 6.95, 3.35)（上段出口中線，舊的 6.5 剛好在隔牆邊）。注意：級高從 15 cm 升到 18.75 cm，對 growin 較吃力。
  結果（log `launch_fire_2f_newstairs.log`，有隔牆）：17 趟 15 趟到二樓終點（約 2100~2800 步），旋轉階不再卡；
  失敗 2 趟（ep1、ep8）卡在上段頂階 (3.3, 7.0, z 3.1) 出不去二樓。
- 同日用戶要「樓梯左側改成欄杆」：解讀為兩段之間的隔牆（往上爬時左手邊）。fire.py（備份 `fire.py.bak_20261111_rail`）
  SpineWall → `CS03_Winder/InnerRailing`：金屬材質 MAT_RAIL，扶手 5 cm 沿踏面前緣線上方 0.9 m、頂階處水平，
  欄杆柱 3 cm 每 12 cm（縫 9 cm，身體過不去），旋轉階內角立柱 8 cm。下段左側本來就是上段的實心側面，所以欄杆只立在上段內緣。
  AABB 分類照路徑歸 WALL。

## 2026-11-11 — 換回三樓場景，第四格改成 3D 體素累積（取代像素平滑）
- 用戶要求：回 SCENE=stair_usd，加「3D 累積」節點，畫面取代 smooth 那格。用戶選：累積 Swin-S 原始（/segmentation/raw_s）；同意改 sim + 新 topic。
- sim（viplanner_control.py，只在 M2F=ros）：新 `/camera/pose`（PoseStamped，world，相機軸 +X 前/+Y 左/+Z 上）、
  `/camera/depth_sync`（32FC1、2x2 降取樣、到成像面距離），兩者和 /camera/rgb **同 stamp**、每幀都發。
  （原本 /camera/depth 的 stamp 是 now()、隔幀發、而且在 debug-view 精簡後根本沒建 publisher，不能拿來配對。）
- 新節點 `training_data/tools/semantic_voxel_fusion.py`：raw_s + depth_sync + pose 依 stamp 配對 → 深度格點反投影
  （同 camera_semantics_lab.reproject_depth_to_world 的針孔，fx = W/(2 tan(hfov/2))，growin hfov 78）→ 5 cm 體素，
  每體素 34 類票數（稀疏 dict + 可長陣列），票數上限 60（超過整體等比縮，讓舊票淡出），≥3 票才用體素多數類覆蓋當幀，
  沒深度 / >6 m / 未知 ID 的像素保留當幀。結果回全解析度：和當幀一致處保留原像素，不一致處以 2x2 塊替換 → `/segmentation/fused`。
  離線測試 960x600 每幀約 12 ms；單幀翻成 stairs 會被地圖拉回 wall。位姿是 sim 真值（實機要換里程計）。ViPlanner 不用 fused。
- `seg_overlay_view.py` 第四路輸入 raw_t → /segmentation/fused（輸出仍 /go2/seg_overlay_t），`seg_live_accuracy.py` 第三路同改，
  rviz 第四格改名（備份 `go2_seg_overlay_ls.rviz.bak_20261111`）。8768 像素平滑 worker + raw_t bridge 已停。
  統計寫 `training_data/live_accuracy_2026-11-11_3d.txt`；節點 log `training_data/tools/semantic_voxel_fusion.log`。
- 啟動：`SCENE=stair_usd ROBOT=growin M2F=ros ISAAC_SEM=1 POLICY_WALL=1 GUIDANCE=hybrid CAM_TILT=20 CONTROL_HZ=50 DEBUG_PTRACE=1 MAX_STEPS=8000 CHASE_DIST=1.6 CHASE_HEIGHT=0.9`，log `launch_3f_3d.log`。
- 同日 fire 欄杆版在換回三樓前跑了 5 趟，5/5 到二樓終點（log `launch_fire_2f_railing.log`）。

## 2026-11-17 — 四相機 3D 語意點雲融合 → 重訓 ViPlanner（進行中）
- 用戶要求：用 `viplanner2/cameras 1.xacro` 的前、前下、左下、右下四顆相機，各自 Mask2Former → 帶類別 3D 點 → 融合 → 投回前相機的深度+語意，
  只用 M2F + ViPlanner 給得出的輸入。用戶決定：相機全照 xacro（前相機水平、深度 0.52~6 m）、實機四顆都有深度、
  **用融合結果重訓 ViPlanner 再跑模擬**、深度整張用融合結果、分割 Swin-S、收三樓 + fire + U 型、從 v3 微調；舊 3D 累積節點先不改 hfov。
- 發現：上週 `semantic_voxel_fusion.py` 用 `--hfov 78`，growin 前相機其實 87°（640×360）→ 投影左右縮 15%。6 天 64 萬幀仍 S 80.0 → S+3D 80.4%（mIoU 63.8 → 64.8）。未修（用戶說先不用）。
- sim `MULTICAM=1`（`VIPLANNER_MULTICAM`，只限 growin）：`MULTICAM_CAMERAS`（xacro 外參、87°、640×360、各自深度範圍；渲染 near clip 照舊 0.2，
  範圍外深度設 inf 模擬感測器），CAM_TILT 忽略。COLLECT=1 時每筆另存 `<dir>/multicam/<cam>/{rgb,depth(uint16 mm),sem_gt}/N.png`、
  `poses.txt`、`poses_lags.txt`、`episodes.txt`、`cameras.json`。fire 場景加 COLLECT 支援 + 輸出 `training_data/fire_scene/aabbs.json`（備份 `open_scene_fire.py.bak_20261117`）。
  `run_stair_usd.sh` 加 MULTICAM（備份 `.bak_20261117`）。
- **影像落後位姿**：第一次離線融合深度誤差 40 cm。跨幀一致性測試：位姿延遲 0/1/2/3 控制步 → 融合深度中位誤差 5.3/3.7/2.2/**1.0 cm**
  → 預設 `VIPLANNER_MC_IMAGE_LAG=3`（CONTROL_HZ=50；history 11-04 是 2 步），存的 poses 用延遲後的位姿，`poses_lags.txt` 留 0~5 步供檢查。
- 新 `training_data/tools/multicam_fusion.py`（共用：backproject、SemanticVoxelMap 平均點位置 + 類別票數 + 上限淡出、render = 體素平均點方塊 splat + z-buffer，半解析度再放大）、
  `build_multicam_dataset.py`（離線：每筆四顆 RGB → Swin-S worker port 8769 → 融合（每 episode 重置）→ 前相機 depth/N.npy + semantics/N.png，外參用延遲後前相機位姿，報告 fusion_report.txt）。
- smoke（三樓 1 趟 375 筆，前 116 筆評估，真值 = aabbs 語意分三組）：融合深度 vs 前相機自己量的 平均差 6.5 cm、覆蓋 98%。
  語意：前相機單幀 acc 92.4%（可走 58.1 / 樓梯 76.7）；四顆融合 87.4%（34.8 / 63.1）。
  原因：**前下相機（往下 45°）M2F 幾乎全錯**，近距離踏面填滿畫面被判 wall 82~86%（acc 25%）；左 68%、右 95%（右多半看牆）。
  前下只給幾何不投票 → 90.6%；只用前相機做時間累積也只有 90.8%（樓梯 69.9）；距離加權、票數上限 3/8/20 都沒改善；單幀投影往返只掉 0.4%。
  → M2F 的錯是跟視角有關、會持續的，多幀/多相機投票不會把它投對。水平前相機照樣能爬（3000 步上到 z 8.5）。
- 2026-11-17 從 progress.md 活躍問題移除（非主線）：Isaac Gym 版 play_stairs_viplanner.py 路徑寫死 "viplanner 2"，未修。
- 用戶選語意「前相機優先，融合補洞」：`build_multicam_dataset.py` 語意 = 前相機這幀有深度處用它自己的 M2F，沒深度處用融合；
  深度整張用融合；`--weights` 預設前下相機 0（只給幾何不投票）。smoke 375 筆：語意 = 前相機單幀（93.0%），深度平均差 8.3 cm、覆蓋 98%。
- 正式流程 `training_data/collect_multicam_then_train.sh`（log `training_data/logs/multicam_chain.log`）：三樓 / fire（GOAL 經餐廳門到 2F）/
  U 型（GOAL=2f GRASS=1 MATERIALS=1）各 15 趟 MULTICAM 收集 → fire、U 型用該次輸出的 aabbs.json 建 cost map（三樓沿用 stair_usd_scene/maps）
  → 離線融合成 `<scene>_mc` → filter_fallen → 從 v3 微調 `multicam_v1`（TRAIN_ROBOT_WIDTH 0.60）。2026-11-17 下午啟動。
- 同日用戶要求 batch + 平行化、輸出維持單顆前相機視野：
  - `m2f_worker.py`（備份 `.bak_20261117`）加 batch 請求（header h=0 → n 張，一次 forward）與 `--fp16`（autocast）。實測四張：
    4×單張 110 ms → batch fp32 69 ms（和單張 99.99% 相同）→ batch fp16 53 ms（和 fp32 單張 97.8% 相同）。用戶選 **fp16**（訓練資料也用 fp16，port 8769 已重開 --fp16）。
  - `multicam_fusion.py` 拆成 integrate_geometry / add_votes / render_rows / classes：分割在 GPU 跑的同時，CPU 先融合幾何、渲染前相機深度和每像素背後的體素，
    分割回來後才投票、查類別。`build_multicam_dataset.py` 改 batch + 平行 + 預讀下一筆：205 → 94 ms/筆，結果相同；前相機有效深度遮罩改用 2x 降取樣格點、
    每 20 筆裁成 8 m 局部地圖（和線上一致）。
  - 用戶同意新 topic：sim（MULTICAM=1 M2F=ros）發 `/multicam/rgb`（4×640×360 上下疊）、`/multicam/depth`（4×320×180 32FC1）、`/multicam/poses`（PoseArray，延遲修正後），
    同 stamp；新節點 `tools/multicam_fusion_node.py`（worker port 8771 --fp16）發 `/multicam/fused_depth`（前相機 640×360）+ `/multicam/fused_ids`；
    filter `--in /multicam/fused_ids` → /segmentation/filtered；sim 等到 fused_depth 就拿來給 ViPlanner（0.5 s 沒到就用前相機深度並警告）。
    注意：MULTICAM 不要開 POLICY_WALL（它比對 /segmentation/raw 和 filtered，來源不同會誤判成禁止區）。
  - 回放 smoke 資料測線上節點（ROS domain 61，避開正在收集的 sim）：60/60 有回、端到端延遲平均 70 ms、p90 86 ms（含 ROS 傳輸）；節點內分割 batch 61 ms 與幾何 21 ms 平行。
    尚未在 sim 裡實跑（sim 正在收資料）。
- 同日用戶：「先不要訓練，先直接給 ViPlanner 看」。停掉 collect_multicam_then_train.sh（三樓已收 3272 筆、未完成，資料留在 `stair_usd_mc_raw/`，fire/U 型未收、未訓練）。
  線上實跑（v3）：filter 改 `--in /multicam/fused_ids`（ViPlanner 語意 = 四相機融合，不再是真值）、`multicam_fusion_node.py`、
  `SCENE=stair_usd ROBOT=growin MULTICAM=1 M2F=ros ISAAC_SEM=1 GUIDANCE=hybrid CONTROL_HZ=50 DEBUG_PTRACE=1 MAX_STEPS=8000 CHASE_DIST=1.6 CHASE_HEIGHT=0.9`，
  log `launch_3f_multicam.log`、節點 log `tools/multicam_fusion_node.log`。前 50 幀節點 89 ms/幀（分割 batch 77 ms ∥ 幾何 25 ms；GPU 同時跑 sim + 4 個 worker），沒有缺 fused_depth 的警告；step 500 已在第一段樓梯上。
- 同日線上實跑（87° 版）：episode 1 step 3734、episode 2 step 4345 都到 3F（log `launch_3f_multicam_87deg.log`）。v3 吃四相機融合（深度 + Swin-S 語意）能上三樓。
- 同日用戶：四顆內參 = 1 個 D457（前相機）+ 3 個 D435，用彩色鏡頭（深度對齊到彩色）。sim MULTICAM：前相機 90°、640×400（D457 彩色 90×65 16:10），
  其他三顆 69.4°、640×360（D435 彩色 69.4×42.5 16:9）；xacro 的 87° 是深度鏡頭。/multicam/rgb、depth 的 header.frame_id 帶排列
  `multicam:front=640x400@90,...`，節點依此切；融合輸出改前相機大小（640×400），frame_id 改 go2_camera。
  注意：之前收的 `stair_usd_mc_raw/`（3272 筆）是 87° 舊內參，和新相機不一致；舊單相機 3D 節點（--hfov 78）更對不上。
- 用戶要融合點雲：節點新增 `/multicam/fused_cloud`（PointCloud2 world，體素平均點、主類別顏色、無票灰色，每 5 幀），rviz `go2_seg_overlay_ls.rviz`
  加 "Fused cloud (4 cameras)"（RGB8、Boxes 4 cm；備份 `.bak_20261117`）。重開後：fused_depth 640×400、點雲約 11 萬點，節點 90 ms/幀。log `launch_3f_multicam.log`。
- 同日用戶：「點雲那個 topic 就單純點雲就好」→ `/multicam/fused_cloud` 改成只有 xyz（拿掉類別顏色），rviz 該顯示改 FlatColor 橘色、Points。
  D457+3×D435 內參這趟（v3 吃四相機融合）：9 趟 8 趟到 3F（3365~4879 步），ep7 卡到 8000 步。用戶問相機「還是 xacro 的角度」：已說明安裝朝向未改，只改了 FOV，待用戶回覆 FOV 要不要回 87°。
- 同日用戶「不要有下面的樓梯圖」：rviz `go2_seg_overlay_ls.rviz` 的 Route 顯示關掉 namespace `scene_stairs`、`scene_walls`（aabbs 俯視框線），只留點雲和路線；topic 本身沒改。
- 同日用戶要求重開模擬：上一趟（D457+3×D435）最後 9/10 到 3F，log 存 `launch_3f_multicam_d457_run1.log`；同設定重開（融合節點也重開），log `launch_3f_multicam.log`。
- 同日用戶要相機配置與融合作法的詳細整理 → 新文件 `notes/multicam_camera_fusion.md`（相機總表、座標系、內參推導、D457 彩色比深度寬的邊緣問題、影像延遲、融合五步驟、平行化、測試結果、限制、參數、啟動）。
- 同日切到 fire 場景（四相機融合線上）：三樓第二趟最後 4/5 到 3F（log `launch_3f_multicam_d457_run2.log`）。fire：`SCENE=fire ROBOT=growin MULTICAM=1 M2F=ros GUIDANCE=hybrid CONTROL_HZ=50 GOAL="2.15,5.4,0.35;1.5,6.95,3.35" MAX_STEPS=8000 CHASE_DIST=1.6 CHASE_HEIGHT=0.9`（fire 沒有語意標籤，不開 ISAAC_SEM），log `launch_fire_multicam.log`。
- 同日用戶：「模擬用水平 FOV 要用 cameras 1.xacro 裡描述的」→ MULTICAM 四顆改回 xacro 的 87°、640×360（D457/D435 彩色內參那版只跑了 3F 15 趟 + fire 21 趟：fire 20/21 到 2F，log `launch_fire_multicam_truth_90deg.log`）。
- 同日用戶：「接上腿部里程計的位姿試試看」→ 原本 leg_odometry.py 只估高度，補成完整位姿（`MC_POSE=legodom` / `VIPLANNER_MC_POSE`，需 PHYSICS_HZ=500）：
  姿態 = IMU（模擬用真值姿態；實機 IMU 的 yaw 會慢慢漂，未模擬）；水平 = 著地腳（高度濾波器的 planted）在世界軸上的位移取負、取中位數，沒腳著地沿用上一速度；
  高度 = 原本的高度 Kalman 濾波。只給融合的相機位姿（/multicam/poses），渲染、ViPlanner、導引仍用真值。每 100 步印 `DIAG leg-odometry pose (multicam)`。
  fire 早期：400 步走 3.1 m 估成 2.7 m（少估約 15%），水平漂 0.53 m、高度 -0.04 m。用戶要換回三樓：3F 500 步水平漂 0.61 m、高度 -0.09 m。log `launch_3f_multicam_legodom.log`。
- 同日用戶：「點雲要用狗的視角」→ 融合節點發 TF `world → dog_front_camera`（融合用的前相機位姿，這次是腿部里程計估的），rviz 視角改 ThirdPersonFollower（跟 dog_front_camera，後方 3 m、俯角 0.35、焦點前方 1.5 m）。
  注意：MC_POSE=legodom 時融合點雲和 TF 都是估計位姿，/go2/points、路線還是真值，兩者會差開（就是漂移量）。
- 同日用戶：「點雲的視角跟 Isaac Sim 的視角一樣」→ rviz ThirdPersonFollower 對齊 Isaac 追蹤鏡頭（CHASE_DIST 1.6 / CHASE_HEIGHT 0.9、看機身上方 0.25 m）：Distance 1.727、Pitch 0.386、Yaw π、焦點 dog_front_camera 的 (-0.5, 0, -0.09)（≈機身）。差別：Isaac 鏡頭有低通平滑、rviz 沒有；rviz FOV 不能設。

## 2026-11-17 — POSE=legodom：ViPlanner 與導引改吃腿部里程計位置
- 用戶要求 ViPlanner 也改用腿部里程計（原本 `MC_POSE=legodom` 只給四相機融合）。
- 做法同 `POSE=vio`：相機先用真值擺放/渲染，之後把 `base_pos` 換成 `_lo_pos`（logic 高度），另算 `_vip_cam_pos` 給 ViPlanner 的 `cam_pos_t`
  （目標轉相機座標、路徑轉世界座標）。姿態仍用模擬器機身姿態（= 理想 IMU，不漂）；真值語意投影、`/camera/pose` 同步、跌出/翻倒判斷仍用真值。
- 抵達判斷用估計位置（實機也只能這樣），REACHED FINAL GOAL 會另印真實距離。`RATES=` 非同步模式下仍用渲染時的真值相機位姿（未處理）。
- 改之前漂移參考（MC_POSE=legodom、3F）：step 1301 水平 0.52 m、z −0.22 m。
- 首跑結果（log `~/isaac-sim-docker/launch_3f_pose_legodom.log`）：2 趟都卡在第二層平台（z≈2.66），第 1 趟到 8000 步上限。
  導引的樓梯口目標 (1.00,3.11)，狗以為在 (0.99,2.83)、實際 (0.58,3.75) → 原地打轉。y 方向在樓梯上只算到約七成。
- **少算原因 = growin 圓腳滾動**（離線，`training_data/legodom/up5/up6`，有真實腳位置）：FK 腳相對機身位移與真值完全吻合（0 mm，比例 1.0；
  23 cm 固定差 = 錄製的 base_pos 已扣 logic 高度）。被判踩地的腳圓心在世界座標往前移 ≈ 機身位移 15%；擬合「腳世界旋轉 × r·up」
  r = 4.7~4.9 cm（腳 mesh 半徑約 5~6 cm），解釋 60~73%。補上後沿前進方向距離比 0.875 → 0.997、側向誤差 0.022~0.030 → 0.014~0.020 /m。
- 修正：`viplanner_control.py` `FOOT_ROLL_RADIUS`（growin 0.048，`VIPLANNER_FOOT_ROLL_R` 可覆蓋，其他機器人 0 = 不變）；
  `leg_odometry.py` 新增 `LegKinematics.foot_rotations()`、`rotation_vector()`。只動水平位移，高度濾波未改。
  實跑樓梯少算比離線多（20~30% vs 12%），可能還有：錄製是舊 60 Hz、現 500 Hz 物理/50 Hz 控制；無腳踩地時沿用速度。
- 滾動修正後實跑（`launch_3f_pose_legodom_roll.log`）：水平到第四段頂都 <0.1 m，但高度 −0.4 m → 下一段入口第一階 7.20 m 比估計機身高 6.74 m
  多 0.46 m，超過導引 `_ENTRANCE_CLIMB_RISE_LIMIT` 0.25 m 被排除；備用規則選剛爬完那段（5.76~6.84 m）最近的階 → 一階一階往下走回下層。
  下樓時水平又少算（0.07 → 0.9 m）。第 2 趟從 y=−5.26 開放側翻落。
- **高度少算原因 = 同一個圓腳問題**：踩地腳圓心垂直 +8~12 mm/s（上樓）；腳 mesh 沿重力最低點（接觸點）≈0。但下樓時接觸點踩下後
  前 1~3 tick 還在沉（−7 mm/s）；舊版下樓的 + 偏差其實是兩個錯誤部分抵消。
  離線最終高度誤差（圓心 → 最低點 → 最低點+踩穩≥3）：up6 −0.611 → +0.009 → +0.048；up5 −1.335 → +0.092 → +0.181；
  down4 +0.417 → +0.896 → +0.280、+0.930 → +1.300 → +0.218；down3 最低點 +0.181 → ≥3 +0.115。
  水平不要用最低點（頂點跳動，側向 0.14~0.25/m），維持 r=4.8 cm。
- 實作：`LegHeightOdometry(..., foot_meshes=, settle_ticks=)`（預設不變），`load_stl_vertices()`；viplanner_control `LEG_FOOT_MESHES`、`LEG_SETTLE_TICKS=3`（只 growin）。

## 2026-11-17 — 第四格（semantic_voxel_fusion）雜訊
- 雜訊 = 牆上點狀 sky/static/building、整條樓梯 static。先前 11-11 起沒重開（混各場景投票）+ `--hfov 78` → 已 `--hfov 87` 重開。
- 重開後仍有：8 分鐘 A/B（真值 background 像素不計）：Swin-S 單幀錯 22.6%；現行累積 40 分鐘 16.0%（改錯 1.4%、修正 8.0%）；
  同參數空地圖 18.8%（1.8 / 5.6）；`--min-votes 10 --max-range 4` 20.2%（1.8 / 4.2）。→ 調嚴投票不降「改錯」，原因是 Swin-S 系統性錯
  （某面牆幾乎每幀都說 sky），體素多數票就是錯的。相機位姿沒補 3 步影像延遲（`/camera/pose` 用當下位姿）：轉快的幀多錯 0.37 pp，次要。
- 真值 background(28) vs M2F sky(27)/static(30) 在 3F 空曠處大量「不一致」，是類別命名差異不是雜訊，統計要排除。
- **信心值門檻（用戶選）**：`m2f_worker.py` 新請求（h | 0x80000000）回 ID + 信心值（該像素所選類別的語意機率 ×255，同一次 forward）；
  `m2f_ros_bridge.py --conf-out`；`semantic_voxel_fusion.py --conf-in --conf-thresh`（全部像素照投票，只在信心低於門檻處改寫）。
  新路徑 ID 與原本 100% 相同。信心中位數：對 0.67、錯 0.29；<0.5 涵蓋 87% 錯誤像素、16% 正確像素。
  8 分鐘（空地圖起）錯誤率/改錯/修正：不看信心 18.25/1.54/5.92%；0.4 18.56/0.34/4.41；**0.5 18.18/0.69/5.14**；0.6 18.25/1.14/5.52（單幀 22.63%）。
  現行：8767 Swin-S worker 換新版 + bridge `--conf-out /segmentation/raw_s_conf`，第四格 fusion `--hfov 87 --conf-in /segmentation/raw_s_conf --conf-thresh 0.5`。
  注意：`pkill -f <pattern>` 會砍到含同字串的自己的 shell，關程式用 PID。

### 2026-11-18 — 對照官方 ViPlanner ROS 節點（leggedrobotics/viplanner `ros/`，clone 在 scratchpad，不進 repo）
- 官方 ViPlanner 不自己估位置：`viplanner_node.py` 每張深度圖用 TF `lookup_transform(odom, 相機 frame, 影像時間戳)` 拿相機位姿；
  目標 `/mp_waypoint`（PointStamped，rviz WaypointTool 點的，frame 通常 odom）每幀用 TF 轉到 `base` → 減相機偏移 → 進網路。
- odom→base TF 與 pathFollower 的 `/state_estimator/pose_in_odom` 都來自 ANYmal 內建狀態估測（腿 + IMU），repo 裡沒有任何定位程式。
- 官方另有：目標超過訓練最大距離（max_goal_distance）就裁到一半距離；平面距離 < `conv_dist` 0.5 m 視為到達；
  fear > 0.7 停下；輸出 `/viplanner/path`（base frame）給 CMU pathFollower 轉 twist；10 Hz；`goal z` 不歸零（我們 goal_transformer 有歸零）。
- 結論：我們 POSE=legodom 等同官方做法；差別在我們爬多層樓梯累積距離長，腿部里程計漂移才變成主因。
- 補查（論文 arXiv 2310.00982v3 + 官方 omniverse/）：論文沒寫實機定位來源；實機 Jetson Orin AGX、規劃 10 Hz、語意 ~3 Hz 非同步重用、
  collision prob < 0.5 才執行；實機只測過人行道與一段樓梯（無多樓層、無漂移討論）。官方 sim demo（standalone/viplanner_demo.py）
  直接用模擬器真值相機位姿 + 同一支 goal_transformer（z 歸零），目標超過 max_goal_distance 就暫停要求重選。
  ANYmal 預設狀態估測 = TSIF（腿+IMU），文獻指出高度漂移、yaw 偏差觀測差、打滑會壞（VILENS 等補視覺/光達）。
- 完整整理見 notes/viplanner_official_pipeline.md（2026-11-18，用戶要求先記錄、暫不改程式）。

### 2026-11-18 — 只用 RGB + 深度估位置（給 3D 累積用）離線初測
- 用戶：3D 累積不能用 Isaac 真值，腿關節不穩，問只用 RGB + 深度行不行。
- 測試：scratchpad `rgbd_vo.py`（Open3D 0.17，conda `viplanner_train`），資料 `training_data/wvn/stair_usd_try1/ep001`
  （411 幀，約每 8 步一幀、一幀約 7.7 cm，960×600 直式，HFOV 78°，路徑 33 m 爬到 3F），逐幀相鄰比對，沒有關鍵幀和地圖：
  - RGB-D 光度 + 幾何（compute_rgbd_odometry hybrid）：直接發散
  - 深度 point-to-plane ICP：終點誤差 4.4 m（13%），每步誤差中位 13 mm，17 次失敗，143 ms/幀（CPU）
  - 加 coarse-to-fine + 防跳：反而 7.0 m（21%）；colored ICP 遇到沒有對應點就報錯
  - 用真值位姿檢查內參：fx 以寬度算、深度到影像平面是對的；但部分幀即使用真值，相鄰幀對齊仍差 2 cm 以上（影像和位姿可能不同步）
- 結論：最簡單的逐幀 VO 遠比腿部里程計差（腿部水平 ≤0.16 m，壞的時候 0.76~1.27 m）。sim 白牆無紋理是一大問題。
  要做到可用，需要關鍵幀或 frame-to-model（KinectFusion 類）、四相機一起比對，或加 IMU。

### 2026-11-18 — 第四格「一塊一塊黑掉」= Swin-S 的 static（沒標到 / COCO 類對不到 ViPlanner）
- 分區實測（150 幀）：沒深度只占 5.7%（98% 是遠牆，大類幾乎全對）→ 不是雜訊來源；剩餘大類錯誤 62% 在「有深度、信心 <0.5」區。
- 黑色：Swin-S 原圖 10.6% → 第四格 3.2%；剩下的 90% 是原圖就黑、3D 沒改掉（static 也投票，同處每幀都 static → 多數仍 static）；
  黑塊底下真值：牆 55%、樓梯 19%、地板 7%。
- 改法測試（scratchpad `svf_abstain.py` 複本 `--static-abstain`：static 不投票、static 像素不管信心都交給 3D；`ab3.py` 8 分鐘、596 幀，兩邊空地圖起）：
  | | 細類錯誤 | 改錯 | 修正 | 黑色 | 大類錯誤 |
  | Swin-S 原圖 | 20.12% | — | — | 8.35% | 5.68% |
  | 現行（conf 0.5） | 15.57% | 0.73% | 5.28% | 5.43% | 5.55% |
  | static 棄權 | **14.05%** | **0.59%** | **6.66%** | **3.14%** | 5.52% |
- 2026-11-18 已換到第四格：`semantic_voxel_fusion.py --hfov 87 --conf-in /segmentation/raw_s_conf --conf-thresh 0.5 --static-abstain`（用戶同意）。

### 2026-11-18 — 用戶：平滑化／累積不要用 odom（ViPlanner 定位照用 odom）
- 第四格不用位置的版本（scratchpad `svf_fill.py --no-map`）：單幀 + 深度補洞。補洞 = 同一幀深度算相機座標 3D 點和法向量，
  鄰點距離切平面 <2 cm 且法向量夾角 <~20° 視為同一表面，從有標籤處往外長（最多 60 輪），每幀約 10 ms。
  8 分鐘並排（582 幀，`ab6.py`）：
  | | 細類錯誤 | 改錯 | 修正 | 黑色 | 大類錯誤 |
  | Swin-S 原圖 | 18.02% | — | — | 7.75% | 4.96% |
  | 3D 累積 + static 棄權 + 補黑（要位置） | 11.31% | 0.43% | 7.14% | 1.85% | 4.46% |
  | s1 單幀只補黑（static） | 16.92% | 0.00% | 1.11% | 5.80% | 5.22% |
  | c 單幀補黑 + 低信心（<0.5）也從同表面有信心鄰點補 | 18.35% | 1.66% | 1.33% | 6.32% | **6.51%** |
  c 比原圖還差：同一平面上相鄰的不同類（地板/踏面、牆/門）會被有把握但錯的鄰點吃掉。s1 只有小幅改善。
  3D 累積 + 補黑：先前 abstain 對比只多消 3.23 → 2.80% 黑。
- **四相機融合改成同一瞬間（`multicam_fusion_node.py --instant --min-weight 1`，用戶要求）**：每幀清空地圖，
  四顆相機位姿先轉成相對 cam_front（只剩固定安裝外參，odom 的值不進入計算），無記憶；`/multicam/fused_cloud` frame 改成
  `dog_front_camera`（rviz 靠 TF 顯示）。單幀遠處體素只有 1 點，所以 min-weight 1。這是 ViPlanner 的輸入（fused_depth、fused_ids），
  成功率要重新統計。舊（累積）log 存 `training_data/tools/multicam_fusion_node_2026-11-18_accum.log`；原檔備份在 scratchpad。

### 2026-11-18 — 四相機融合深度「點雲轉回圖會破圖」修正（用戶同意修法 1、2）
- 原因：`/multicam/fused_depth` 整張由體素地圖重畫（每格平均點畫成方塊、半解析度再放大 2 倍）→ 斜看的牆有直條裂縫（相鄰格平均點偏開）、
  1 m 內破洞（方塊半徑上限 4 px 不夠大）、階梯邊緣錯一階（5 cm 量化 + 放大）。前相機量到的地方也被換成重畫的深度：
  破洞 0.04~2%（近處最多 8.7%）、誤差 >5 cm 6~8%。語意本來就是前相機有深度的地方用前相機自己的，所以沒破。
- 修法 1（`multicam_fusion_node.py`，預設開，`--render-all-depth` 可回舊行為）：前相機有量到的地方用量到的深度，重畫只補沒深度的地方
  → 量到的地方破洞與誤差 0。
- 修法 2（`multicam_fusion.render_rows` 新參數 `max_radius`、`fill`，預設不變，建資料集的程式不受影響；節點 `--max-radius --fill`）：
  離線 12 幀（重畫 vs 前相機實量，`--instant`）：舊 破洞 13.4% / >5cm 11.4%；r≤12 + fill 2：0.44 / 11.9%；再加 `--voxel 0.02`：
  **0.17 / 5.5%**（幾何 8→17 ms，跟 52 ms 的分割並行）。現行：`multicam_fusion_node.py --instant --min-weight 1 --voxel 0.02 --max-radius 12 --fill 2`，
  實跑每幀 70 ms（原本 58 ms）。原檔備份在 scratchpad（`multicam_fusion.py.orig`、`multicam_fusion_node.py.orig`）。

### 2026-11-19 — Swin-S 平滑四組重測（原本 / query / 像素 / 兩層）
- 用戶要 Swin-S 在「原本、只加 query 層、只加像素層、兩層」的像素準確率和 mIoU。`m2f_compare.py` 加印 mAcc（各組 recall 平均），
  `--modes panoptic semantic query temporal query+temporal --variants fir --qvariants emb+sim0.8`，結果 `training_data/m2f_smooth_compare_2026-11-19.txt`。
  數字跟 11-10 一致（同資料、同程式），時間不準（sim 同時佔 GPU）。
  | Swin-S | U 型 acc / mAcc / mIoU / 閃爍 | 三樓 acc / mAcc / mIoU / 閃爍 |
  |---|---|---|
  | panoptic（worker 預設） | 64.6 / 72.5 / 49.1 / 14.44 | 93.8 / 75.8 / 70.8 / 2.04 |
  | semantic（平滑的基底） | 58.7 / 67.7 / 43.5 / 8.91 | 93.0 / 71.3 / 67.1 / 2.02 |
  | query | 57.4 / 66.4 / 42.0 / 6.09 | 93.1 / 71.0 / 66.8 / 1.79 |
  | 像素 FIR | 58.0 / 67.2 / 42.9 / 7.22 | 93.1 / 71.4 / 67.3 / 1.62 |
  | query+像素 | 57.0 / 66.1 / 41.7 / 4.81 | 93.2 / 71.4 / 67.3 / 1.47 |
- 平滑都建在 semantic 分數上；semantic 本身就比 panoptic 低（U 型 mIoU −5.6），所以平滑版準確率都比 worker 預設低，只換到閃爍下降。

### 2026-11-19 — rviz 四格改成 Swin-S 四種平滑即時對照
- 用戶要四格分別顯示 Swin-S：不平滑 / query / 像素 / 兩層，點雲先不發布。原本的 sim 在 2026-11-18 ~17:17 已停（physics-view 錯誤），同指令重開（log `launch_3f_smooth_cmp.log`）。
- 新增 3 個 Swin-S worker（fp32，同離線設定）+ bridge：8772 `--query-smooth --sim 0.8` → `/segmentation/raw_sq`；8773 `--temporal --history fir` → `/segmentation/raw_sp`；
  8774 兩者 → `/segmentation/raw_sqp`。不平滑沿用 8767 → `/segmentation/raw_s`（panoptic）。
- 第二個 `seg_overlay_view.py`（node `seg_overlay_cmp`），用 ROS remap 換輸入輸出 → `/go2/seg_cmp_raw|q|p|qp`；為此 `seg_overlay_view.py` 改成 `parse_args(remove_ros_args()[1:])`（原用法不變）。
  rviz 新設定 `~/isaac-sim-docker/go2_seg_smooth_cmp.rviz`（原 `go2_seg_overlay_ls.rviz` 不動），兩個點雲 display 關掉。
- `multicam_fusion_node.py` 重開加 `--cloud-every 1000000000`（不發 /multicam/fused_cloud）；/go2/points 是 sim 程式發的，沒改，只是 rviz 不訂。
- 注意：/camera/rgb 約 1.1 Hz（幀間隔 max 0.97 s），worker 的平滑 `reset_gap` = 1.0 s（wall time）；sim 再變慢就會每幀清歷史、平滑失效。
  多 3 個 worker 後 sim 的 m2f 等待 157 → ~205 ms。
- 同日（用戶：「給 viplanner 的輸入就用兩層都平滑的 seg 圖」）重開 sim（log `launch_3f_sqp_input.log`，指令同上）。接線：
  8774（query + 像素 FIR）的 bridge 改發 `/segmentation/raw`（M2F=ros 原本的位置；sim 也拿它跟 filtered 比 denied mask），
  Swin-L bridge（8766 → /segmentation/raw）停掉，worker 8766 還在但沒人連；`semantic_traversability_filter.py` 改回預設 `--in /segmentation/raw`（原 `--in /multicam/fused_ids`）。
  深度照舊 MULTICAM 融合深度；multicam 節點的 fused_ids 沒人用了（分割還在跑，耗 GPU）。對照格 4 的輸入同步改成 /segmentation/raw。
  檢查：/segmentation/filtered 與 /segmentation/raw 同 stamp 100% 相同；replan 等分割 ~210 ms。
- **更正**：上面那次「ViPlanner 吃 Swin-S query+像素」其實混了 Swin-L。2026-11-03 起跑的舊 `run_seg_pipeline.sh`（PID 2927768，log 在別的 session scratchpad 的 pipe_restart.log）
  在 11:18 我停掉 Swin-L bridge 和舊過濾器後又把兩者重開（原因沒查清；腳本裡沒有迴圈）→ /segmentation/raw 同時有 L 和 sqp 兩個發布者、/segmentation/filtered 也有兩個過濾器。
  當時抽查 8 幀是 100% sqp，但只留每個 stamp 最後一張，看不出混用。教訓：停這條管線的節點前先查 PPID，守護程序要用 kill -9 停（`trap 'kill 0' EXIT` 會殺整個 process group）。
- 同日（用戶：「多相機先停掉，viplanner 的輸入用完美語意」「Swin-L 也停掉」）：kill -9 舊守護程序 + 它重開的 L bridge / 過濾器；停 Swin-L worker（8766）、
  multicam 節點、多相機 fp16 worker 8769 / 8771。過濾器改 `--in /segmentation/gt`（Isaac 語意相機真值，同 11-11），sim 改 MULTICAM=0
  （`SCENE=stair_usd ROBOT=growin M2F=ros ISAAC_SEM=1 GUIDANCE=hybrid MAX_STEPS=8000 PHYSICS_HZ=500 CONTROL_HZ=50 POSE=legodom`，log `launch_3f_gt_input.log`）。
  前相機同樣水平 87°、640×360；深度改回 cam_front 自己的。檢查：filtered 與 gt 同 stamp 100% 相同；四格對照仍出圖（1.4 Hz）；replan 330 → 230 ms。
  /segmentation/raw 仍是 Swin-S query+像素，sim 拿它和 filtered（真值）比 denied mask，FEAR_STOP 的 denied_frac 會把「S 與真值不同」也算進去（11-11 同樣情況）。

### 2026-11-19 — fire 場景：ViPlanner 吃 Swin-S query+像素、隱藏目標、平面圖、鏡頭避牆、Isaac 語意真值
- 用戶：場景換 fire，語意輸入用兩層平滑，rviz 只看真值 seg、兩層平滑 seg、路徑圖；其他節點不用關；目標兩個：樓梯前（Isaac Sim 與路徑圖都看不到）、二樓樓梯上去處。
- 過濾器改回預設 `--in /segmentation/raw`（= 8774 Swin-S query+像素）；新疊圖節點 `seg_overlay_fire`（只用第三路，真值 → `/go2/seg_fire_gt`）。
  rviz `~/isaac-sim-docker/go2_fire_gt_sqp.rviz`：真值 + `/go2/seg_cmp_qp` + Route；用戶要「場景平面圖」→ 開 scene_walls / scene_stairs、改俯視 TopDownOrtho（中心 6.2, 6、scale 45），planning_goal 仍關。
- 目標 `GOAL="2.7,6.0,0.35;1.5,6.95,3.35"`（下段第一階 x 3.20 前 0.5 m、樓梯中線 y 6.0；二樓上段出口中線）。新開關 `HIDE_GOALS=1`（run_stair_usd.sh →
  VIPLANNER_HIDE_GOALS）：open_scene_fire.py 把該目標球 MakeInvisible，viplanner_control.py 的 /go2/route "waypoints" 跳過它。備份 `run_stair_usd.sh.bak_20261119`、`home/open_scene_fire.py.bak_20261119`。
  第 1 趟（AABB 真值那版）2867 步到二樓終點。
- 跟隨鏡頭避牆（用戶：「Isaac Sim 畫面會被牆壁擋到」）：viplanner_control.py chase 段，目標點→鏡頭線段對所有 AABB 做 slab 相交，被擋就拉到第一個交點前 0.10 m（最少 15%），拉近立即、放遠低通 0.1。
- fire 加 Isaac 語意標籤（用戶：真值要用 Isaac Sim 的）：open_scene_fire.py 依 prim 路徑 add_labels（Step_/Winder_ → stairs、InnerRailing → fence、Ground/Floor → floor、Roof → ceiling、其他 wall）。
  第一版篩 `/World/fire/` 開頭，但 fire.usd 是參考在 `SCENE_ROOT=/World/FireScene` 底下 → 0 個 prim 有標籤、真值全 background（用戶發現）。改成 `startswith(SCENE_ROOT + "/")`，
  離線用同樣參考方式驗證：floor 28 / wall 91 / stairs 32 / fence 16 / ceiling 1。
- 注意：上一輪我想批次停掉其他節點（誤讀「其他不用幫我關掉」為要關），被權限擋下、實際沒停。
- 修正後重開（log `launch_fire_sqp_input.log`；`_run3_nolabels.log` 是無標籤那次）：標籤 floor 28 / wall 91 / stairs 32 / fence 16 / ceiling 1；
  真值 10 s 分布 wall 70.9 / floor 21.7 / stairs 4.7 / background 2.5（機身、天空）/ fence 0.3%。同時段 ViPlanner 吃的 Swin-S query+像素（過濾後）wall 96.8%、stairs 0.0%（狗在主梯上）。
  指令：`SCENE=fire ROBOT=growin M2F=ros ISAAC_SEM=1 GUIDANCE=hybrid GOAL="2.7,6.0,0.35;1.5,6.95,3.35" HIDE_GOALS=1 MAX_STEPS=8000 PHYSICS_HZ=500 CONTROL_HZ=50 POSE=legodom CHASE_DIST=1.6 CHASE_HEIGHT=0.9`。
- 同日用戶：「跟隨鏡頭不要忽遠忽近，距離要一樣，被牆擋到的話牆要透明」→ 拉近鏡頭那版撤掉，改成鏡頭位置固定、把**跟隨鏡頭的 near clip** 推到線段上最後一個擋住的 AABB 後 0.05 m
  （最多到目標前 0.5 m；目標所在的樓板不算）。只改 viewport `/OmniverseKit_Persp` 的 clippingRange 和 /World/ChaseCamera，不能把牆設透明/隱藏，
  因為狗的感測相機（ViPlanner 深度/RGB/語意）也會看穿。重開 log `launch_fire_sqp_input.log`（前一版 `_run4.log`），沒有 near clip 警告。
- 同日用戶：「跟隨相機還是會被擋到，畫面變黑」。log 記鏡頭/目標座標，離線對 fire.usd 實際幾何：遮擋偵測正確，黑畫面 = 鏡頭在 1401~2401 步卡在二樓樓板
  `L2/Floor/Slab_01_02` 裡（z 2.8~3.03），算出的 near clip 0.3~0.5 m 也有寫進 /OmniverseKit_Persp（先寫 root layer 被 session layer 蓋掉，改 session layer 後讀回正確），
  但 viewport 畫面仍黑 → 預設 persp 相機不吃 clippingRange。改成自建 `/World/ViewportChaseCam`（焦距 18.147、光圈 20.955×15.29，同 persp 預設），
  viewport `get_active_viewport().camera_path` 切過去，set_camera_view / clippingRange 都對它。log 每 50 步印 chase near/eye/target（除錯用，之後可降頻）。
- 同日用戶：「先把狗移掉，單純看場景」→ 停模擬，`NO_ROBOT=1 ./run_view_fire.sh`（新開關：run_view_fire.sh → VIEW_FIRE_NO_ROBOT，view_fire.py 不放 growin；
  備份 `run_view_fire.sh.bak_20261119`、`home/view_fire.py.bak_20261119`）。只開 fire.usd、西南方鳥瞰、不 Play；ROS 端節點（8774 worker、bridge、過濾器、疊圖）照開。

### 2026-11-25 — 深度幫 Mask2Former 判語意：C 單幀幾何（腿部 FK）+ A1 深度 ICP 時間平滑
- 用戶決定：C 用 `geometric_semantic_v2.classify()`，上方向 = IMU（機身姿態 × 相機安裝）、相機離地高度 = **腿部 FK**（用戶：「還是要用腳步里程」）；
  RGB（M2F）仍是語意主體，深度只在矛盾處修正。A1 的相對位姿**不用 odom**，由前後兩張深度 point-to-plane ICP 自己算（用完即丟，不累積）。
- 新錄測試集 `training_data/growin_proprio_test/`（3F，growin，3 趟 1188 筆，PHYSICS_HZ=500，`launch_3f_proprio_collect.log`）：COLLECT 模式新增
  `proprio.npz`（每筆 dof_pos / vel / effort、base_quat、base_pos 真值、腿部里程計 planted、相機安裝），viplanner_control.py 純新增。
  第一次啟動 Kit 在開場景時 crash（Hydra InsertPrim，偶發，log `_crash1.log`），重開即可。
- 新檔 `training_data/tools/rgbd_smoothing.py`：GeometryPrior（C）、DepthICP、DepthReprojectionFusion（A1，反向 warp + 深度一致性，FIR）。
  `m2f_compare.py` 新模式 `rgbd` / `query+rgbd`，`--rvariants <pose>:<geo>`（pose icp|gt|none、geo up|uph|both|bothh|soft|none），有 proprio.npz 時各模式在 episode 交界重置。
- 驗證：
  - 位姿慣例：真值位姿重投影相鄰幀深度中位誤差 3F 2.1 / U 型 3.9 cm（影像落後位姿數個控制步）。
  - **ICP 對深度對得比「真值位姿」準**：錯位中位 0.1–0.2 cm vs 1.8–3.3 cm → `--pose gt` 只是對照、不是上限。門檻改 inlier ≥ 0.25、rms ≤ 2 cm；
    條件數只記錄（戶外平地 0.001 但對得好，會擋掉大半）。接受率 88–95%（幀距 1）、59–63%（幀距 6）、~10 ms。
  - FK 相機離地高度：一開始符號反（leg_odometry 的 h = -(p·g) 是「腳相對機身」，負 = 在下）；修正後對深度地面殘差中位 -1.5 cm，樓梯上 0.62–1.02 m（機身抬頭）。
  - C 改錯在哪：`up` 改錯的主要是**垂直面**（真值牆 → 幾何樓梯 23 萬 px vs 立面改對 15 萬），水平面幾乎全對；欄杆 0%。→ 新變體 `uph`（只修水平面）。
  - `both`（高於腳 0.3 m 的面降成障礙）失敗：上方樓梯踏面本來就比腳高 → 樓梯 IoU 73 → 30。`soft` 也較差。都不用。
- 結果 `training_data/m2f_rgbd_smooth_2026-11-25.txt`（Swin-S；acc / mIoU / 樓梯 IoU / 可走 IoU / 閃爍）：
  | 方法 | 新 3F 幀距 1 | 新 3F 幀距 6 | U 型 幀距 1（無 proprio，只 A1） |
  |---|---|---|---|
  | semantic | 92.7 / 67.2 / 73.0 / 36.4 / 2.32 | 92.8 / 68.1 / 74.1 / 38.2 / 3.15 | 58.7 / 43.5 / 52.6 / 50.3 / 8.91 |
  | query + 光流 FIR（11-19 起 live） | 93.1 / 68.7 / 75.1 / 38.7 / 1.62 | 93.0 / 68.6 / 74.8 / 38.8 / 2.67 | 57.1 / 41.7 / 49.6 / 48.7 / 4.81 |
  | A1 only（icp:none） | 93.0 / 68.6 / 74.8 / 38.7 / 1.79 | 93.1 / 69.2 / 75.2 / 39.9 / 2.82 | 58.6 / 43.8 / 54.2 / 49.8 / 7.37 |
  | **query + C uph + A1** | **94.1 / 74.3 / 75.6 / 53.6 / 1.51** | **94.2 / 75.2 / 75.5 / 56.3 / 2.61** | 57.0 / 42.1 / 51.1 / 48.3 / 4.79 |
  C 第一次修到持續性錯誤（可走 IoU +15~18）；fixed / broke 1.6 / 0.3%（光流版 0.6 / 0.3）。U 型幀距 6：A1 47.5 mIoU vs 光流 42.8（無紋理面光流不可靠）。
- 同日接上 live（fire 場景）：sim 新 topic `/camera/feet_height`（PointStamped，point.z = 腿部 FK 相機離地高度，同 /camera/rgb stamp）；
  `m2f_ros_bridge.py --rgbd`（同 stamp 收 rgb + depth_sync + pose 姿態 + feet_height，0.5 s 湊不齊就送有的）；`m2f_worker.py --rgbd-geo uph --rgbd-icp`
  （RGB-D 請求 = header h 第 30 位元；不用時間間隔重置，靠 ICP 門檻）。worker 8775 → `/segmentation/raw`（ViPlanner 輸入，過濾器不變）；
  舊 8774 query+像素 bridge 改發 `/segmentation/raw_qp`（seg_overlay_cmp 跟著改）；新疊圖 `seg_overlay_rgbd` → `/go2/seg_rgbd`；rviz `~/isaac-sim-docker/go2_fire_gt_rgbd.rviz`
  （真值 / 舊兩層 / 新）。log `launch_fire_rgbd_input.log`、`tools/m2f_worker_rgbd.log`。備份在 session scratchpad（viplanner_control / m2f_worker / m2f_ros_bridge `.bak_20261125`）。
- 2026-11-25 補：fire 那次 sim 約 11:31 後 worker/bridge log 都沒再更新（Isaac 畫面看起來沒動），用戶要三層樓 → 停掉 fire，改
  `SCENE=stair_usd ROBOT=growin M2F=ros ISAAC_SEM=1 GUIDANCE=hybrid MAX_STEPS=8000 PHYSICS_HZ=500 CONTROL_HZ=50 POSE=legodom CHASE_DIST=1.6 CHASE_HEIGHT=0.9`
  （log `launch_3f_rgbd_input.log`），worker 8775 / bridge `--rgbd` 不用重開，m2f 往返約 242 ms。
- 2026-11-25 13:43 三層樓 live（ViPlanner 吃 Swin-S query + C uph + A1）：14/14 到 3F（第 15 趟進行中），步數中位 2956、平均 3261，>3500 步 3 趟（4441/3943/4846），
  真實終點距離中位 0.57 m；m2f 往返約 232 ms、0 失敗；worker 9300 幀 156 ms，ICP 接受 93%，幾何改 0.53% 像素。
  對照：真值語意輸入 `launch_3f_gt_input.log` 49/49（中位 2867、>3500 步 8 趟）；四相機融合輸入 `_contact4.log` 26/26（中位 3044、>3500 步 8 趟）。
- 2026-11-25 14:00 三層樓即時準確率/閃爍（scratchpad `live_rgbd_cmp.py`，五路取同一 stamp 的共同幀，對 /segmentation/gt 三群組；
  閃爍 = 真值群組沒變但預測群組變了的像素比例），1000 幀 / 14 分鐘 → `training_data/live_rgbd_3f_2026-11-25.txt`：
  Swin-S 原始 93.4/73.1/76.8/50.0/2.12%；query 93.5/72.5/77.7/47.0/1.85%；像素 FIR 93.5/72.4/77.8/46.6/1.90%；
  舊兩層 93.6/72.9/78.2/47.8/1.59%；**新 query+幾何+ICP 94.2/76.1/78.7/56.0/1.38%**（acc/mIoU/樓梯/可走/閃爍）。
  與離線一致：主要賺在可走 IoU（幾何把 M2F 判成障礙的地板/踏面改回來），閃爍也最低。

## 2026-11-26 踢面修正 `uphr`（用戶：上平台前最後幾階仍判 wall/building）
- 診斷（scratchpad `stairs_wall_diag.py`，3F proprio 每 4 張）：樓梯真值被 M2F 判障礙 17.8%，其中 93% 是垂直面（踢面），
  `uph` 只修水平面所以完全不碰；比腳高 >1 m 的樓梯 31% 仍是障礙 —— 最後幾階比相機高，從下往上只看得到踢面。
  同時量到牆的 COCO 標籤：wall 77%、沒標到 12%、sky 7%、building 0.6%（ViPlanner loss 都是 OBSTACLE，未處理）。
- `rgbd_smoothing.riser_mask()`：垂直點進 5 cm 重力對齊格子，格內高度範圍 3–22 cm（≤ 一階）才算候選，碰影像上緣 3 列內的
  格子跳過（近牆只拍到下半截）。兩格「頂端」高差 10–24 cm、水平 12–45 cm、高的那格離相機遠 ≥8 cm → 連結；三片成鏈才算踢面。
  **用頂端不用底端**：從下往上看，前一階會擋住後一階踢面的下半截，底端對不上（用底端召回只有 19%，頂端 52%）。
  「底端貼著幾何可走面」的單片規則試過，沒幫助，沒採用。只把 M2F 判障礙的踢面像素改成 stairs。
- 離線（`m2f_rgbd_riser_2026-11-26.txt`，query+rgbd icp）：每 1 張 mIoU 74.3 → 76.7、樓梯 IoU 75.6 → 81.7、障礙 IoU 93.6 → 94.9，
  樓梯→障礙 18.3% → 9.3%，障礙→樓梯 0.8 → 1.1%；閃爍 1.51 → 1.70%（每 6 張反而 2.61 → 2.36%）；幾何 62 → 72 ms。
  注意：參數是在同一組測試集（每 4 張）上調的，有過擬合風險（參數都是實體尺寸：階高、踏面深）。
- 上線：8775 worker 改 `--rgbd-geo uphr`（log `m2f_worker_rgbd_uphr.log`），bridge 自動重連，sim 沒重開。備份 scratchpad
  `rgbd_smoothing.py.bak_20261126`、`m2f_worker.py.bak_20261126`。
- 即時 1000 幀（11-26 11:20，`training_data/live_rgbd_3f_uphr_2026-11-26.txt`）：新（uphr）94.3/75.6/樓梯 81.0/可走 52.3/1.80%，
  同幀舊兩層 93.1/70.5/78.1/41.2/1.75%、原始 92.8/70.2/76.4/42.7/2.25%。樓梯 IoU 領先舊兩層 +2.9（11-25 的 uph 只 +0.5），
  mIoU 領先 +5.1（11-25 +3.2）；但閃爍從比舊兩層低（1.38 vs 1.59）變成略高（1.80 vs 1.75）。
- 2026-11-26 17:10：三層樓 sim 11:43 起又卡住（container 還在、log 不再更新，跟 11-25 fire 那次一樣，原因未查）；卡住前 213 趟 193 到 3F
  （跨 uph → uphr 切換，沒分開算）。舊 log 存成 `launch_3f_rgbd_input_run1_froze.log`，同指令重開（worker 8775 已是 uphr）。

## 2026-12-02 腿部里程計現況盤點（用戶問做到哪）
- 三層樓 run1（11-25~26，`launch_3f_rgbd_input_run1_froze.log`，POSE=legodom）213 趟：193 到 3F、16 趟 8000 步上限、2 跌倒、1 掉出。
  成功趟漂移小（全程 xy 中位 0.12 m、|z| 中位 1 cm）；**16 趟逾時在 7900 步時水平漂移全都 ≥0.47 m（多數 1–3 m，最大 7.0 m），
  其中 5 趟高度也壞掉（+4.5、+4.9、+5.4 m ≈ 錯一層樓，+29、+36 m = 濾波發散）** → 逾時主因看起來是腿部里程計漂移/發散，
  不是語意。發生在哪個時間點、前後發生什麼（打滑、頂牆、無腳踩地沿用速度）還沒查。
- 模擬裡仍用真值、實機要換掉的：IMU 垂直加速度 = 真值機身高度二次差分；姿態 = 模擬機身姿態（理想 IMU，yaw 不漂）；
  關節力矩 = 模擬量測值（實機用馬達電流）。
- 12-02 精度/穩定度量化（同一 log，211 趟有結果；路徑長由每 100 步取樣算，略低估）：每趟真實水平路徑中位 23 m、垂直 9.4 m。
  成功趟終點水平誤差中位 0.17 m（路徑 0.75%）、p90 0.47 m（1.9%）；高度誤差中位 3 cm（爬升 0.3%）、p90 6 cm。
  失敗趟終點水平誤差中位 1.69 m（路徑 7.6%）。高度在 100 步內跳 >0.3 m 的有 9 趟。全部 8065 個取樣中 27.5% 是 planted=0000
  （其中 71% 模擬接觸感測器明明有腳著地）；平均判定踩地 1.05 腳 vs 感測器 2.08 腳。
- **高度暴衝機制（看 log + 讀程式，未實測驗證）**：ep32/83 都是原地轉身時（wz≈0.9）開始，planted 一直 0000、missed 持續增加，
  高度誤差每 100 步 +0.58 m 等速增加（= 濾波器速度狀態卡在 ~0.29 m/s 一直積分）。leg_odometry.update()：踩地腳要「量到的速度
  與濾波器預測速度差 <0.2 m/s」才算靜止 → 預測速度一旦錯，所有腳都被拒絕、沒有量測來修正 → 自鎖。原本的救援（連續 15 次被拒就
  直接採用）在 11-17 加了 settle_ticks=3 之後失效：救援那一 tick planted 年齡=1 < 3 不採用，下一 tick 又被拒、年齡歸零，永遠修不回來
  （log 的 recovered 有在增加但誤差不停）。速度一開始為何會錯（轉身時？取樣 dt 抖動？）未查。

### 2026-12-02 — 四路 seg 對照重開（三層樓）
- 用戶要 rviz 只看四路：原始 Swin-S、query+像素、單純深度補、query+深度+幾何 uphr；其他可關。上一輪三層樓 sim 在 11-27 05:15 前後卡死
  （physics-view read failure 後 log 停），容器已不在。
- 停掉：8772 query / 8773 像素 worker+bridge、seg_overlay_view（舊四格、cmp、rgbd、fire 真值）、live_rgbd_cmp 監聽、舊 rviz。
- 新增 worker 8776 `m2f_worker.py --rgbd-icp`（無 query、無幾何，= 離線「A1 only / icp:none」）→ bridge `--rgbd` → `/segmentation/raw_d`
  （log `tools/m2f_worker_rgbd_icponly_2026-12-02.log`、`m2f_bridge_d_2026-12-02.log`）。
- 疊圖 `seg_overlay_4`：raw_s / raw_qp / raw_d / raw（8775 uphr，ViPlanner 輸入不變）→ `/go2/seg4_raw|qp|d|uphr`；
  rviz `~/isaac-sim-docker/go2_seg4.rviz`（只有這四個 Image）。
- sim 同 11-25 指令重開，log `launch_3f_seg4_2026-12-02.log`；八個 topic 都約 1.1 Hz（牆鐘，與 /camera/rgb 同）。

### 2026-12-02 — 腳步里程計：U 型場景 vs 三層樓
- U 型：`SCENE=ushape ROBOT=growin M2F=ros GUIDANCE=hybrid MAX_STEPS=8000 PHYSICS_HZ=500 CONTROL_HZ=50 POSE=legodom`，
  log `~/isaac-sim-docker/launch_ushape_legodom_2026-12-02.log`，30 趟：25 到 2F、3 跌倒、2 逾時。腳本 scratchpad `legodom_cmp.py`（含第 1 趟）。
- 成功趟：終點水平 0.11 m 中位（路徑 0.42%），三層樓 0.17 m（0.75%）；高度 **+0.12 m 固定往上偏**（爬升 3.6%），三層樓 0.03 m（0.31%）。
  高度從 1F 平地就開始慢慢往上漂（第 1500 步已 +0.07 m），原因未查。planted=0000 50.5%（三層樓 27.5%）。
- 失敗型態：ep13/20/24 都在平台迴轉處 (-0.95, 0.6, 1.6) 真實位置卡住不動（卡住當下水平誤差才 0.1 m），之後水平誤差每 400 步
  約 +0.3 m 線性增加到 4 m — 推測是「沒有腳判定踩地時沿用上一個水平速度」在原地踏步時一直積分（未驗證）。
  ep8 在樓梯上（true z 0.93）高度誤差 400 步內跳 +1.4 m，187 步後跌倒（同三層樓的高度暴衝）。ep28 也是高度 +1.27 m 後跌倒。

### 2026-12-03 — rviz 疊圖：真值路徑 vs 腳步里程計路徑（三層樓）
- 用戶要在 rviz 看標準答案 odom 路線疊上腳步里程計路線，要平面圖，三層樓，seg 只留深度加幾何。
- `viplanner_control.py` 新 topic `/go2/odom_compare`（visualization_msgs/Marker，world frame，跟 /go2/route 同頻率更新）：
  ns `truth` 青色 = sim 真值機身位置、`legodom` 洋紅 = 給 ViPlanner/導引的位置（POSE=legodom 時就是腳步里程計）、
  `error` 紅線 = 當下兩點連線；每趟開始清空。備份 scratchpad `bak/viplanner_control.py.bak_20261203`。
- rviz `~/isaac-sim-docker/go2_odom_compare.rviz`：uphr seg（`/go2/seg_rgbd`，疊圖 `seg_overlay_rgbd`）+ Route（只開 scene_walls / scene_stairs /
  start / waypoints）+ odom_compare；俯視中心 (4.4, -0.15)、scale 55。
- 關掉：8767 / 8774 / 8776 worker 與 bridge、seg_overlay_4、11-11 起的 svf_fill ×4 與 seg_live_accuracy 殘留。只留 8775 uphr + 過濾器。
- sim：同 11-25 三層樓指令，log `launch_3f_odomcmp_2026-12-03.log`。U 型那輪停前共 249 趟（`launch_ushape_legodom_2026-12-02.log`）。
- U 型四路 live（`training_data/live_seg4_ushape_2026-12-02.txt`，110100 幀，真值 = AABB；檔頭寫 3F 是腳本沿用字樣）：
  acc / mIoU / 閃爍：原始 72.8 / 37.9 / 10.08%；query+像素 73.4 / 37.5 / 4.11%；單純深度 ICP 73.0 / 37.4 / 7.01%；query+深度+uphr 86.4 / 61.1 / 4.25%。
- 同日補：用戶要「建築物的平面圖」（原本 scene_walls/scene_stairs 是 AABB 方塊頂面輪廓，不像建築）。新 `training_data/tools/floor_plan_pub.py`：
  用 `stair_usd_scene/collision_tris.npz`（Stair.usdc 的碰撞三角形）在各樓層/平台（0, 2.34, 4.68, 7.02, 9.36 m）上方 1 m 切水平剖面
  → 牆灰、欄杆橘、家具深灰，加樓梯踏面/平台外框綠 → `/go2/floor_plan`（MarkerArray，每 2 s 重送）。rviz 關掉 AABB 輪廓、改加這個，
  俯視中心 (2.2, 1.4)、scale 60（出生點 (3.40, -0.97)）。舊版 rviz 備份 scratchpad `bak/go2_odom_compare.rviz.v1`。
- 同日補：用戶「只看得到 xy 的差，z 呢」→ 新 `training_data/tools/odom_z_chart.py`（訂 `/go2/odom_compare`，不改 sim）→ `/go2/odom_z_chart`：
  畫在平面圖右邊世界平面上（左下角 (5.5, -1.5)）的圖：上 = 高度 vs 真值累積水平距離（真值青、腳步里程計洋紅，0–10 m），
  下 = Δz（估計 − 真值，±0.5 m，超出貼邊並標 off scale），右側文字當下 Δz、Δxy、整趟最大 |Δz|。rviz 俯視改中心 (8.3, 0.3)、scale 45、視窗 1800×1000。
- 同日補：用戶要兩張圖分開 → `odom_z_chart.py` 改成 matplotlib 畫 `/go2/odom_z_chart`（sensor_msgs/Image 800×600，≤1 Hz），rviz 用獨立 Image 面板；
  平面圖俯視回到中心 (2.2, 1.4)、scale 60。
- 同日 13:00 前後：sim 第 2 趟 8000 步逾時後 log 停住約 5 分鐘（又一次卡死，log 存 `launch_3f_odomcmp_2026-12-03_run1_froze.log`）；
  重開第一次啟動 9 秒即崩潰（Hydra HdRenderIndex::InsertSprim，場景未載入，`_startcrash.log`），再重開正常。

### 2026-12-03 — POSE=truth 對照組（三層樓，算腳步里程計多花幾步）
- 用戶同意：同 legodom 三層樓設定只換 `POSE=truth`，跑 100 趟。scratchpad `run_truth_pose.sh` 自動重開（log 10 分鐘沒動或容器退出），
  log `~/isaac-sim-docker/launch_3f_pose_truth_2026-12-03_part*.log`。這段期間 rviz 的青/洋紅兩條線會重合（base_pos = 真值）。
- 對照：legodom（uphr）兩輪成功趟步數中位 2994 / 3036、失敗率 5.7% / 9.0%。11 月初的真值位置 log（3d / gt）設定不同（CAM_TILT=20 等），不能直接比。

### 2026-12-03 — 腳步里程計修三個 bug + 關節速度（離線驗證；live 待跑）
- 用戶同意修：(1) 高度自鎖 (2) 沒腳踩地沿用舊速度 (3) 踩地判斷太保守 → 改用馬達速度 J·q̇。
  備份 scratchpad `bak/leg_odometry.py.bak_20261203`、`bak/viplanner_control.py.bak_20261203b`。
- 離線工具（scratchpad）：`legodom_replay.py`（`training_data/legodom/*.npz`，10-15 growin 錄製，有 dof_vel、effort、真值），`bug1_test.py`（中途對濾波器速度加 ±0.5/0.8 m/s）。
- **Bug 1 高度自鎖（確認、已修）**：救援（被擋 15 次後直接信任有受力的腳）那一刻 age=1 < settle_ticks=3 → 不修正；且救援同時 miss 歸零，
  下一刻又被擋 → 永遠修不回來。改：救援觸發的那一刻直接修正（`use = planted & (age>=settle | recover)`）。
  加速度擾動測試：舊版救援觸發 101–105 次仍漂到 +20.8 / −29.0 / +80.6 m；新版 1 次救援，誤差回到 0.12 / 0.13 / 0.36 m。
- **Bug 2 沿用舊速度（確認、已修）**：up5 在 ~80 s 後機器狗停住（真值速度 0），之後一隻腳都沒判定踩地，沿用 0.24 m/s → 最終水平 13.8 m。
  正常走路時「沒腳踩地」的空檔最長 0.42 s（p99 ≤ 0.3 s）。指數衰減（τ 0.15 s）會讓正常走路變差（up6 0.09 → 0.50 m），
  改成「沿用 `LEG_CARRY_HOLD`=0.5 s 後歸零」（`VIPLANNER_LEG_CARRY_HOLD`，inf = 舊行為）：5 段正常錄製結果與舊版完全相同，up5 13.8 → 0.21 m。
- **Bug 3 原假設錯**：
  - 以為是高度差分雜訊大；實測真正踩穩（真值接觸點不動）且受力的腳，偵測幾乎都抓到（漏 0–1%）；差分法在這些腳上誤差只有 0.005 m/s。
    「沒腳踩地」27–60% 是因為那時真的沒有「接觸點不動且受力 > 200 N」的腳。
  - 降門檻 150/100 N：沒腳時間只少 1–3%，100 N 時 up5 高度 +4.4 m → 門檻維持 200 N。
  - **J·q̇ 實作了但 sim 預設關**（`VIPLANNER_LEG_JVEL=1` 開）：`LegKinematics.point_jacobians`（接觸點 mesh 頂點的雅可比，含滾動）、
    `update(dof_vel=, gyro_body=)`、`base_vel`（每腳推得的機身速度）、3 腳以上時速度一致性檢查（偏中位數 > 0.3 m/s 視為打滑）。
    sim 的 `get_joint_velocities` 是瞬時值：真正踩穩腳上推得的垂直速度偏差 +0.07 m/s、std 0.08–0.12（差分法 0.005）→ 高度漂 +4~+12 m。
    同一套數學改用 Δq/dt 誤差 0.006 m/s，所以是 sim 速度讀值的問題、不是公式。實機馬達速度要先錄資料驗證再開。
- POSE=truth 對照組完成（12-03 22:23，`launch_3f_pose_truth_2026-12-03_part1.log`，沒卡死）：100 趟 97 到 3F、3 趟 8000 步上限、0 跌倒；
  成功趟步數中位 3003、平均 3235、p90 3718、>3500 步 26%。
  對照 legodom 兩輪（run1 212 趟 / run2 193 趟）：成功率 91.0 / 94.3%、中位 3036 / 2994、平均 3372 / 3364、p90 4054 / 4132、>3500 步 36 / 35%；
  失敗 = 逾時 16 / 7、跌倒 2 / 4、掉出 1 / 0。→ 腳步里程計不會讓「一般趟」變慢（中位相同），差在慢尾巴（p90 多 ~350 步）和失敗率多 3–6 點（多是逾時+跌倒，對應漂移/高度暴衝）。
- 12-03 22:25 起跑修正版 live：scratchpad `run_legodom_fix.sh`（POSE=legodom，三層樓 100 趟後 U 型 100 趟，自動重開），
  log `~/isaac-sim-docker/launch_stair_usd_legodom_fix_2026-12-03_part*.log`、`launch_ushape_legodom_fix_2026-12-03_part*.log`。
- 12-04 10:00 修正版 live 結果（scratchpad `legodom_cmp.py`）：
  - 三層樓 100 趟（`launch_stair_usd_legodom_fix_2026-12-03_part1.log`，沒卡死）：93 到 3F、7 逾時、0 跌倒；成功趟步數中位 2984、平均 3263、p90 3910。
    高度：max|z|>1 m 0/100（舊 9/212、6/193），z 100 步內跳 >0.3 m 0（舊 9、6）；成功趟終點 |z| 中位 0.02 m（0.22% 爬升）、最大 0.10（舊最大 4.06）。
    水平：max xy>1 m 4%（舊 9% / 6%）；失敗趟終點 xy 中位 0.91、最大 1.49 m（舊 1.69 / 3.29、最大 7.0 / 10.2 m）。planted=0000 24.7%（舊 27.5 / 28.6%）。
    成功率 93% 沒比舊的 91.0 / 94.3% 好；7 趟逾時漂移都 ≤1.5 m，是導航卡住還是漂移造成未查（真值組也有 3 趟逾時）。
  - U 型：part1 啟動即崩潰（carb crashreporter，0 趟），part2 進行中；27 趟：26 到 2F、1 跌倒（舊 249 趟 213 到、23 跌倒、13 逾時）。
    ep26 在平台 (-1.1, 0.6, 1.7) 卡住 ~4000 步：水平漂移變成「階梯式」0.13 → 1.78 m（不再是舊版的線性一路漂）
    = 頂牆時腳有判定踩地但其實在打滑，carry hold 管不到；最後從平台摔下（終點 4.14 m 是摔落那一刻的取樣）。打滑一致性檢查目前只在 LEG_JVEL 路徑。
- 12-04 用戶在 rviz 看到平面圖不對 = U 型場景跑時 `floor_plan_pub.py` 仍發三層樓剖面。另建 `~/isaac-sim-docker/go2_odom_compare_ushape.rviz`（關平面圖、開 sim 的 scene_walls/scene_stairs AABB 輪廓，中心 (0.5,1.4)）。
  U 型 z 偏差 = 一直存在的系統性 +0.12 m（舊版也有，1 樓平地就開始往上漂），高度圖 ±0.2 m 刻度讓它看起來大。
  用戶要求換回三層樓 → 停 U 型（part2 停在 29 趟：28 到、1 跌倒），三層樓新版 legodom 重開（不設趟數），log `launch_stair_usd_legodom_fix_2026-12-04.log`，rviz 回 `go2_odom_compare.rviz`。
- 12-04 用戶要換到 fire：三層樓新版那輪停在 2 趟（2/2 到）。fire 用 11-24 指令（`SCENE=fire ... ISAAC_SEM=1 GOAL="2.7,6.0,0.35;1.5,6.95,3.35" HIDE_GOALS=1 ... POSE=legodom`），
  log `launch_fire_legodom_fix_2026-12-04.log`。fire 沒有碰撞三角形檔，平面圖改用 sim 的 scene_walls/scene_stairs（aabbs.json）：
  rviz `~/isaac-sim-docker/go2_odom_compare_fire.rviz`（中心 (6.2, 6.6)、scale 50；建築 12.4 × 13.2 m）。

### 2026-12-04 — 導航不用 AABB：獨立節點 scene_perception_node.py（ROS 連接）
- 用戶決定：導航完全不讀 AABB，其他（真值語意、追蹤相機透明、rviz 輪廓、評估）保留；做成獨立 .py 用 ROS topic 連接。
- 為什麼獨立程序：樓梯地圖每幀 26 ms（本機；Orin 粗估 80–100 ms）放進 50 Hz 控制迴路會拖慢步態；腳步里程計 1.9 ms/步留在模擬裡（之後再拆）。
- 新檔 `isaac_sim_bridge/scene_perception_node.py`（主機 python3 + foxy）：
  in `/segmentation/filtered` + `/camera/depth_sync` + `/camera/pose_odom`（新）+ `/perception/robot_state`（新，JSON：stamp、episode、t、xy、yaw、pitch、feet_z、climbing、descend、hfov），同 stamp 湊齊才算；
  out `/perception/stairs`（新，JSON：sub_goal、state、target、summary）、`/perception/height`（新，32FC1 機身周圍 ±3 m、5 cm，格式同 /elevation/height：frame_id "world;cx;cy;res"）。
  樓梯地圖（建圖 + 決策）整套放節點：StairMap 合併依賴「正在走哪段」、決策會標記走過，拆開不安全。不在爬樓時也持續建圖（原本只有爬樓時才更新）。
  高度格：世界（里程計）座標 60×60 m，每格存最後一次看到的那幀最高點，5 s（模擬時間）沒再看到就忘；點只取相機上方 0.5 m 以下、腳下 1.5 m 以上。
  `hazards_from_grid` / `nearest_hazard`（照 nav_ros_io 的 elevation 版：鄰格 0.1 m 內高差 > 0.28 m = 牆或落差）給 viplanner_control import。
- `viplanner_control.py`（備份 scratchpad `bak/viplanner_control.py.bak_20261204`）：新開關 `VIPLANNER_SCENE_SRC=perception`（`run_stair_usd.sh` 的 `SCENE_SRC`，備份 `bak/run_stair_usd.sh.bak_20261204`），
  需 `GUIDANCE=perception` + `M2F=ros`。導航讀的 aabbs 全改走 `_nav_aabbs` / `nav_aabbs`（此模式 = 空 list）：牆、欄杆、樓梯方塊、邊緣虛擬牆、中線、Stair A、5 個逐幀迴圈；
  aabbs 只剩真值語意（aabbs_stair_a_blocked）、追蹤相機、rviz。避牆改 `/perception/height`（落差 = 邊緣虛擬牆的處理）；on_stairs = 節點 state == walk；額外 4 相機關掉。
  每幀發 robot_state 後最多等 0.3 s 拿同幀回覆（模擬時間不前進），沒有就用最新的。`/camera/pose_odom` = 真值相機位置 + (腳步里程計 − 真值) 機身位置差，姿態同 IMU。
- 離線測試：合成牆/落差，距離與方向正確、5 s 後清空；格子+hazard 11 ms。
- 首次 live（`launch_3f_scene_percep_2026-12-04.log`，節點 log `isaac_sim_bridge/scene_perception_node_2026-12-04.log`，
  指令 `SCENE=stair_usd ROBOT=growin M2F=ros ISAAC_SEM=1 GUIDANCE=perception SCENE_SRC=perception HEIGHT=odom MAX_STEPS=8000 PHYSICS_HZ=500 CONTROL_HZ=50 POSE=legodom CHASE_DIST=1.6 CHASE_HEIGHT=0.9`）：
  節點每幀平均 9.7 ms。第一段樓梯偵測到並爬上 2 樓平台（~1700 步）；樓梯口推擠打滑時腳步里程計水平漂 0.48 m（hybrid 版同時段約 0.13 m）；
  之後在平台換段混亂（目標換來換去、一度往下走 pitch −31° 觸發 back）—— 和 10 月 stair_map 在平台的老問題相同。
- 12-04 修正前 4 趟：2 到 3F（4188 / 3867 步）、2 趟 8000 步逾時（AABB hybrid 版成功中位約 3000 步）。
  用戶：「在上第二個平台前它會太早轉彎導致卡在欄杆上」。查 log：第 3 段樓梯（#17）從下面看方向 (0,+1)、中線 x≈3.4–3.5（真值 3.4），
  爬到上半段後斜角/局部觀測（看到平台和第 4 段）把方向帶歪成 (−0.4,+0.9)、中線在頂端被拉到 x≈2.1 = 兩段間欄杆（x 1.92–2.4，伸出到 y 3.42，
  平台 y 3.24–5.24 深 2 m）→ 走的路貼著欄杆、頂端斜切撞欄杆末端。第 1 趟第 2 段也是中線偏 0.7 m 往欄杆側。
  修 `stair_map.py`（備份 scratchpad `bak/stair_map.py.bak_20261204`）：正在走（phase walk）的那段不再更新方向/中線/寬/斜率，只用方向差 <14°（`WALK_DIR_TOL` 0.97）
  的觀測延長範圍；`EXIT_MARGIN` 0.3 → 0.6 m。只重開節點（樓梯地圖在節點裡，sim 不用重開）；第 5 趟中途重開節點（地圖清空），修正版從第 6 趟起算。
- 12-04 `EXIT_MARGIN` 0.6 改回 0.3：用戶「上平台後都會走到要撞牆了轉彎，之前它都不會」— log：第 6 趟平台上走到 y 4.34（後牆 5.24，front_clear 0.43）、2F front_clear 0.87 才換段
  （0.6 + 要持平 4 tick 會再衝一段）。撞欄杆末端的根因是中線歪，已由「走的那段鎖中線」解決。第 6 趟中途又重開節點，鎖中線 + 0.3 從第 7 趟起算。
- 12-04 「快撞到牆才轉」續：持平條件 4 tick → 1 tick（第 8 趟最深 y 4.51 → 4.19，離後牆中心 ~1.05 m）；第一段頂端被多估 0.26 m（s_hi 3.5 vs 3.24，平台邊緣像素標成樓梯）
  → `EXIT_MARGIN` −0.3（接近估計頂端且持平就算）；用戶仍說「還是很晚彎」→ 新增「腳高到這段頂端高度一階內（`TOP_FEET_TOL` 0.25 m）且離估計頂端 ≤0.5 m（`TOP_NEAR_END`）」
  就算走完：在最後一階就開始轉（頂端高度 = 平台高度，不受平台像素影響；機身持平要到超過最後一階 ~0.35 m，轉身再滑 ~0.5 m）。log 摘要加印每段 s 範圍。
- 12-04 腳高判斷撤掉：第 10 趟在平台邊緣（y 3.47）就算走完，平台另一側還沒看清楚，挑到第一段上的雜訊段（對準點 (2.90, 2.75)）→ 走回第一段往下、卡 7000 步逾時。
  用戶「在平台要上階梯的時候會太晚」：對準點在入口前 0.8 m，2 m 深平台上離後牆只剩 1.2 m → `APPROACH_DIST` 0.8 → 0.6（仍離欄杆末端 ~0.4 m）。第 11 趟起算。
- 12-04 改成錄資料離線分析（用戶決定）：`training_data/tools/record_scene_percep.py`（每幀一個 npz：filtered 語意、gt 語意、depth_sync、pose_odom、pose 真值、robot_state、節點回覆）
  → `training_data/scene_percep_rec/3f_2026-12-04/`（~1 幀/s、~210 KB/幀）；`training_data/tools/scene_percep_offline.py`：從 collision_tris 取 Stair_Flight1–4 真實尺寸，
  四種組合重放（A M2F+里程計 / B gt+里程計 / C M2F+真值位姿 / D gt+真值位姿），比對方向、中線、頭尾、高度與假段數；一趟 4 s。
  節點的單幀處理抽成 `frame_points` / `stairs_step`（節點與離線共用；執行中的節點沒重開，行為相同）。
  第 12 趟前半初看：第 1 段頂端多估 0.26（A）/ 0.37 m（D，演算法本身）；第 2 段 A 中線 0.35 m、頂高 +0.48 m，D 0.04 / 0.11 m（M2F 造成）；假段 A 4、D 2。
- 12-04 完整離線分析（第 13–17 趟，`training_data/scene_percep_offline_2026-12-04.txt`；錄製期間節點版本 = 鎖中線 + EXIT_MARGIN −0.3 + APPROACH_DIST 0.6）：
  第 12–17 趟只有第 15 趟到（4126 步），其餘 8000 步逾時（13、14、17 都爬到 3F）。
  地圖準確度（5 趟平均）：D（gt+真值位姿）方向 1.4–2.2°、中線 0.19–0.28 m、頂端多估 0.13–0.26 m、假段 3.0/趟；
  C（M2F+真值位姿）頂端多估 0.29–0.65 m、假段 5.8；B（gt+里程計）第 2–4 段中線 1.6–2.4 m（里程計漂移：第 16 趟 7.67 m、第 17 趟 3.96 m）；A 假段 10.4。
  失敗鏈：(1) 第 16 趟走完第一段後直線走向第二段對準點，擦到兩段間欄杆末端 (2.31, 3.55) 卡死 900 幀；高度格有看到欄杆（28 格、最近 0.33 m），
  避牆推力與目標方向抵銷；腳一直踏 → 里程計 x 漂 1.4 m+、地圖與目標跟著歪。(2) 第 14 趟到 3F 後真實位置在終點 0.15–0.5 m 內打轉 400 幀，
  但里程計 y 漂 0.75 m（到達判斷用估計值），以為還差 ~0.9 m。根因同一個：卡住推擠 → 打滑 → 漂移。
  建議：① 感知版比照 hybrid，平台上跟 ViPlanner 路徑繞障礙、只有 walk 或離子目標 1.5 m 內才直線；② 減少 M2F 造成的頂端多估與假段；③ 推擠打滑（里程計）。

## 2026-12-08 感知版平台上改跟 ViPlanner 路徑（導航第 1 項）
- `viplanner_control.py`（備份 scratchpad `bak/viplanner_control.py.bak_20261208`）：`_path_guided = GUIDANCE == "hybrid" or _SCENE_PERCEP`；
  SCENE_SRC=perception 時比照 hybrid：只有 on_stairs（節點 state = walk）或離 planning_goal < 1.5 m 才直線對準，其餘用 ViPlanner 路徑第 20 點。
  原因：直線走向下一段對準點會穿過兩段間欄杆末端（12-04 第 16 趟卡 900 幀）。GUIDANCE=full / 舊 perception（無 SCENE_SRC）行為不變。
- 舊版基準（同節點 v6，第 12–45 趟）：34 趟到達 8（約 24%），多數在第二平台欄杆端卡到 8000 步。
- 新跑：`~/isaac-sim-docker/launch_3f_scene_percep_2026-12-08.log`、節點 log `isaac_sim_bridge/scene_perception_node_2026-12-08.log`、
  錄製 `training_data/scene_percep_rec/3f_2026-12-08`。注意 `run_stair_usd.sh` 預設 ROBOT=leo，要帶 `ROBOT=growin`（第一次重啟漏掉，已重開）。
- 腳步里程參考論文 CAPO（arXiv 2602.17393，開源 github.com/ShineMinxing/CAPO-LeggedRobotOdometry）：可借觸地點位置錨定（式 6–7）與
  落地高度吸附支撐面（式 11–13）；論文無打滑偵測，要自己加閘門。待做。
- 同日追加（user：「為什麼它一開始會往左轉才想上樓梯」）：開場前幾幀地圖空（一段要 CONFIRM_HITS=3 次才確認），節點給 search 子目標＝左 100°、1 m，
  控制端朝它走 → 往左 0.7 m；確認後地圖中線 x=3.1（真 3.4）又偏左。改：(a) `stair_map.py` 新狀態 look：reset 後前 `LOOK_TICKS`=5 次 update 無候選就原地站著；
  (b) `viplanner_control.py`：GUIDANCE=perception 且爬樓中 state 為 look → vx=wz=0，search → vx=0、wz=+0.5（原地左轉，符合原設計「原地轉一圈」）。
  備份 `bak/stair_map.py.bak_20261208`。上一版（只有第 1 項）log 改名 `_v1`。
- 同日追加（user：「它一上樓梯就開始往左偏」）：根因＝每趟第一幀的深度圖是 reset 前的畫面（舊錄製每趟第一幀中位 2.2 m 或 inf，下一幀 1.15 m），
  節點用新位姿投影後，在第一段前幾階上方造出 0.5–0.9 m 高的假方塊（x 3.13–3.78, y −0.25–0.20）；相機看不到那麼近，5 s 內不會被覆蓋，
  hazard 推力把狗往左推（DIAG sign-flip：ViPlanner wz −0.35 → 最終 +0.64）。也可能是部分假段來源。
  改 `scene_perception_node.py`（備份 `bak/scene_perception_node.py.bak_20261208`）：換集的第一幀不進地圖和高度格，回覆 state look。
  離線重播確認假方塊消失，最近障礙變成樓梯右側真牆（1.2 m 外）。上一版 log `_v2`。
- 同日追加（user：「它又是一樣要走到很接近牆壁才會轉彎」）：錄製看第一平台，機身俯仰從頂階後 0.7 m 才由 26° 降到 6°，
  walk 結束時 base 已在平台 0.63 m（頂階 y 3.24 → base 3.87），停在離後牆 1.2 m（相機 0.7 m）。`stair_map.py`：
  新 `EXIT_PITCH`=15°，過了 s_exit+EXIT_MARGIN 且 |pitch|<15° 就結束（原 level_ticks≥1＝6°）；`on_steps`（blind 判斷）門檻也改 15°，
  否則 6–15° 之間會進 blind 再往前走 1 m。離線重播第 1 趟：結束點相機 y 4.38 → 4.00，直接進原地搜尋。上一版 log `_v3`。
- 同日追加（user：「現在變成太早彎」）：15° 時 base 停在 y 3.6（頂階 3.24），後腳還在頂階、貼著兩段間欄杆末端；
  第二段從斜角看方向偏 13°（真值語意也一樣），中線在 x 1.9（真 1.0），approach 擠欄杆。`EXIT_PITCH` 改 10°（預估 base ~3.7 結束）。
  試過「接近平行（30° 內）的段對齊已走段方向」：12-04 第 13–17 趟 D 模式角度 1.7→1.2°，但第 3/4 段中線 0.27→0.40、0.25→0.33 m，沒有用，已撤掉。
  上一版 log `_v4`。
- 10° 版（log `_v5`，錄製移到 `scene_percep_rec/3f_2026-12-08_exit10`）：第 1、2 趟都到達（5420 / 3998 步），第一平台 base 停在 y≈3.84 原地轉，第二段入口 (0.92,3.86) 正確。
- 同日追加（user：「我希望它從樓梯上平台在平台上走得是一個圓弧，然後自然的銜接下一個樓梯」）：
  事實：走完第一段時下一段在背後看不到（原地轉 ~170° 才出現），所以圓弧要在還沒看到下一段時就開始。
  `stair_map.py`（備份 `bak/stair_map.py.bak_20261208b`）：走完一段（exit 條件）記下 exit_pose；沒有候選時進新狀態 `arc`：
  往平台較寬一側走半橢圓（`ARC_HALF_SPAN` 1.2 m＝折返兩段中線距一半、深度＝前方平地 − `ARC_WALL_MARGIN` 0.75、上限＝半寬），
  子目標＝橢圓上前方 `ARC_LOOKAHEAD` 0.7 m；途中一出現候選就接 approach/walk；走完半圈還沒有 → search。
  `scene_perception_node.py`（備份 `bak/scene_perception_node.py.bak_20261208b`）：`level_room()` 用高度格量左右/前方平地：
  遇到看過的高低差才停，沒看過的格跳過；左右整條沒看過算開放（第一段頂端時平台左半從沒入鏡、右邊牆有看到 0.85 m），前方量到最後看過的平地。
  `stairs_step(..., grid)` 把它傳給 `update(room_fn=)`；viplanner_control 內建 perception（無 room_fn）行為不變。
  離線（10° 版錄製第 1 趟）：第一平台往左、深 0.80、半寬 1.20，橢圓頂 y 4.4（牆 5.24），終點 (1.14,3.61) 接第二段中線 x 1.0。上一版 log `_v5`。
- 圓弧版實測（log `_v6`，錄製移 `scene_percep_rec/3f_2026-12-08_arc`）：第一平台航向 86°→−176° 連續轉、不停，5 s 後看到第二段接 approach；
  但斜看第二段中線算 x≈0.4（真 1.0），走到對準點 (0.31,3.82) 時航向 −155°，在入口前原地扭 ~100° 才爬（折角），也偏外牆。
- 同日追加（user：「不一定要走弧線，我只是希望它走得自然」）：approach 改成沿中線追蹤：朝流向前進且還沒到對準點時，
  子目標＝中線上機身投影再往前 `PURSUIT_AHEAD` 0.8 m（不超過入口），弧形切入中線，不先到點再轉。圓弧保留。
- 追蹤版實測（log `_v7`）：圓弧仍 1.2/0.9（base 深到 y 4.53），之後看到第二段但中線算在 x 0.2→−0.06（真 1.0，從遠側斜看）；
  而且追蹤條件寫成 s_r < s_entry − APPROACH_DIST，一越過就退回對準點 → 在入口前原地轉。
- 同日追加（user：「它圈繞的太大了」）：`ARC_HALF_SPAN` 1.2→0.9、新 `ARC_MAX_DEPTH` 0.6（離線：頂點 y 4.16，終點 (1.51,3.57)，離欄杆角 0.44 m）；
  追蹤條件改 s_r < s_entry（到入口前都沿中線追蹤）。
- 同日追加（user：「我希望它走得方式要跟aabb一樣」）：hybrid（AABB）在平台上＝頂端就知道下一段對準點，>1.5 m 走 ViPlanner 自己路徑繞欄杆，
  ≤1.5 m 直線；平台上關掉避牆轉向（`_wall_steer`），轉向死區 10°。感知版改成一樣：
  `stair_map.py` 圓弧拿掉，改 `predict` 狀態：走完一段沒候選 → 預測下一段對準點＝exit 點往較寬側 `NEXT_SPACING` 2.4 m（受左右平地限制）
  ＋沿原方向 `NEXT_AHEAD` 0.25 m，當 sub_goal 給 ViPlanner；看到真的就換掉；到點（0.5 m）還沒看到 → search。
  離線：第一平台預測 (0.88,3.80)，真對準點 ~(1.0,3.84)。`viplanner_control.py`：SCENE_SRC=perception 時 `_wall_steer` 與轉向死區比照 hybrid。
  沿中線追蹤（PURSUIT_AHEAD）保留。上一版 log `_v8`。

## 2026-12-08 模擬啟動檔搬進 viplanner2/sim_launch（user：「把有關於現在我再跑得視覺語意機器狗有關的程式都幫我整理到 viplanner2」）
- 決定（user 選）：搬進來、不留 symlink；資產（growin USD 171 MB、Stair.usdc）不搬。Python 程式原本就都在 viplanner2。
- 從 `~/isaac-sim-docker` 搬：`run_stair_usd.sh`、`cyclonedds.xml` → `sim_launch/`；`home/open_scene_stair_usd.py`、`open_scene_stairs.py`、
  `open_scene_fire.py` → `sim_launch/scenes/`；`go2_odom_compare{,_ushape,_fire}.rviz` → `sim_launch/rviz/`。說明 `sim_launch/README.md`。
- 跟著改的路徑：`run_stair_usd.sh` 的 SCENE_ENTRY（容器內 `viplanner2/sim_launch/scenes/...`）與 cyclonedds 掛載；
  `~/isaac-sim-docker/run_isaac_sim.sh`（stairs 場景與 cyclonedds）、`run_combine.sh`（cyclonedds）、`nav_stack/run_nav.sh`、
  `training_data/collect_multicam_then_train.sh`、`training_data/tools/run_ghost_test.sh`（cd 到 sim_launch）、`viplanner_control.py` 開頭註解。
  三個 run 腳本原版備份 scratchpad `bak/isaac-sim-docker_20261208/`。launch log 仍寫在 `~/isaac-sim-docker/`。
- 場景腳本用絕對路徑 `/home/isaacsim/viplanner2/isaac_sim_bridge` 載入控制，搬家不影響；已用 docker exec 確認容器看得到新路徑。
  其他 rviz（seg overlay 等）、lab/collapsed 場景沒動。

## 2026-12-08 — T3 消防訓練大樓場景（`SCENE=t3`）
- 場景：`~/Downloads/T3_training_site.usda`。單位公尺、Z 軸朝上。
  - 1F/2F/3F 樓板頂 z 0.15/3.35/6.55。
  - 主棟 x 0–10、y −12–0；附棟 x 10–15。
  - 三座樓梯 A（U 型）、B（直梯，1F→2F）、C（附棟折返梯）。
  - 網格依材質合併，所以分類用材質：M_07 樓梯、M_01/M_29 地板、M_03/M_05 門。
- `sim_launch/scenes/open_scene_t3.py`：
  - 門扇在門洞裡、而且有碰撞，所以全部停用（＝門打開）。
  - 預設只開場景（用戶要求：整套跑太卡）：保留檔案原有的日光＋天空光，每層天花板下每 3 m 放一顆 SphereLight（共 39 顆）。
  - `T3_DOG=1` 才放狗並呼叫 run_walk：起點在 B 梯南門外，目標是 2F 平台。
- 放狗的跑法卡在 run_walk 播放前關非同步渲染那一步（kit 100% CPU 兩小時，症狀同 2026-10-21）。
  - 改成用 kit 參數在啟動時就關（`--/app/asyncRendering=false`），結果 Hydra 建相機時直接崩潰（HdxFreeCameraSceneDelegate），已改回。
  - 放狗的卡死還沒解決。
- 同日加相機導覽（用戶要求，只看不存圖）：
  - 路線寫在 `sim_launch/scenes/t3_tour.py`（純 numpy，可離線對牆檢查）。
  - 走法：外圍繞一圈（半徑 22 m、高 10 m，30 s）→ 從 1F 鐵捲門（x 5.15–8.62）進大廳，在 (7.2,−6.5) 原地轉一圈 → 出鐵捲門、改由 B 梯南門上 2F → 從平台西門進 2F，在 (7.75,−7.5) 原地轉一圈。全程約 92 s，循環播放。
  - `open_scene_t3._tour`：每次 app update 依實際時間設定相機位姿，不播放 timeline（避開播放時切換非同步渲染的卡死問題）。
  - `T3_TOUR=0` 關掉導覽；`run_stair_usd.sh` 會把 `T3_DOG`、`T3_TOUR` 傳進容器。
- 同日改成「每個角落都要」，樓梯加燈：
  - `sim_launch/scenes/t3_tour_plan.py`（在主機上跑，約 30 s）規劃路線，寫進 `t3_tour_route.json`。
  - 規劃方法：
    1. 讀 usda 的三角面，門扇除外，切成 0.1 m 體素。
    2. 可站格：上方 1.9 m 淨空、離牆 0.2 m（最窄的門 0.76 m）、面寬 ≥ 0.4 m。相鄰 0.2 m、高差 0.3 m 內可走，樓梯因此自動連通（踏板前緣會留一格空隙）。
    3. 每層以眼高（1.6 m）的內牆面為目標，貪婪挑視點，直到各層 ≥97% 的牆面看得到：1F 7、2F 14、3F 10 個。
    4. 依樓層用最短路徑串起來（貼牆加權），全程約 7.5 分鐘：外圍繞一圈（高 15 m 看得到屋頂）→ 各視點原地轉 8 s。
  - 樓梯燈：沿每座樓梯每 1.5 m 放一顆燈，共 30 顆（位置也寫在 json）。
  - 到不了的地方：
    - 屋頂：3F 往上的梯段直接撞進屋頂板，檔案沒有開口。
    - 1F 小房間 x 3–4.7、y −4.2..−0.4：門開在 A 梯下方。
    - 2F 東側 x>10.4 的外緣。
  - 除錯紀錄：
    - 一開始把「面夠寬」建立在「離牆夠遠」之上，等於離牆要 0.5 m，樓梯井和窄門全被擋掉。改成用頂面判斷寬度。
    - 地面（z 0.0）不算 1F，否則視點會跑到建築外面看外牆。
- 同日放狗（`T3_DOG=1`）：
  - **卡死**：`run_stair_usd.sh` 在 `SCENE=t3` 時只加 `--/exts/isaacsim.core.throttling/enable_async=false`。
    - 這個擴充原本啟動時打開非同步渲染、播放時再關，加了這個參數就不會去切換它（kit 預設本來就是關）。
    - 加上之後不再卡死。
  - **很慢**（約 4 fps）：`camera_semantics_lab.classify_world_points` 拿每個像素跟 T3 的 2477 個方塊逐一比對，一次 replan 光 gt_sem 就要 1043 ms。
    - 改成 3D 格子索引（0.5 m，每格列出重疊的方塊，-1 補齊），全部像素一次比對。
    - 結果跟原版逐像素相同（取清單中最後一個包含該點的方塊），已用隨機點離線驗證。
    - 離線 20–30 ms；sim 裡 gt_sem 120 ms（主執行緒和 ROS 執行緒搶 GIL）。備份在 scratchpad `bak/camera_semantics_lab.py.bak_20261208`。
  - **現況**：約 10 fps，跟 3F 一樣。每次 replan 仍要卡 ~0.5 s，主要是同步等 M2F（230–330 ms），3F 也是如此。
  - **導航**：狗從起點往左偏，鑽進鐵捲門到 1F 大廳 (7.5,−10.6)。B 梯在 x 8.67 的隔牆後面，地圖看到梯段，但 approach 點 (9.01,−11.39) 在牆後，於是卡住原地轉。
- 同日再加速（user：「我還想更快」），起點 4.4 fps → 16.6 fps：
  - 加 `M2F_ASYNC=1`（11-03 就有的選項）：不等這一張的 Mask2Former 結果，用最新回來的那張。
  - `SCENE_SRC=perception` 原本每次 replan 最多等 0.3 s 拿感知節點的回覆。改成 `M2F_ASYNC` 時一起不等，取最新的回覆。
    - 節點要等 M2F 結果才能回，等於又被 M2F 卡住，guidance 一項就 200 ms。
  - `M2F_ASYNC` + `ISAAC_SEM`（且沒在收資料）時，方塊語意只在 M2F 還沒回結果時才算（`_lazy_box_sem`）：gt_sem 從 110 降到 3 ms。
  - 結果：replan 128–163 ms，平均每格 60 ms，最長約 200 ms。
  - 備份：`viplanner_control.py.bak_20261208_t3`（scratchpad bak/）。
  - 代價：語意晚一個 replan（約 0.1–0.2 s），而且每次跑的結果不能完全重現。
- 同日（user：「燈拿掉只要原本的，狗拿掉」）：我加的燈改成 `T3_LIGHTS=1` 才加，預設只用檔案原有的日光＋天空光；重開只有場景＋導覽相機，主機上的感知節點已停掉。
- 同日導覽改走 fire 的路線（user：「這個場景其實跟 fire 是同一個」）：
  - `t3_tour_plan.py --route fire` 產生 `t3_tour_route_fire.json`。
  - 路線：外圍繞一圈 → 西側 1F 門（x 0.47–1.43，對應 fire 的南入口）→ U 型 A 梯上 2F → 2F 14 個視點走一圈（只走不轉）→ 回 A 梯頂 → 下樓 → 原門出去。全程 129 s，循環播放。
  - fire.usd 尺寸不同（級高 0.19、U 梯在 x 3.2–5.8），只是格局對應，沒有座標換算。
  - `T3_TOUR=fire`（預設）/ `all`（舊版走遍三層）/ `0`。
- 同日場景換成 `~/Downloads/T3_training_site_windows_fixed.usda`（用戶修改版：只多 14 扇窗，框 M_04＋玻璃 M_13，掛在各樓層 Xform 下，其他不變）。導覽路線沿用，對新幾何檢查過沒有穿過窗戶。
- 同日場景換成 `~/Downloads/T3_training_site_plan_rebuilt.usda`（用戶重建版，結構完全不同）：
  - 內容：298 個 Cube＋4 個 Mesh；材質只有 Concrete/Steel/Glass/Ground；只有兩層（1F 0.15、2F 3.35，陽台到 y −15.1，天花板 6.4–6.55）。
  - 樓梯：U 型 `Stairs/CS03_Main` x 2.4–5（有轉角踏步 Winder），直梯 `CS02_Backup` x 8.8–9.7。
  - 門洞直接開著，沒有門扇。南牆 y −12 有西門 x 0.6–1.4 和寬開口 x 5.6–8.6。
  - `open_scene_t3.py`：
    - `_mesh_class` 先依路徑分類：Stairs → stairs，扶手和欄杆柱 → fence；FloorSlab 和 Ground → floor；Ceiling → ceiling；Columns → pole。
    - 舊檔仍依材質分類。
    - AABB 和語意標籤也處理 Cube。
    - 放狗的預設改成西門外 → U 梯頂 2F。
  - `t3_tour_plan.py`：`load_tris` 支援 Cube（自身的 translate+scale；這幾個檔案的 Xform 都沒有變換）。fire 路線位置改成西門和 U 梯頂 (1.8,−4.9)。
  - 重新規劃：fire 101 m / 120 s；all 為 1F 6 個＋2F 17 個視點，306 s。導覽外圈中心改到 (5,−7)。
  - 主機的 Isaac python（GLIBC 2.34）在這台跑不了，容器的 python.sh 沒有 pxr，所以這次是直接解析 usda 文字。
- 同日場景換成 `~/Downloads/T3_training_site_main_stairs_fixed.usda`：
  - 內容：第一版 `T3_training_site.usda`（沒有窗戶那版）的 1F→2F 主梯，改成 `Floor1F/CS03_Main_1F_to_2F` 15 階（M_07）。
    - U 型：第一段沿 y −7.17..−6.21 往 +x，平台 x 4.04–5，第二段沿 y −5.62..−4.66 往 −x，上到 2F 西端。
  - 規劃器的面寬檢查，高度容差從 0.2 放寬到 0.3 m。
    - 原因：新梯級高 0.21 m，切成體素後有時變成 3 格，平台兩側被判成不可站，U 梯斷掉。fire 路線因此繞到外面走 B 梯。
    - 放寬後 fire 路線改走新 U 梯（110 m / 128 s）；all 路線 202 m / 452 s。
    - 新梯較窄，有約 2 s 離牆 0.1–0.2 m，但沒有穿牆。
  - 戶外燈（user：「戶外燈幫我開強一點」）：檔案自帶的 Sun / Dome 乘 `OUTDOOR_LIGHT_GAIN` 2.5（Sun 2500→6250，Dome 600→1500）。可用 `T3_LIGHT_GAIN=` 調整。
  - 放狗預設、導覽外圈中心 (7.5,−7.5)、天花板燈都回到第一版建築（三層＋附棟）的設定。
- 同日場景換成 `~/Downloads/T3_training_site_main_stairs_windows_fixed.usda`（＝加窗版＋新 U 型主梯，主梯位置與 main_stairs_fixed 相同；main_stairs_fixed 檔已不在 Downloads）。兩條路線用新檔重新規劃：fire 114 m / 131 s，走新 U 梯；all 204 m / 454 s；都沒有穿牆。
- 同日把導覽相機換成狗（user：「把相機換成狗，rviz 也要同步換，路線一樣」）：
  - `t3_tour_plan.py --route fire` 另外產生 `dog_waypoints`（77 個）：
    - 路線：西門外雨遮 (0.95,−14) 出發，先在地面繞建築一圈（DOG_LOOP，離建築約 1.5 m）→ 接相機那條路線。
    - 平地每 2.5 m 一個點；樓梯只留梯前和梯頂（跟 fire 的 GOAL 做法一樣），z ＝樓板＋0.35。
  - `open_scene_t3.py` 放狗模式預設讀這份 waypoint，起點朝南（−90°）。
  - RViz：新增 `sim_launch/rviz/go2_odom_compare_t3.rviz`（從 fire 複製，視角中心 (7.2,−7.4)，Scale 40）。舊的 rviz2（go2_odom_compare.rviz）已關掉，改開這份。
  - 指令：`SCENE=t3 T3_DOG=1 ROBOT=growin M2F=ros M2F_ASYNC=1 ISAAC_SEM=1 GUIDANCE=hybrid MAX_STEPS=30000 PHYSICS_HZ=500 CONTROL_HZ=50 POSE=legodom CHASE_DIST=1.6 CHASE_HEIGHT=0.9`。
    - log `launch_t3_dog_2026-12-08_v8.log`，約 17.5 fps。
- 同日改成直接上樓（user：「狗直接西門走進去，沿 U 型樓梯上二樓，終點在二樓中間，設一個目標點」）：
  - `open_scene_t3.DOG_WAYPOINTS`：
    - 西門內 (0.95,−10.5,0.5)
    - U 梯第一階前 (2.0,−6.7,0.5)
    - 終點 2F 中間 (5.9,−6.0,3.7)：離建築中心最近、最空曠的 2F 位置，在中心旁的房間。
  - 前兩個是輔助點，跟 fire 一樣用 `HIDE_GOALS=1,2` 隱藏；open_scene_t3 也照 fire 的做法把它們設成不可見。
  - 舊的整圈路線改成 `T3_DOG_ROUTE=loop` 才用。
  - 指令同上，加 `HIDE_GOALS=1,2`、`MAX_STEPS=8000`。log `launch_t3_dog_2026-12-08_v9.log`。
- 同日 v9：狗第 670 步到 U 梯口輔助點後，在梯口繞到第 4500 步都沒上梯。
  - 原因：planning_goal 在 (1.76,−6.69)（梯前 0.7 m）和 (2.56,−6.69)（第一階上）之間來回跳，航向一直反轉。
  - 改法（user：「先設一個看不到的目標點在樓梯口」）：
    - 梯口點移到第一段中線 (1.7,−6.69,0.5)。
    - 再加一個隱藏點在 U 梯平台 (4.5,−6.6,1.95)。
    - `HIDE_GOALS=1,2,3`。
  - v10 啟動時 kit 崩潰（HdxFreeCameraSceneDelegate::InsertPrim，在場景腳本執行之前）。同樣參數 v4–v9 都正常，應是偶發的啟動崩潰，之前那次可能也是。重開 v11 正常，第 765 步到梯口。
- 同日場景換成 `~/Downloads/T3_training_site_main_stairs_windows_walls_fixed.usda`：上一版再加 U 梯三面側牆 `Floor1F/CS03_SideWalls`（南 y −7.23、北 y −4.6、東 x 5.06）。
  - 側牆材質是 M_00（柱子的材質），原本會被標成 pole；`_mesh_class` 加路徑規則，改標 wall。
  - 兩條相機路線重新規劃，都沒有穿牆。
  - v11（沒有側牆那版）狗到第 6000 步仍卡在第一階附近 (2.9,−7.1,z 0.6)，往第一段南側沒牆的那邊偏。
  - 換新檔後重跑 v12（log `launch_t3_dog_2026-12-08_v12.log`）。
- 同日 v12：狗在 U 梯口繞圈，planning_goal 在 (1.76,−6.69) 和 (2.56,−6.69) 之間跳。
  - 根因：`viplanner_control` 建虛擬護邊（edge strips）時，把樓梯分群用的 `_aabbs_adjacent` 只看 XY 不看高度。
    - 新的 1F→2F U 梯和同位置的舊 A 梯 2F→3F、3F→屋頂（Floor2F/3F Part_*）被併成一段「樓梯」。
    - 這段外框 y 比 x 長，護邊條就放在 x 2.32–2.42、y −7.17..−4.5，正好橫在 U 梯入口。
    - `_los_blocked(target_box, min_inside=0.0)` 判定擋住 → 改瞄入口前 0.8 m 的 approach 點（狗已在 out<0.5 範圍內 → 往回走）→ 來回反轉。
  - 改法：沒改程式，用既有的 `EDGE_GUARD=0` 關掉虛擬護邊（U 梯南、北、東三面已有真牆）。
  - v13（log `launch_t3_dog_2026-12-08_v13.log`）：第 1134 步到梯口，第 2457 步到平台。
  - 待辦：分群時要加高度條件（像 `_flood_flight` 一樣限制 0.4 m），三樓場景的疊層梯也會受影響。這是共用程式，還沒改。
- v13 結果：第 2457 步到平台後卡住，第 8000 步超時。
  - DIAG 顯示真實位置一直停在平台 (4.3,−6.7,z 1.75)，頂著東牆。
  - 腿里程計的 xy 誤差：到梯口時已有 0.84 m；頂牆時腳打滑也被算成位移，到第 4100 步誤差 3.1 m。
  - 導航以為狗已經穿過東牆到了 x 7–9，改去找 B 梯，所以一直出不來。
  - 另一個問題：在平台上沒有往北轉去接第二段。
  - 先改用模擬真值位置重跑（拿掉 `POSE=legodom`）看路線本身行不行：v14 log `launch_t3_dog_2026-12-08_v14_truth.log`。腿里程計漂移另外處理（可參考 CAPO 的落腳點錨定）。
- v14（真值位置）：第 1356 步到平台，約第 2100 步上到 2F。
  - 之後直接往終點走，走上舊 A 梯 2F→3F 那段（跟 U 梯同一塊平面位置，x 2.75–5），卡在 z 4.3。
  - 原因：終點房 x 5.06–6.84 在這段梯後面，要從它南側繞過去，從房間東門進。
  - 改法：加 2F 隱藏點，取規劃器最短路徑、每約 1.8 m 一個：(2.35,−6.95)、(3.76,−8.06)、(5.56,−8.69)、(7.26,−8.74)、(7.54,−6.95)。`HIDE_GOALS=1..8`。
  - v15 log `launch_t3_dog_2026-12-08_v15_truth.log`。

## 2026-12-09 — T3 放狗：終點改到 2F 空曠處
- v15（真值）結果：
  - 平台轉向第二段花了 4400 步（第 1595 → 6000 步；planning_goal 在第二段入口附近來回，fear 0.4–0.6）。
  - 2F 卡在 (4.95,−8.4)，fear 0.9。
  - 2F 阻擋物是斜放的板子 `ScenarioProps/Part_02`（M_23，四角 (5.15,−7.9)(5.63,−8.98)(6.26,−7.53)(6.74,−8.6)，z 3.32–4.08）加上小道具 M_14 / M_19。從 U 梯上來到中心旁那間房，只剩 0.2–0.5 m 的縫。
  - 規劃器把那塊板當成坡道可以走上去，所以先前取的路點落在板上。
- 用戶選「終點移到空曠處」。`DOG_WAYPOINTS` 改成：
  - 隱藏點：門內、梯口、平台、第二段起點 (4.5,−5.15,2.46)、2F 梯頂 (2.35,−5.15)、(2.35,−6.95)
  - 終點 (3.6,−7.8,3.7)：A 梯 2F→3F 段南側的開闊處。
  - `HIDE_GOALS=1..6`、`MAX_STEPS=12000`，真值位置。log `launch_t3_dog_2026-12-09_v16_truth.log`。
- 同日（用戶）：場景換回三樓、狗換 go2、用腳步里程。
  - go2 原本沒有 `LEG_URDF`，所以沒有腳步里程。
  - 加 `fire_dog/go2_new/go2.urdf`：腿長、關節名與 fire_dog/go2.usd 完全相同。只在 `POSE/MC_POSE=legodom`、`HEIGHT=odom` 或 `LEGODOM_DUMP` 時才載入，其他 go2 跑法不變。
  - 第一次跑：估計的 xy 完全不動，z 每 100 步 +0.33 m。
    - 原因：`LegHeightOdometry.contact_force` 預設 200 N（growin 用的），go2（16 kg）著地腳實際 25/71/117 N（p10/50/90），永遠判定沒著地。
  - 用戶：「先用 aabb 跑」→ `GUIDANCE=hybrid`、真值位置。
  - 用戶：「腳步里程我要用到 go2 上，幫我調一版 go2 的」：
    - 用 `LEGODOM_DUMP=go2_up1` 錄 3F 上樓（log `launch_3f_go2_aabb_dump_2026-12-09.log`）。
    - 離線掃參數：scratchpad `go2_legodom_sweep.py`、`go2_forces.py`。
    - 其他 growin 專用值也要換：`FOOT_ROLL_RADIUS`（go2 腳是半徑 0.022 m 的球）、`LEG_TORQUE_LIMIT`（只在拿不到 effort 時用）。
- 同日（user：「rviz 的 seg 幫我調字體大小，有點太大了」）：`training_data/tools/seg_overlay_view.py` 加 `--font-size`（預設 14 不變；go2 相機 256×144，14 px 太大）。/go2/seg_rgbd 那個節點用原參數加 `--font-size 9` 重開，之後用戶要再小改成 7，log `training_data/tools/seg_overlay_rgbd_2026-12-09.log`。
- go2 腳步里程調參（離線 `go2_up1_ep1`：3F 上樓 25 m、爬升 +9.3 m，AABB + 真值跑 3603 步到 3F）：
  - contact_force：20/30/40/50/60/80 N 下的 xy 終點誤差 0.67/0.53/0.34/0.14/0.15/0.29 m。
  - still_vel 0.1：50 N 時 xy 0.09 m（最大 0.33）、z +0.19 m。
  - 腳球滾動修正（r 0.022）反而變差，0.45–0.73 m。
  - 定案：go2 `LEG_CONTACT_FORCE, LEG_STILL_VEL = 50.0, 0.1`，`FOOT_ROLL_RADIUS` 維持 0，`LEG_TORQUE_LIMIT` 45.4（只在拿不到 effort 時用）。
  - `viplanner_control` 新增全域 `LEG_CONTACT_FORCE / LEG_STILL_VEL`（預設 200 / 0.2，就是原本的值，growin/leo 不變），傳給 `LegHeightOdometry`。
  - 線上 `POSE=legodom HEIGHT=odom GUIDANCE=hybrid`（log `launch_3f_go2_aabb_legodom_2026-12-09.log`，`LEGODOM_DUMP=go2_live1`）：第 500 步 xy 0.24 m、z +0.05 m。
- 線上 go2 腳步里程結果（`go2_live1`）：
  - 第 1201 步 xy 0.27 m；第 1501→1801 步（第一個平台轉彎）跳到 0.60 m。
  - 第 2400–3700 步卡在 2F→3F 附近（真值 (2.0,0,z 4.8)，估計 y 偏 −0.6 m）。
  - 第 3700 步 xy 跳到 1.2 m，第 3866 步翻倒。
  - 離線比較：用 J·qdot＋一致性（LEG_JVEL 那條路）反而更差（xy 0.7–0.8 m、z +1.1–1.3 m），維持 FK 差分。
  - 漂移主要發生在平台轉彎；之後可試 CAPO 的落腳點錨定。
- 同日場景換成 `~/Downloads/T3_fire_training_building.usd`（用戶）：
  - 檔案：Blender 匯出的二進位 usdc；25 個 mesh，都是世界座標、沒有變換；沒有燈、沒有門扇。
    - 材質依部位命名：T3_Stair / Floor / Ground / Wall / Column / Beam / Parapet / Roof / Prop。
    - 主棟 x 0–25、y −12.3–0；2F、3F 往南延伸到 y −15.8；屋頂層 9.75（x 0–10）。
    - U 梯在 x 2.3–5、y −7..−4.8；x 9–15 還有樓梯。
  - `open_scene_t3.py`：
    - `T3_MAT_CLASS` 依材質名分類：Stair→stairs、Floor/Ground→floor、Wall/Beam/Parapet→wall、Column→pole、Roof→ceiling、Prop→static。
    - 檔案沒有燈時，自動加 Sun 2500＋Dome 600，再乘 2.5。
  - `t3_tour_plan.py`：
    - 規劃範圍 NX 320（x 到 29 m），INSIDE 改為 x 0–25.4、y −15.9–0.4。
    - fire 路線：南面西側開口 (2.0,−14)→(2.0,−11)→U 梯。
    - 二進位檔用 robot_usd conda 環境的 pxr 轉成 usda，放在 `~/.cache/t3_tour_plan/`。
      - 注意 stage 要存成變數：寫成 `Usd.Stage.Open(...).GetRootLayer().Export()` 一行串接時，stage 先被釋放，pxr 會 abort。
  - `t3_tour.py`：外圈中心 (12.5,−7.8)、半徑 28、高 18。從空中降到起點南方 4 m 再走進去（直接斜降會穿過 2F 延伸到 y −15.8 的樓板邊）。
  - 結果：fire 145 m / 166 s；all 340 m / 688 s。
  - RViz T3 設定中心改為 (12.5,−7.8)、Scale 30。
  - `DOG_*`（放狗設定）還是舊檔的座標，還沒改。
- 2026-12-09 T3 導覽：RViz 平面圖與路線（用戶）：
  - 新增 `sim_launch/scenes/t3_tour_rviz.py`（主機端執行），發布 `/t3_tour/plan`（MarkerArray，transient local）：
    - 每層（1F/2F/3F）的牆：地板以上 0.8–1.6 m 的實心 voxel。
    - 樓板輪廓。
    - 用 t3_tour_plan.py 的 voxel 計算，結果快取在 `~/.cache/t3_tour_plan/<name>_plan.npz`。
    - 整條路線也有發布（ns route），預設關閉。
  - 新增 `rviz/t3_tour.rviz`：俯視圖，中心 (12.5,−7.8)。
  - `open_scene_t3.py` 透過 kit 內建的 humble rclpy 以 10 Hz 發布 `/t3_tour/camera`：
    - 紅色箭頭（攝影機位置）。
    - ns walked：已走過的路線，邊走邊畫，從外圈結束後開始；黃色 1F、橘色 2F；每圈重來。
  - 視角：
    - 先做了後上方追蹤視角（T3_CHASE=1）。固定往後退 2 m 在西側窄走道會卡進牆裡，所以改用「路線上 2 m 前走過的點」再往上 1 m。
    - 用戶之後改要攝影機本身的視角、低一些：預設 T3_CHASE 關閉，眼高 T3_EYE 預設 1.2 m（路線檔原本 1.6）。
  - 啟動時偶爾出現的 Hydra crash（HdxFreeCameraSceneDelegate::InsertPrim，發生在腳本執行前）今天又出現 3 次，重試就好。
- 2026-12-09 場景換回 `~/Downloads/T3_training_site_main_stairs_windows_walls_fixed.usda`（用戶），RViz 路線同步：
  - `t3_tour_plan.py`：檔名以 `T3_training_site` 開頭時，自動套用 `TRAINING_SITE` 那組常數：
    - INSIDE x 0–15.2 / y −15.6–0。
    - 西門 (0.95,−14)→(0.95,−11)。
    - 外圈中心 (7.2,−7.4)、半徑 22。
  - 路線 json 多記 `usd`、`centre`、`orbit_r`。
    - `t3_tour.py` 讀 json 裡的中心和半徑。
    - `t3_tour_rviz.py` 預設讀 json 裡的 usd 畫平面圖。
    - 之後換場景只要重跑規劃，不用再手改常數。
  - 結果：fire 115 m / 141 s；all 208 m。
  - 平面圖節點預設不再發布整條路線（要看加 `--full-route`）。RViz 上只有攝影機走過的路線，邊走邊畫；從空中降下的那 6 s 不畫。
  - `t3_tour.rviz` 中心改為 (7.2,−7.4)、Scale 40。
- 2026-12-09 場景再切回 `T3_fire_training_building.usd`（用戶）：
  - 啟動時用 `T3_TOUR=0`，只開場景，不跑導覽攝影機，用戶自己看。
  - 重跑兩條路線規劃（fire 145 m、all 340 m），json 和 RViz 平面圖跟著這個檔。
  - `t3_tour.rviz` 中心改為 (12.5,−7.8)、Scale 28。
  - T3_TOUR=0 時用 `set_camera_view` 設開場視角，實測沒有生效，視窗仍停在預設位置。
- 2026-12-09 T3_fire_training_building 放 go2＋腳步里程（用戶）：
  - 目標點 1（隱形，HIDE_GOALS=1）：U 梯口 (1.9,−6.5,0.5)。
    - 第一段樓梯沿 y −6.8..−6.2 往 +x，從 x 2.6 起；平台 x 4.2–4.6；第二段沿 y −5.6..−5.0 往 −x，2F 在 x < 2.3。
  - 目標點 2：2F 出樓梯（面向西）左轉往南，到西側走廊底 (1.3,−8.0,3.7)，南邊是 y −8.4 的牆。
  - 進一樓的路線：南門在 y −11.6 牆上的 x 0.6–1.3，進門後是西側走廊 x 0.5–2.1。
  - 舊檔的 DOG_WAYPOINTS 改名為 `DOG_WAYPOINTS_TRAINING_SITE` 保留。
  - 指令：`SCENE=t3 T3_DOG=1 ROBOT=go2 M2F=ros M2F_ASYNC=1 ISAAC_SEM=1 GUIDANCE=hybrid POSE=legodom HEIGHT=odom EDGE_GUARD=0 HIDE_GOALS=1 MAX_STEPS=12000 PHYSICS_HZ=500 CONTROL_HZ=50`。
  - 狗一出生就翻肚，根因：
    - 這棟的 1F 樓板 `_1F_Floor_001`（z 0–0.15）延伸到 y −16，蓋過出生點。
    - START_FLOOR_Z 用舊檔的 0.10，狗腳一出生就有 3 cm 卡在樓板裡，PhysX 把狗彈翻。
    - 改成依檔案判斷，fire_training_building 用 0.15；修正後正常起步。
    - 改用真值位置也一樣翻，排除了腳步里程的原因。
  - 線上腳步里程：直線段估計值偏短約 10%（第 501 步 xy 0.47 m）。
  - 狗在目標點 1（樓梯正門口）前繞圈，兩個原因：
    1. go2 腳步里程步幅偏短：四份錄製資料（平地 t3fire_flat1、三層樓 go2_up1 / go2_live1），每 100 步估計距離都約是真實的 0.92–0.93。
       - 走到樓梯口時差 0.74 m：狗以為在梯前，其實貼著北側牆。
       - `viplanner_control` 新增 `LEG_XY_SCALE`（預設 1，可用 `VIPLANNER_LEG_XY_SCALE` / `LEG_XY_SCALE=` 覆寫），go2 設 1.08。
       - 離線比較：平地最大誤差 0.77→0.15 m；爬樓 0.33→0.46、0.33→0.36 m。
       - 線上：樓梯口漂移 0.13 m。
       - contact_force 怎麼調都解決不了平地這段（40–60 N 都是 0.75 m）。
    2. 導引的「太高台階往後推」規則（`_NUDGE_*`）：路點就在第一階前，往目標方向 1.2 m 內有上面幾階，目標被往回推 1 m，到 (1.15,−6.6)。
       - 狗明明目標在右邊卻往左走，離開範圍後目標又回來，就這樣一直繞圈（用戶描述）。
       - 修正：目標就是目前路點、且路點在狗所在樓層（路點 z 與腳底高度相差 < 0.6 m）時，不推。
       - 修正後第 706 步就到目標點 1。
  - 用戶要目標點 1 放在「樓梯正門口」：(2.15,−6.6,0.5)，在第一階 x 2.3 之前、梯面中線 y −6.6。
  - 結果（v7，log `launch_t3fire_go2_legodom_2026-12-09_v7.log`）：第 706 步到目標點 1，第 8946 步到終點（真值距離 0.42 m）。
    - 第 1400–7800 步卡在 U 梯平台（x 4.0–4.6、z 1.6–2.2），反覆轉向，約 6400 步才轉進第二段。
    - 腳步里程：平台上 xy 漂到 0.38–0.41 m，到終點時 0.31 m；z +0.14 m。
  - 平台加兩個隱形輔助點（用戶）：平台中間 (4.45,−5.95,2.1)、第二段第二階 (4.0,−5.3,2.45)，指令改成 `HIDE_GOALS=1,2,3`。
    - v8：各點到達步數 705 / 2454 / 2696，第 4816 步到終點（v7 是 8946 步）。
      - 平台段從約 6400 步縮短為約 2000 步。
    - 腳步里程：第 2401→3401 步（平台轉進第二段到出樓梯）xy 從 0.18 m 跳到 0.78 m，到終點時 0.81 m。
      - 估計位置判定已到終點，但真值距離 0.99 m。
      - 漂移還是集中在 U 梯平台轉彎（同三層樓那次）。
  - 平台轉彎漂移分析（離線重播 t3fire_go2_v7_ep1，每 100 步一窗）：
    - 誤差不是在轉向時累積，而是集中在「沒有腳被判定踩地」的窗：planted 只剩 56–74%，估計路徑比真實長 20–50%。
      - 這些窗都在上台階時：腳有受力，但沒通過垂直靜止檢查。
      - 這段期間延用上一刻水平速度 0.5 s，導致估計衝過頭。
    - 比較 7 份資料（T3 v7、平地、go2_up1×2、go2_live1×3）的平均最大 xy 誤差：
      - 原本 0.49 m。
      - 延用速度隨時間衰減（τ 0.15 s）0.41 m，其中 T3 那份 0.44→0.29 m（平地 0.15→0.26 m）。
      - 沒有腳踩地時改用受力超過門檻的腳 0.40 m，但 T3 那份 0.46 m。
      - 力最大的兩隻腳 0.53 m；空檔不動 0.83 m；hold 改 0.2 s 沒差。
    - 採用衰減：`LEG_CARRY_TAU`（預設 None 照舊），go2 設 0.15。
    - 線上 v9（log `launch_t3fire_go2_legodom_2026-12-09_v9.log`，`LEGODOM_DUMP=t3fire_go2_v9`）待結果。
    - v9 結果：各點到達步數 716 / 1937 / 2171，第 3472 步到終點（v8 是 4816 步）。
      - xy 漂移全程最大 0.32 m（v8 是 0.81 m），到終點時 0.23 m，真值距離 0.66 m。
      - 平地段稍差：第 401 步 0.17 m（之前 0.12 m），跟離線結果一致。

## 2026-12-15

- 用戶要「邊跑邊算準確率」，三種都要（成功率、腳步里程誤差、語意分割準確率）：
  - 新增 `training_data/tools/run_live_stats.py`：跟著 Isaac log 讀，統計每趟結果（REACHED / FELL / stopped）、步數、到幾個路點、結束時真值離目標多遠，以及腳步里程對真值的 xy / z 誤差。
    - 誤差取自每 100 步的 DIAG，算平均、最大、結束時三種。
    - 每趟結束就覆寫 `training_data/run_stats_<日期>.txt`。不用改模擬端程式。
  - 語意分割準確率沿用 `seg_live_accuracy.py`：/segmentation/raw（Swin-S query＋depth ICP＋geom uphr）對 /segmentation/gt，寫 `training_data/live_accuracy_2026-12-15.txt`。
    - 這個腳本固定比三路，另外兩路沒有在跑，顯示 0 幀。
  - 12-09 的 v9 那次（T3 fire、go2＋腳步里程、4 個路點）其實一直跑到 12-09 17:43，在第 20 趟第 1331 步卡死。
    - kit 吃 111% CPU 五天，log 不再增加，容器還活著。
    - 卡死前 19 趟中 18 趟到達（95%），1 趟 12000 步上限停在 3/4。
    - 到達的步數中位數 3252；結束時真值距離平均 0.50 m。
    - 腳步里程 xy 每趟最大值平均 0.26 m，最差 1.00 m（就是沒到的那趟）；|z| 最大 0.13 m。
    - 存在 `training_data/run_stats_2026-12-09_v9.txt`。
  - 12-15 同指令重開（log `launch_t3fire_go2_legodom_2026-12-15_v11.log`），兩個統計跟著跑。
  - 剛開始 50 幀：像素準確率 93.9%，但 T3 的樓梯 0%（91% 被認成 wall）。
- 注意：`pkill -f <字串>` 會連自己的 bash 一起殺掉（命令列含同字串，exit 144），改用 `ps | awk` 比對程式名。
- T3 準確率那輪（v11）切場景前的累計：5/5 到達，步數中位數 2980，結束真值距離平均 0.57 m。
  - 腳步里程 xy 每趟最大值平均 0.19 m（最差 0.22 m）。
  - 語意分割 2100 幀：像素準確率 66.6%、mIoU 53.7%、樓梯 IoU 23.6%。
  - 存成 `training_data/run_stats_2026-12-15_t3fire_v11.txt` 與 `live_accuracy_2026-12-15_t3fire_v11.txt`。
- 新場景 B14（用戶）：`~/Downloads/b14_isaacsim_release (1).usdz`。
  - 內容：scene_isaac.usdc＋129 張貼圖；Z 朝上、公尺；defaultPrim /root。
  - 只有一層：地板 z 0、天花板 2.7；範圍 x −30.3..28、y −40..7.4；沒有屋頂。
  - 兩座 U 梯通到 4.33 m 的小平台：
    - 東北：第一段 x 10.9–12.8 往 +y；平台 y 4.9–7.25、z 2.16；第二段 x 8.5–10.45 往 −y。
    - 南：第一段 x −1.5–0.45 往 −y；平台 y −39.9..−37.6；第二段 x 0.9–3.1 往 +y，接 2F 平台 x −1.5..3.1、y −34.5..−32.5。
  - 862 個 mesh 都有碰撞（三角網格），沒有 PhysicsScene；自帶燈：dome、distant，加 86 盞 rect / sphere / disk。
  - 有門扇，有碰撞，例如 B14_Glazing_*_door*_leaf、fardoor。
  - 新增 `sim_launch/scenes/open_scene_b14.py`（目前只開場景）與 `run_stair_usd.sh` 的 `SCENE=b14`；KIT_ARGS 跟 t3 一樣關 async。
  - 這次開場視角有生效：等 30 個 update 後再設。
  - 檔案用 robot_usd 的 pxr 唯讀檢查，沒有解壓也沒有修改。
- B14 導覽攝影機＋RViz 平面圖（用戶：跟之前一樣，外面繞一圈再進去，路線邊走邊畫）：
  - `t3_tour_plan.py`：
    - 新增 `use_profile(usd)`，依檔名套常數；t3_tour_rviz.py 也用它。
    - 新增 `B14` 設定：
      - 格網 600×490×80、X0 −31、Y0 −41。
      - LEVELS 1F (−0.1,0.1)、2F (4.25,4.45)；FLOORS 1F 0、2F 4.33。
      - 起點東側出口門內 (27.3,−0.85)，APPROACH (1,0)。
      - 外圈中心 (−1.1,−16.3)、半徑 45。
      - 輸出 `b14_tour_route.json`。
    - 新增 `pxr_tris()`：用 robot_usd 的 pxr 算每個 mesh 含父層 transform 的世界座標三角形，快取在 `~/.cache/t3_tour_plan/<name>_tris.npy`。
      - 原因：B14 有 971 個 prim 帶 transform，原本的文字解析不考慮 transform。
      - 名稱含 `_leaf` 的門扇略過。T3 的檔案照舊走 usda 文字解析。
    - 路線 json 多記 `approach`、`floors`。
  - `t3_tour.py`：從空中下降改依 json 的 `approach` 方向（預設南邊）。
  - B14 結果：一樓 48 個觀看點、二樓平台 1 個（東北梯）；走路 465 m，加原地轉圈，導覽全長 824 s。
    - 可到達的站立格 109504 / 165759；西側幾間小房間沒走到。
    - 規劃要 9 分鐘，大多花在 20 萬個三角形的 voxelize。
  - 新增 `scenes/tour_runner.py`：Isaac 端的導覽攝影機，跟 open_scene_t3 的 _tour 一樣，但沒有後上方追蹤視角，給 B14 用；T3 沒改。
  - `open_scene_b14.py`：停用 52 個門扇，跑導覽（B14_TOUR=0 改成自由視角，B14_EYE 預設 1.2）。
  - RViz：`rviz/b14_tour.rviz`（中心 (−1.1,−16.3)、Scale 12），平面圖節點用 `t3_tour_rviz.py --route b14_tour_route.json`。
  - 外面沒有地面 mesh，攝影機從空中降到東門外 4 m 再走進去。

- 2026-12-15 T3 換成 `~/Downloads/T3_fire_training_building 1.usd`（用戶「現在開 ... 1.usd，也一樣用鏡頭那些的」）
  - 跟 `T3_fire_training_building.usd` 逐 mesh 比對：25 個 mesh 的頂點數、世界座標範圍、材質名（T3_*）完全一樣，只有 prim 名的 `_001` 互換（例如 `_1F_Floor_001` → `_1F_Floor`、`_2F_Props` → `_2F_Props_001`）。
  - 程式只依材質名分類，`START_FLOOR_Z` 用檔名含 "fire_training_building" 判斷，所以只改 `open_scene_t3.py` 的 `T3_USD`；`t3_tour_route_fire.json`、RViz 平面圖快取沿用（json 的 usd 欄仍寫舊檔名，同幾何無妨）。
  - 啟動：`SCENE=t3 ./run_stair_usd.sh`（導覽 fire 路線 166 s 循環）＋`t3_tour_rviz.py --route t3_tour_route_fire.json`＋`rviz2 -d rviz/t3_tour.rviz`，截圖確認平面圖與黃色路線邊走邊畫。

- 2026-12-15 腳步里程偏差「更清楚直觀」的兩種看法（用戶選 Isaac 影子狗＋三軸偏差折線圖）
  - **Isaac 影子狗**（`viplanner_control.py`，`POSE=legodom` 時預設開，`ODOM_GHOST=0` 關）：洋紅色線框狗（機身框＋四腳＋朝向線）放在腳步里程估計的位置，紅線從真狗連到影子；每 3 步更新。
    - 第一版用 debug_draw 畫線，但 debug 線會畫進每台 RTX 相機（含機器狗相機）；那趟狗在平台 (3.9,−6.6) fear 0.9 卡 1800→2700+ 步。是否為影子線造成沒證實：v11（沒影子）同位置也曾 fear 0.97 卡 1400–1800 步。
    - 仍改用 omni.ui.scene 疊在 viewport 上（只是 UI，不進任何相機的 render product），確保不影響感知。重跑 v2（`launch_t3fire_go2_ghost_2026-12-15_v2.log`）：第 1 階沒爬上去、滑到梯側 (2.9,−5.7) 卡住，看起來是跑次間的差異，不是影子造成。
  - **三軸偏差圖** `training_data/tools/odom_xyz_chart.py`：訂 `/go2/odom_compare` 的 error marker（[真值, 估計]），發 `/go2/odom_xyz_chart`；上圖 dx 紅、dy 綠、dz 藍對時間，下圖 |xy| 配 0.1/0.3 m 綠黃紅底色，標題寫目前值和本趟最大。`--window N` 只看最近 N 秒。已加進 `rviz/go2_odom_compare_t3.rviz`。
    - 系統的 matplotlib 舊，不吃三碼 hex 顏色（'#2a2'），要寫六碼。
- 2026-12-15 `STUCK_STEPS=N`（用戶「卡太久就重新開始」）：每 100 步記一次真實位置，最近 N 步內離現在都 < `STUCK_MOVE`（預設 0.5 m）就印 `episode K: STUCK at step S ... -> restarting` 並結束這趟、開下一趟；預設關。`run_live_stats.py` 會把 STUCK 另外計數。T3 跑法用 `STUCK_STEPS=1500`（50 Hz 約 30 s；v11 在平台 fear 0.97 停約 500 步後自己恢復，所以不設太短）。log `launch_t3fire_go2_stuck_2026-12-15.log`，統計 `training_data/run_stats_2026-12-15_t3fire_stuck.txt`。
- 2026-12-15 用戶：影子狗（粉色框）不要 → `ODOM_GHOST` 改預設關（`ODOM_GHOST=1` 才開）；`odom_xyz_chart.py` 下圖改成 |xyz|（三軸合起來的 3D 偏差）加整趟累積平均（虛線），標題寫目前 |xyz|、整趟平均 / 最大 |xyz|、最大 |dz|。場景已是 `T3_fire_training_building 1.usd`（13:0x 起的每趟 log 都是）。
- 2026-12-15 seg 標記字糊（用戶）：Go2 相機 256×144，`seg_overlay_view.py --font-size 7` 畫在原圖上、rviz 再放大，字跟著糊。加 `--upscale N`：先把疊好的圖放大 N 倍（BILINEAR）再寫字，字號以輸出像素計。現在 `/go2/seg_rgbd` 用 `--upscale 4 --font-size 36`（用戶要字大一些）（1024×576）。
- 2026-12-15 T3（`T3_fire_training_building 1.usd`）狗換 growin（用戶）：`SCENE=t3 T3_DOG=1 ROBOT=growin M2F=ros M2F_ASYNC=1 ISAAC_SEM=1 GUIDANCE=hybrid POSE=legodom HEIGHT=odom EDGE_GUARD=0 HIDE_GOALS=1,2,3 MAX_STEPS=12000 STUCK_STEPS=1500 PHYSICS_HZ=500 CONTROL_HZ=50 CHASE_DIST=1.6 CHASE_HEIGHT=0.9`，目標點沿用 go2 的 4 個。log `launch_t3fire_growin_2026-12-15.log`，統計 `training_data/run_stats_2026-12-15_t3fire_growin.txt`。前 500 步腳步里程 xy 漂移 0.05–0.06 m。
- 2026-12-15 用戶要一份 Word 說明整個 ViPlanner（含腳步里程）架構與程式串接：`notes/ViPlanner系統架構說明_2026-12-15.docx`（23 頁；每節「專業說明 → 程式片段（檔名:行號，直接從現行程式擷取）→ 白話解釋」；兩張圖：系統架構、控制一步的流程；附 topic、環境變數、成果表）。產生腳本在 session scratchpad（python-docx venv，主機 node 10 太舊不能用 docx npm），程式改動後要重產需重寫。
- 2026-12-15 用戶要一份 Word 整理「從一開始到現在遇到的困難、更動、怎麼解決」：`notes/ViPlanner困難與解決歷程_2026-12-15.docx`（20 頁；依 09-08 ~ 12-15 分九個階段，每個問題「現象 → 根本原因 → 更動 → 結果（→ 教訓）→ 白話」，另有時間軸、反覆出現的環境問題、方法論、未解決問題）。內容取自本檔與 progress.md；產生腳本在 session scratchpad（沿用架構說明那份的版面）。
- 2026-12-16 **用 ViPlanner 前後幀 path 線上校正腳步里程比例：離線驗證不成立**（用戶 12-15 討論「每幀 local path 前後有關聯，可推 odom / 輔助腳步里程」）。資料 `training_data/wvn/stair_usd_try1`（1044 對連續 replan，真值姿態規劃，每對真實位移中位 8.3 cm；已確認 traj_world = R·traj_cam + cam_pos，誤差 5e-7）。(1) 12-15 先測「直接用路徑對齊推位移」：對齊誤差中位 10.9 cm，比「假設沒動」的 8.3 cm 還差。(2) 12-16 測「只估一個比例 s」：模擬腳步里程 = 真值位移 × 0.92/1.0/1.08 + 1 cm 雜訊，格點搜 s 讓 path k+1 疊上 path k（Huber、去掉終點附近 1 m、篩目標切換 / fear>0.5 / 位移 <3 cm、依路徑切線與前進方向夾角加權）。不論真比例為何，s 都收到 0（=狗沒動），只用 path 遠段（1–2.5 m）也一樣（單對最佳 s 中位 −0.64、四分位 −1.0~1.08）；可觀測（彎）的幀只佔約 1/5（obs 中位 0.00）；沿前進方向偏差自相關 lag1 +0.26。**根因**：ViPlanner 的 path 是跟著機器人走的（每次以相機為起點、形狀相對機器人幾乎不變），不是固定在世界上的環境特徵，所以前後幀路徑幾乎不帶位移資訊，比例 s 不可辨識。結論：不往這方向實作（不改模擬程式）；要校正腳步里程比例 / yaw，需要固定在世界上的觀測（深度 ICP / 樓梯地圖邊緣 / 已知樓層高度）。腳本：scratchpad `pathodom/scale_calib_offline.py`、`scale_calib_bias.py`、`scale_calib_far.py`。
- 2026-12-16 補充與修正（用戶問「為什麼不行」）：上一條說「path 完全跟著狗走」講得太滿。再量一次（`pathodom/follow_fraction.py`，826 對，path 0.15–2.5 m 段）：用 path k 預測 path k+1，平移跟隨比例 a（0 = 固定在世界、1 = 黏在狗上）中位 0.65，四分位 −0.15~1.5；yaw 跟隨比例 b 中位 0.30，四分位 −0.5~1.5；「固定在世界」與「黏在狗上」兩種預測的誤差中位 5.0 vs 5.8 cm，41% 的幀對黏在狗上比較貼。也就是說，path 介於兩者之間、每幀不一樣，前後幀之間約有 5–6 cm 的抖動，跟每幀約 8 cm 的實際移動差不多大。path 起點一定在相機上，所以起點附近永遠支持「沒動」。path 的 z 跟著相機（path 起點 z 變化和相機 dz 相關 +0.83），goal 的高度差又被歸零，所以 path 不帶 Δz 資訊。結論不變：Δx/Δy/Δyaw/Δz 都無法從前後幀 path 穩定估出；逐幀誤差約 10.9 cm，比每幀真實移動還大，積分 1000 幀約會漂幾公尺。
- 2026-12-16 B14 導覽改成「外面繞一圈 + 內部正方形走廊繞一圈」（用戶）。新增 `sim_launch/scenes/b14_ring_route.py`：用 t3_tour_rviz 快取的 1F 牆格（0.1 m 格、門扇已略過），離牆 <0.35 m 擋掉、成本 1+2/離牆距離（走中線），Dijkstra 串起：東門 (27.3,−0.85) → 東北角 (9.35,−1.2) → 順時針東側 x 9.35、南側 y −31.2、西側 x −10.6、北側 y −1.2（走廊兩側牆實測：北 −2.2/−0.15、東 8.4/10.3、南 −30.1/−32.2、西 −11.5/−9.6）→ 回東北角 → 東門；141 m、離牆最近 0.60 m，輸出 `b14_tour_route_ring.json`（沒有原地轉圈）。外圈仍是 t3_tour.py 的空中環繞（半徑 45、高 18 m、36 s）。`open_scene_b14.py` 加 `B14_ROUTE=ring` 選路線檔，`run_stair_usd.sh` 傳 `B14_ROUTE`；預設仍是原本 `b14_tour_route.json`。啟動：`SCENE=b14 B14_ROUTE=ring ./run_stair_usd.sh`（全長 163 s 循環）＋`t3_tour_rviz.py --route b14_tour_route_ring.json`＋`rviz2 -d rviz/b14_tour.rviz`；截圖確認在走廊、RViz 黃線邊走邊畫。開之前停掉 T3 growin（STUCK_STEPS=1500）那趟：31 趟 31 到、0 跌倒、0 卡住，步數中位 2463，腳步里程 xy 平均 0.13 m、每趟最大的平均 0.21 m（最差 0.87）、|z| 最大平均 0.06（最差 0.23）（`training_data/run_stats_2026-12-15_t3fire_growin.txt`）。
- 2026-12-17 **整理上傳 GitHub**（用戶：「把 ViPlanner 的東西統整上傳到 `git@github.com:olivia-000/model.git` 的 viplanner 分支」）
  - 遠端 `viplanner` 停在 10-28 快照（`a7612b6`），本機 master 領先 50 個 commit、沒有分岔 → 直接 fast-forward 推（`git push origin master:viplanner`），沒開新分支。`wvn-trial` 分支沒推。
  - 11-05 之後未 commit 的程式、notes、`sim_launch/`、結果 `*.txt` 一次 commit（`2019535`）。`.gitignore` 加 `*.log`、`*.bak_*`（之前就沒有任何 log 進 git）。
  - 大檔（用戶選「模型、權重、log」）：GitHub 單檔上限 100 MB、單次推送上限 2 GB，主機沒有 git-lfs / gh。
    → `tar | xz -T0 -6 | split -b 95M` 放 `archives/`：models 2.2 GB（24 片；272 MB 的 model.pt 幾乎壓不小）、robot_meshes 149 MB、scenes 394 MB、logs 9.4 MB（約 200 MB 文字），加 `SHA256SUMS` 與 `archives/README.md`（還原：`cat archives/<名>.tar.xz.part* | tar -xJf -`，在專案根目錄）。分三次 commit / push 以避開 2 GB。
    原始訓練資料（約 120 GB，`stair_usd_leo` 39 GB 等）不上傳，留本機與 `~/Desktop/viplanner2_backups/`。
  - 新增專案根目錄 `README.md`（概要、環境、目錄說明、大檔還原、三層樓感知導航啟動指令）。
  - 兩份 12-15 Word 報告原地更新（檔名不變，產生腳本已不在，改用 python-docx 直接改既有檔、複製原段落格式）：
    - 困難與解決歷程：時間軸加 12-16 列；第 9 章加「growin 在 T3 長跑 31/31」「前後幀路徑校正腳步里程比例不可行」「B14 走廊一圈」；第 10 章表加 GitHub 上限；第 11 章加「提案先離線驗證」；第 12 章更新平台口卡住、加「腳步里程缺少世界固定觀測校正」。
    - 系統架構說明：成果表 growin 改 31/31（中位 2463、xy 0.13 / 0.87 m、|z| 0.23 m）、加 12-15 下午 go2 3/6（3 趟 STUCK）；參數表加 `B14_ROUTE`；第 2 節加版本控制 / archives 說明；已知限制更新。程式片段行號已核對仍正確（12-15 之後只有 `run_stair_usd.sh` 改過，引用的 80、138 行沒動）。
    - 更新腳本：session scratchpad `update_docx.py`（python-docx 裝在 scratchpad venv；主機沒有 pandoc）。
- 2026-12-17 **分割修正前後離線重跑**（成果文件要一張「修正前 / 後」對照圖；11-25、11-26 錄影裡兩路看起來差不多，不夠明顯）
  - 資料 `training_data/growin_proprio_test/`（3F、growin、1188 幀），走 `m2f_compare.py` 的 query+rgbd（icp:uphr）同一路徑：修正前 = Mask2Former Swin-S 單幀（raw_p），修正後 = query 平滑 + 幾何 uphr + 深度 ICP 融合（ViPlanner 實際輸入）。
  - 全部 1188 幀：像素準確率 91.5 → 94.0%；含樓梯（> 2000 px）的 628 幀樓梯召回 77.3 → 86.5%。
  - 改善最大的幀（550、112、953、758）修正前樓梯召回 0–3%（整片判成牆），修正後 88–99%。對照圖用 550 / 112 / 758。
  - 腳本 session scratchpad `seg_before_after.py`（每幀 before/after/gt 存 npz + stats.json），沒進 repo。
