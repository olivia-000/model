# archives — 大檔壓縮包

GitHub 單檔上限 100 MB，所以 `.gitignore` 排除的大檔在這裡用 `tar + xz` 壓縮、切成 95 MB 一片。
解壓後路徑與原專案相同（在專案根目錄解開即可還原）。打包日期 2026-12-17。

| 壓縮包 | 內容 |
|---|---|
| `models.tar.xz.part*` | `training_data/models/`（ViPlanner v2~v8 等 8 個微調模型）、`base_checkpoint/`、`checkpoints/low_level_policies/`、`0908/`、`1013/` 的步態 policy、`training_data/wvn/*/model.pt` |
| `robot_meshes.tar.xz.part*` | `1013/leo/meshes/`、`1013/growin_description/meshes/` |
| `scenes.tar.xz.part*` | `scenes/`（combine_without_BlendersWall USD）、`combine_without_BlendersWall 1.zip` |
| `external_assets.tar.xz.part*` | **專案外**的檔（2026-12-18 打包，路徑相對於 `~`）：go2 `~/fire_dog/go2.usd`、`go2_new/`（urdf + meshes）；growin `~/isaac-sim-docker/home/robots/growin/`（usd + configuration + urdf/meshes）；地面貼圖 `~/isaac-sim-docker/home/textures/`；場景 `~/Downloads/Stair.usdc`（三層樓）、`b14_isaacsim_release (1).usdz`、`T3_fire_training_building 1.usd` |
| `logs.tar.xz.part*` | 所有 `*.log`（訓練、M2F worker/bridge、scene perception 等）、`training_data/ghost_logs/`、`nav_stack/logs/` |

## 還原

```bash
cd <專案根目錄>
(cd archives && sha256sum -c SHA256SUMS)          # 檢查完整性
for n in models robot_meshes scenes logs; do
  cat archives/$n.tar.xz.part* | tar -xJf -
done
cat archives/external_assets.tar.xz.part* | tar -xJf - -C ~   # 專案外：解到家目錄
```

注意：`sim_launch/scenes/open_scene_t3.py` 讀的是 `~/Downloads/T3_fire_training_building.usd`（沒有「 1」），
用打包的版本要改名或改路徑。`Stair.usdc` 引用的 `./textures/*.png` 原本就不在本機（缺貼圖不影響導航）。

## 沒有收進來的

原始訓練資料（`training_data/stair_usd_leo/` 39 GB、`stair_usd_leo_partial32/` 26 GB、`stair_usd_geo/`、`wvn/` 錄影等，合計約 120 GB）
太大不適合放 GitHub，留在本機與 `~/Desktop/viplanner2_backups/*.tar.gz` 備份。
