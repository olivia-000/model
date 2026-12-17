# archives — 大檔壓縮包

GitHub 單檔上限 100 MB，所以 `.gitignore` 排除的大檔在這裡用 `tar + xz` 壓縮、切成 95 MB 一片。
解壓後路徑與原專案相同（在專案根目錄解開即可還原）。打包日期 2026-12-17。

| 壓縮包 | 內容 |
|---|---|
| `models.tar.xz.part*` | `training_data/models/`（ViPlanner v2~v8 等 8 個微調模型）、`base_checkpoint/`、`checkpoints/low_level_policies/`、`0908/`、`1013/` 的步態 policy、`training_data/wvn/*/model.pt` |
| `robot_meshes.tar.xz.part*` | `1013/leo/meshes/`、`1013/growin_description/meshes/` |
| `scenes.tar.xz.part*` | `scenes/`（combine_without_BlendersWall USD）、`combine_without_BlendersWall 1.zip` |
| `logs.tar.xz.part*` | 所有 `*.log`（訓練、M2F worker/bridge、scene perception 等）、`training_data/ghost_logs/`、`nav_stack/logs/` |

## 還原

```bash
cd <專案根目錄>
(cd archives && sha256sum -c SHA256SUMS)          # 檢查完整性
for n in models robot_meshes scenes logs; do
  cat archives/$n.tar.xz.part* | tar -xJf -
done
```

## 沒有收進來的

原始訓練資料（`training_data/stair_usd_leo/` 39 GB、`stair_usd_leo_partial32/` 26 GB、`stair_usd_geo/`、`wvn/` 錄影等，合計約 120 GB）
太大不適合放 GitHub，留在本機與 `~/Desktop/viplanner2_backups/*.tar.gz` 備份。
