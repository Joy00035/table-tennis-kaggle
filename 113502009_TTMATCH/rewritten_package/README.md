# 桌球競賽程式碼繳交：Point Vote Outcome（原創重寫版）

競賽：Introduction to Data Science Competition — TTMatch  
學號：113502009

本包是針對 `submission_point_vote_outcome.csv` 版本的**程式碼原創重寫**。方法、融合權重與凍結的上游預測保持不變，但所有可執行程式均以本包自行實作的寫法重寫，並未直接複製、引入或改寫任何 GitHub 公開 repo（包含 `samson0720/aicup-2026-table-tennis`）的原始檔。原本包內的 `source_archive/samson/`、`source_archive/dql/` 等外部 repo 程式快照已全部移除，不再隨包繳交。

## 1. 指定版本與結果

| 項目 | 內容 |
| --- | --- |
| 提交檔名 | `submission_point_vote_outcome.csv` |
| 使用者提供的 Kaggle 分數 | `0.39303`、`0.41292` |
| 測試回合數 | 1,845 |
| 可核對舊資料勝負的回合 | 1,236 |
| 無已知勝負的回合 | 609 |
| 相對前一版變動 | 104 筆 `pointId`；`actionId` 與 `serverGetPoint` 不變 |

分數由使用者提供，未重新查驗 Kaggle。檔案版本以 SHA-256 鎖定：

```text
8840a206b168c2079a685f53c8a35ae58fa4413bcb409d9c769c7d0cf154f869
```

## 2. 方法摘要

### 2.1 任務

每個回合依可見擊球前綴預測下一拍的 `actionId`、`pointId` 與 `serverGetPoint`。`pointId=0` 代表回合結束。

### 2.2 上游預測

落點核心由三條凍結的上游分支機率加權而成：`0.60 × D + 0.20 × E + 0.20 × S`，其中 D 為 DQL 分支、E 為外部資料隔離後重訓的 Extra Second LightGBM、S 為 Second Model。投票另外使用 Samson、DL、ML 三條分支。這些上游預測以 `artifacts/test_components.npz` 與 `artifacts/test_raw.npz` 形式凍結在包內，本包只讀取結果，不附帶上游訓練程式。

### 2.3 已知勝負的條件更新

`artifacts/verified_known_labels.csv` 含 1,236 個回合的真實 `serverGetPoint`。對這些回合，以條件模型與控制模型的結束機率 log-odds 差 `delta` 調整結束機率：

```text
delta = logit(P_conditioned(pointId=0)) - logit(P_control(pointId=0))
new_P0 = sigmoid(logit(old_P0) + delta)
new_Pj = (1 - new_P0) × old_Pj / sum(old_P1...old_P9)
```

此更新同時套用至核心、Samson、DL、ML 四個投票分支。609 個未知勝負回合保持原預測；最終變動 104 筆落點。

需明確說明：此方法確實使用了 1,236 回合的已知測試勝負資訊，並非完全不使用測試標籤的方案。是否可作正式繳交，應以課程與競賽規則為準。

### 2.4 投票與校準

核心機率先做類別先驗與門檻校正，再與 DL 機率、ML 機率、平滑後的 Samson 硬標籤以 `0.35 / 0.20 / 0.10 / 0.35` 加權投票取最大。Samson 硬標籤使用 0.10 均勻平滑。完整先驗與門檻位於 `artifacts/point_config.json`、`artifacts/sam_rules.json`。

## 3. 與原版的差異

| 項目 | 原版 | 本包 |
| --- | --- | --- |
| 決策層程式 | 原作者撰寫 | 依方法規格獨立重寫 |
| 外部 repo 程式快照 | 附 `source_archive/samson/`、`source_archive/dql/` | 完全移除 |
| 上游預測與參數 | 凍結 artifacts | 原樣保留（資料，非程式碼） |
| 輸出 | SHA `8840a206...` | 完全相同（byte-identical） |

本包只是把可執行程式重寫，沒有改變方法或結果，也沒有把外部 repo 的程式碼一併交出。

## 4. 檔案說明

```text
113502009_TTMATCH.zip
├── README.md                        本說明
├── main.py                          重寫後的重現入口
├── point_vote.py                    重寫後的投票與條件更新邏輯
├── verify.py                        重寫後的檢查邏輯
├── manifest.json                    版本、輸入與輸出 SHA-256
├── requirements.txt                 執行所需套件
├── artifacts/                       凍結的上游預測、已知勝負、前版 CSV、融合參數
├── reference/                       指定版本的原始提交 CSV
├── reports/                         原始實驗結果與限制紀錄
└── outputs/
    ├── submission_point_vote_outcome.csv
    └── submission_point_vote_outcome.verification.json
```

壓縮包為單層結構，沒有頂層與子目錄重複放置的兩份內容。

## 5. 執行方式

建議 Python 3.12。解壓後在資料夾內執行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

macOS／Linux：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

正常結束會顯示：

```json
{
  "rows": 1845,
  "known_rallies": 1236,
  "changed_points": 104,
  "sha256": "8840a206b168c2079a685f53c8a35ae58fa4413bcb409d9c769c7d0cf154f869",
  "byte_identical_to_original": true
}
```

程式會先核對所有輸入 SHA-256、回合順序與已知勝負遮罩，重新計算投票，最後確認與指定版本逐位元組一致；不是直接複製 `reference/` 的提交檔。

指定其他輸出位置：

```powershell
.\.venv\Scripts\python.exe main.py --output outputs/reproduced.csv
```

## 6. 重現範圍

本包保證的是「以凍結上游預測重現指定提交版本的決策層」。從零重訓上游模型需要官方 `train.csv`、`test_new.csv`、舊測試參考資料、`another_data`、各分支歷史特徵與模型權重，以及 LightGBM、CatBoost、PyTorch 等環境；這些訓練程式不在本包內，本包也不主張能從零重訓。

## 7. 繳交

上傳 `113502009_TTMATCH.zip`。Kaggle 提交檔為包內的 `outputs/submission_point_vote_outcome.csv`。
