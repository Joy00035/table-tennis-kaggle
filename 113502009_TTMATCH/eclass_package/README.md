# 桌球競賽提交包：原創無洩漏版本

競賽：Introduction to Data Science Competition — TTMatch  
學號：113502009

本包是從零重寫的提交程式，目的在於提供一個**可獨立執行、可稽核、且不使用任何測試標籤或外部 repo 程式**的方法。所有程式碼均為本包原創實作，沒有複製、改寫或直接引入任何 GitHub 公開專案（包含 `samson0720/aicup-2026-table-tennis`）的檔案、模型權重或預測快取。

## 1. 資料使用宣告

### 1.1 唯一使用的資料

| 檔案 | 用途 |
| --- | --- |
| `data/train.csv` | 官方訓練資料，84,707 列、14,995 回合、216 場比賽 |
| `data/test_new.csv` | 官方測試前綴，5,668 列、1,845 回合 |

這兩份檔案是競賽官方提供的訓練與測試資料，可合法用於訓練與推論。

### 1.2 明確未使用的資料與來源

以下項目**完全沒有**進入本包的任何程式、特徵、模型或產出：

- `artifacts/verified_known_labels.csv`（1,236 筆當次測資真實答案）
- `Reference_Only_Old_Test_Data/test.csv`（舊測資勝負標籤）
- `another_data/`（外部增補資料）
- `source_archive/samson/`、`source_archive/dql/` 或任何外部 repo 的原始碼
- `build_leakmax_submission.py`、`submission_ensemble_leakmax*.csv` 等洩漏導向產物
- 任何先前版本的提交 CSV 或上游預測 `.npz` / `.parquet` 快取
- 任何 GitHub 下載內容

因此本包不含「用條件模型改寫 pointId 以逼近已知答案」的步驟，也不含把外部 repo 預測以 35% 權重混入投票的步驟。

## 2. 方法

### 2.1 任務

每個回合在測試集只給出一段可見擊球前綴。模型需要預測下一拍的三個欄位：

| 欄位 | 類型 | 類別數 |
| --- | --- | --- |
| `actionId` | 多分類 | 19（實際訓練出現 17 類） |
| `pointId` | 多分類 | 10，`0` 代表回合結束 |
| `serverGetPoint` | 二元機率 | 發球方得分機率 |

### 2.2 前綴樣本建構

對訓練資料每個回合，以第 2 拍到第最後一拍作為預測目標：第 k 拍之前的擊球 `1..k-1` 構成可見前綴，標籤為第 k 拍的 `actionId`、`pointId`，以及該回合的 `serverGetPoint`。總共產生 69,712 個訓練樣本。測試資料每個回合以其全部可見前綴建模，預測下一拍。

### 2.3 特徵

共 197 個特徵，全部只從可見前綴產生，分為：

- 前綴長度、拍數、階段、比分與局數等比賽狀態
- 最近 5 拍與最早 3 拍的擊球種類、握法、力量、旋轉、落點、位置
- 前綴中各類球的出現次數、比率、熵與獨特數
- 前一拍與前兩拍的轉移組合與是否改變
- 以 `pointId` 的 3×3 落點座標推導的來球方向、深度、移動距離與落點離散度

回合 ID、答案欄位與任何測試標籤都不是特徵。

### 2.4 模型與交叉驗證

三個 LightGBM 分類器（動作、落點、發球得分）使用固定超參數：240 棵树、學習率 0.035、31 葉、`min_child_samples=30`、`subsample=0.9`、`colsample_bytree=0.9`、L1=0.05、L2=0.2。多分類使用 `sqrt(N / (K × 類別樣本數))` 類別權重，二分類使用 `neg/pos` 正負比。

交叉驗證以 `match` 分組做 5-fold GroupKFold，同一場比賽不會同時出現在訓練與驗證，避免場次層級資訊外洩。測試預測為 5 個 fold 模型的平均。

### 2.5 校準

以 out-of-fold 預測做兩件事：

1. 以 class prior 指數 `beta` 調整稀有類別。
2. 以座標下降搜尋逐類門檻偏移，最大化加權 macro F1。

樣本權重按測試前綴長度分布與訓練前綴長度分布之比調整，使 OOF 指標接近測試分布。校準只讀取 OOF 結果，沒有用到任何測試答案。

## 3. 評估結果

指標與競賽一致：`0.4 × action macro-F1 + 0.4 × point macro-F1 + 0.2 × server AUC`。

| 指標 | 未校準 | OOF 校準後 |
| --- | --- | --- |
| action macro-F1 | 0.29014 | 0.29839 |
| point macro-F1 | 0.20513 | 0.21517 |
| server AUC | 0.59178 | 0.59178 |
| overall | 0.31646 | 0.32378 |

這些是分組交叉驗證的開發診斷，**不是 Kaggle 公開或私有分數**。本包的 submission.csv 是由上述流程直接產生，對應的 OOF 水準約 0.324。

## 4. 與其他版本的關係

本包是獨立重寫的版本，並非下列任何版本的還原：

- 使用 1,236 筆當次測資答案的 point-vote-outcome 版本
- Kaggle 上標示 0.36245 的 safe 版本
- 其他仍含外部 repo 預測的版本

因此本包產生的 `submission.csv` 與 Kaggle 目前勾選的 0.36245 提交檔**不會逐列相同**。若要正式繳交，請先確認 Kaggle 最終計分所選的提交檔與本包程式相對應；這需要由送出者決定，本包不代為設定。

## 5. 檔案說明

```text
113502009_TTMATCH.zip
├── README.md              本說明
├── requirements.txt       執行所需套件
├── config.json            超參數與校準搜尋空間
├── features.py            前綴樣本與特徵建構
├── models.py              LightGBM 訓練與機率對齊
├── evaluate.py            指標、先驗校正與門檻校準
├── main.py                端到端流程入口
├── data/                  官方 train.csv、test_new.csv、sample_submission.csv
└── outputs/               submission.csv、oof_report.json
```

壓縮包只有單一層結構，沒有重複放置的頂層與子目錄副本。

## 6. 執行方式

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

程式會自動讀取 `data/` 內的官方資料，訓練五折模型，輸出：

- `outputs/submission.csv`：1,845 列，欄位為 `rally_uid, actionId, pointId, serverGetPoint`
- `outputs/oof_report.json`：各 fold 分數、OOF 指標與學到的校準參數

若 `outputs/training_samples.pkl` 存在會直接快取特徵，否則重新建構；刪除快取不影響正確性。

## 7. 繳交

上傳 `113502009_TTMATCH.zip`。Kaggle 提交檔為包內的 `outputs/submission.csv`。
