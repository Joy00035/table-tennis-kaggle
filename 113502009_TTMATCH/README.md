# 桌球競賽程式碼繳交：Point Vote Outcome

本資料夾對應使用者指定的 `submission_point_vote_outcome.csv` 版本，包含可執行的重現程式、原始訓練與融合程式、必要的上游預測快取、參數與結果紀錄。

競賽：Introduction to Data Science Competition — TTMatch  
網址：https://www.kaggle.com/competitions/introduction-to-data-science-competition-ttmatch

## 1. 指定版本與結果

| 項目 | 內容 |
| --- | --- |
| 原提交檔名 | `submission_point_vote_outcome.csv` |
| 使用者提供的 Kaggle 分數 | `0.39303`、`0.41292` |
| 測試回合數 | 1,845 |
| 可核對舊資料勝負的回合 | 1,236 |
| 無這批已知勝負的回合 | 609 |
| 相對前一版變動 | 104 筆 `pointId`；`actionId` 與 `serverGetPoint` 不變 |

使用者未標示兩個分數的榜別，因此本文件不擅自對應 Public／Private。分數依使用者提供資訊記錄，未重新查驗 Kaggle。檔案版本則透過原始檔 SHA-256 鎖定：

```text
8840a206b168c2079a685f53c8a35ae58fa4413bcb409d9c769c7d0cf154f869
```

## 2. 方法與流程

### 2.1 任務與前處理

每個回合依 `rally_uid` 分組，按 `strikeNumber` 排序，以可見擊球前綴建立樣本，預測下一拍球種 `actionId`、落點 `pointId` 及發球方得分機率 `serverGetPoint`。下一拍標籤依回合內拍數對齊，不跨回合取值。

基礎樹模型使用 193 個前綴特徵，包含可見擊球、比分與局數等資訊；回合 ID、比賽 ID 與答案欄位不作為這組基礎模型輸入。條件式落點模型另外加入經核對的 `known_server_outcome`。模型輸出的類別欄位先對齊固定類別順序，再正規化機率。

外部 `another_data` 用於部分基模型時，先比對完整回合與測試可見前綴，隔離已辨識的重複／重疊比賽，排除拍數不連續回合，並將外部球員 ID 放入獨立命名空間。此部分保留 88 場、4,508 回合、23,917 拍，產生 19,409 個合法切點。外部資料的勝負欄位不進入這個外部增補分支。來源核對細節保留於 `reports/clean_recipe_results.md`。

### 2.2 基模型與融合

本版本是多階段模型的決策層更新，而非單一模型。各分支先產生類別機率，再由固定的融合規則形成預測。

| 分支 | 方法 |
| --- | --- |
| D | DQL action-hidden 球種分支；本版落點沿用原 DQL point vote 來源 |
| E | 經外部資料隔離後重訓的 Extra Second LightGBM |
| S | 經特徵與切分核對的 Second Model |
| DL | 自訓 LSTM／RelGAT 分支 |
| ML | 自訓 CatBoost 分支 |
| Samson | 自訓 FT-token 融合分支 |

本版落點核心為 `0.60 × D + 0.20 × E + 0.20 × S`。先對核心機率進行類別先驗與門檻校正，再將核心硬標籤、DL 機率、ML 機率與平滑後的 Samson 硬標籤，以 `0.35 / 0.20 / 0.10 / 0.35` 加權，取最大分數的類別。Samson 硬標籤使用 0.10 的均勻平滑。完整先驗與門檻位於 `artifacts/point_config.json`、`artifacts/sam_rules.json`。

球種沿用前一版 `action_outcome_likelihood` 結果：以按比賽留出的訓練轉移統計建立「球種／回合階段／勝負」條件表，加入平滑，並對有已知勝負的回合使用平方根似然作半強度更新。勝負機率沿用既有模型融合結果；其中已知勝負增補分支曾將 1,236 個已核對測試前綴與勝負加入訓練，以 50% 新勝負模型加 50% 原勝負預測融合，並非直接將已知答案覆寫成 0 或 1。

### 2.3 訓練與參數選擇

以 `match` 分組的五折 GroupKFold 建立基模型折外預測，避免同一比賽直接分散至該分支的訓練與驗證。部分模型、特徵與切點有各自的歷史訓練設定，完整來源保留於 `source_archive/`。

Extra Second 與成對的控制／條件式落點模型使用 LightGBM：240 棵樹、學習率 0.035、31 葉、`min_child_samples=30`、`subsample=0.9`、`colsample_bytree=0.9`、L1=0.05、L2=0.2。類別權重為 `sqrt(N / (K × 該類樣本數))`，落點的 K=10。控制與條件式模型以相同基礎特徵訓練，條件式模型額外取得已知勝負。

融合權重以 0.05 步長搜尋，再搜尋類別先驗指數及逐類門檻。決策層使用兩折比賽分組交叉驗證；評估樣本按「測試前綴長度分布／驗證前綴長度分布」加權，計算各類 F1 的平均。部署參數以共同開發樣本重估，不在本重現程式中重新搜尋。

### 2.4 本次 Point Vote Outcome 的更新

`pointId=0` 代表回合結束。對有已知勝負的回合，先計算條件模型與控制模型的結束機率 log-odds 差：

```text
delta = logit(P_conditioned(pointId=0)) - logit(P_control(pointId=0))
new_P0 = sigmoid(logit(old_P0) + delta)
new_Pj = (1 - new_P0) × old_Pj / sum(old_P1...old_P9), j=1...9
```

計算 logit 前將機率限制在 `[1e-7, 1-1e-7]`。相較前一版只更新核心，本版同時更新核心、Samson、DL、ML 四個投票分支的結束機率，再重新校正並投票。未知勝負的 609 回合保持原預測；最終變動 104 筆落點。

原始開發診斷：落點 F1 由 0.2239254264 升至 0.2326707207；按比賽配對抽樣的差值 95% 區間為 `[0.0068160936, 0.0108936901]`，並檢查兩折、去重前綴及比賽層級可用性模擬。原始數值見 `reports/original_scores.json`。這些是開發診斷，不是 Kaggle 分數。

### 2.5 資料使用與驗證限制

本版使用 `Reference_Only_Old_Test_Data/test.csv` 中可核對的測試回合勝負資訊；1,236 回合的 3,589 筆可見擊球與新測試前綴逐列核對一致。這些已知勝負屬於額外的標籤資訊，不能把本版描述成完全不使用測試標籤的方案。是否可作為正式繳交方法，應以課程及競賽規則為準。

另外，DQL 原落點分支的上游 action-hidden 具有驗證相依性，後續決策層分組不能修復此問題。部分開發資料也被反覆用於方案比較。因此上述折外診斷與信賴區間不構成完全獨立、端到端無洩漏的效能證明。本文件忠實記錄指定版本，未替換為其他實驗。

## 3. 檔案說明

```text
submission_point_vote_outcome_package/
├── README.md                 方法與操作說明
├── main.py                   可獨立執行的決策層重現入口
├── requirements.txt          重現入口所需套件
├── manifest.json             版本、輸入與原始碼 SHA-256
├── artifacts/                上游測試預測、已知勝負清單、前版 CSV、融合參數
├── reference/                指定版本的原始提交 CSV
├── outputs/                  重現產出的提交 CSV 與核對報告
├── reports/                  原始實驗結果及驗證限制
└── source_archive/           原始訓練、特徵、模型與評估程式快照
```

原始碼的主要閱讀順序：

1. `source_archive/prepare_clean_recipe.py`：來源比對與外部資料隔離。
2. `source_archive/run_clean_recipe.py`：基模型訓練、融合、先驗與門檻搜尋。
3. `source_archive/run_known_sgp_training.py`：已核對勝負資料的訓練增補。
4. `source_archive/point_upgrade_models.py`、`run_point_upgrades.py`：控制／條件式落點模型。
5. `source_archive/evaluate_action_outcome_likelihood.py`：既有球種更新。
6. `source_archive/evaluate_point_outcome_update.py`：僅核心落點更新。
7. `source_archive/evaluate_point_vote_outcome.py`：指定版本的多分支更新及驗證。

`source_archive/samson/scripts/` 及 `source_archive/dql/action_point_final/` 保留上游模型的特徵、訓練與推論來源。此快照含其歷史實驗工具，實際選定流程以上述檔案與固定參數為準。

## 4. 詳細執行方式

### 4.1 環境

建議使用 Python 3.12。本包已在 Python 3.12、NumPy 2.1.1、pandas 3.0.0、SciPy 1.17.0 的環境實際核對。執行重現入口不需要 GPU、不需要 Kaggle 登入，也不需要存取原本工作資料夾。

解壓縮 ZIP 後，開啟終端機並進入內層 `submission_point_vote_outcome_package` 資料夾。在 Windows PowerShell 執行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

若電腦沒有 `py` 啟動器，但 `python` 指向 Python 3.12，第一行可改為 `python -m venv .venv`。不需要啟用虛擬環境，直接使用上述環境中的 Python 即可。

macOS／Linux 可執行：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

### 4.2 輸出與核對

預設產生：

- `outputs/submission_point_vote_outcome.csv`：1,845 筆預測，包含 `rally_uid, actionId, pointId, serverGetPoint`。
- `outputs/submission_point_vote_outcome.verification.json`：筆數、變更數及 SHA-256 檢查結果。

正常結束時應顯示 `byte_identical_to_original: true`、`changed_points: 104`，且 SHA-256 等於第 1 節的值。程式先核對輸入檔、回合順序及已知勝負遮罩，重新計算落點投票，再檢查與原始提交逐位元組一致；不是直接複製參考提交檔。

指定其他輸出位置：

```powershell
.\.venv\Scripts\python.exe main.py --output outputs/reproduced.csv
```

輸出路徑相對於目前終端機所在目錄；未指定時則固定寫入本資料夾的 `outputs/`。若輸入被改動、缺檔或輸出與原版不同，程式會停止並顯示錯誤；請保留完整的 `artifacts/`、`reference/` 與 `manifest.json`。

### 4.3 重現範圍與重新訓練

本包的保證範圍是「以固定上游預測，獨立重現指定提交版本的決策層」。`main.py` 讀取前版 CSV 以保留球種與勝負欄位，讀取基模型機率重新計算落點；前版落點也會先透過舊決策規則重新算出並核對。因此本入口適合驗證指定成績版本，但不接受任意新資料進行完整端到端推論。

原始訓練程式已附上供檢閱；`source_archive/` 並非一鍵全量重訓套件。從零重訓仍需要官方 `train.csv`、`test_new.csv`、舊測試參考資料、`another_data`、各分支的歷史特徵／折外快取與模型權重，以及 LightGBM、CatBoost、PyTorch、scikit-learn、joblib、pyarrow 等環境。本包未附這些完整訓練資料與全部模型權重，`requirements.txt` 僅服務已驗證的重現入口。請勿直接在快照目錄執行原始訓練腳本並預期能從零重訓。

## 5. 繳交方式

上傳外層的 `submission_point_vote_outcome_package.zip`。其中已包含程式碼與本 README，以及重現指定版本必要的附屬檔案。`reference/` 為原版留存，實際重現結果位於 `outputs/`。
