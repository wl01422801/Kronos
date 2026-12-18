# 台指期 (TX) Kronos 預測腳本

在自己的 Windows 電腦上，抓期交所的台指期資料、餵進 `KronosPredictor`、輸出預測結果。

## 資料來源

全部來自 **臺灣期貨交易所官網的免費公開下載**，不用註冊、不用 API key：

| 週期 | 來源 | 能拿到多少歷史 |
|---|---|---|
| `1D` 日 K | 「期貨每日交易行情」下載 (`/cht/3/futDataDown`) | 數年 (一次抓一個月，自動分批) |
| `1min` `5min` `15min` `30min` `60min` | 「前30個交易日期貨每筆成交資料」(每天一個 zip) | 只有最近 30 個交易日，**但程式會把每天組好的 1 分 K 存起來，定期執行歷史就會越積越長** |

處理方式：
* 只取大台 `TX`，去掉價差單。每天取 **成交量最大的契約**（通常是近月），接成連續月，換月時會有小跳空（正價差/逆價差）。
* 日 K 用日盤（一般時段）的 OHLC。
* 分 K 用逐筆成交自己組，K 棒時間標的是「開始時間」(08:45 那根 5 分 K = 08:45~08:50)。預設只用日盤，`--session all` 含夜盤。
* 成交量是口數（逐筆檔的 B+S 已除以 2），`amount` = 收盤 × 口數 × 200。
* 快取放在 `taifex_tx/data_cache/`，不要刪就能累積分 K 歷史。

資料量參考（日盤）：5 分 K 一天 60 根，30 天約 1800 根，夠 lookback 400~512。60 分 K 一天只有 5 根，30 天約 150 根，要嘛加 `--session all`，要嘛多累積幾週。

## Windows 安裝（第一次）

### 先確認 Python 版本：請用 3.11 或 3.12

太新的 Python（例如 3.13 以後、3.15）常常還沒有 torch、pandas 的預先編譯版本，pip 會改成從原始碼編譯，然後出現 `Could not find ... vswhere.exe` 這類需要 Visual Studio 的錯誤。

```bat
py -0
```

會列出電腦上裝了哪些 Python。沒有 3.12 的話，到 python.org 下載 **Python 3.12 Windows installer (64-bit)** 安裝（裝完不用改預設的 python）。

### 建虛擬環境、安裝套件

以下指令在 **命令提示字元 (cmd)** 或 **PowerShell** 都能用。全程直接呼叫 `.venv\Scripts\python.exe`，不用 activate，也不會用錯 Python。`::` 開頭的是說明，不用貼。

```bat
:: 1. 取得程式 (已經有 Kronos repo 的話 git pull 就好)
git clone https://github.com/wl01422801/Kronos.git
cd Kronos

:: 2. 用 3.12 建虛擬環境 (之前用別的版本建過的話，先把 .venv 資料夾刪掉)
py -3.12 -m venv .venv
.venv\Scripts\python.exe --version
.venv\Scripts\python.exe -m pip install --upgrade pip

:: 3. 安裝 torch (擇一)
::    NVIDIA 顯卡 (例：CUDA 12.4)：
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124
::    AMD 顯卡、Intel 內顯或沒有獨立顯卡：用 CPU 版
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu

:: 4. 其他套件
.venv\Scripts\python.exe -m pip install -r taifex_tx\requirements_tx.txt
```

`--version` 要顯示 3.12.x（或 3.11.x）才對。

* **AMD 顯卡**：Windows 上 PyTorch 的 GPU 版只支援 NVIDIA (CUDA)，AMD 請裝 CPU 版。small 模型用 CPU 跑日 K 預測大約幾十秒到幾分鐘，可以接受；`--paths` 越多越慢。
* **PowerShell 要 activate 的話**：用 `.venv\Scripts\Activate.ps1`。如果出現「已停用指令碼執行」，先執行 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`，或乾脆照上面直接呼叫 `.venv\Scripts\python.exe`。
* 第一次跑會從 Hugging Face 下載模型權重（small 約 100 MB、base 約 400 MB），之後會用快取。

## 執行

在 `Kronos` 資料夾裡：

```bat
:: 日 K，small 模型，預測未來 10 個交易日
.venv\Scripts\python.exe taifex_tx\predict_tx.py

:: 5 分 K (日盤)，預測 48 根 (= 4 小時)，跑 20 條路徑看區間
.venv\Scripts\python.exe taifex_tx\predict_tx.py --freq 5min --pred-len 48 --paths 20

:: 15 分 K 含夜盤，base 模型
.venv\Scripts\python.exe taifex_tx\predict_tx.py --freq 15min --session all --model base

:: 回測：藏掉最後 20 根，預測後和實際比 (會算 MAE、方向命中率)
.venv\Scripts\python.exe taifex_tx\predict_tx.py --freq 5min --holdout 20 --paths 10

:: 只抓資料 (不需要 torch)，也可以每天收盤後跑一次讓分 K 快取累積
.venv\Scripts\python.exe taifex_tx\predict_tx.py --freq 1min --fetch-only
```

### 參數

| 參數 | 預設 | 說明 |
|---|---|---|
| `--freq` | `1D` | `1D` / `1min` / `5min` / `15min` / `30min` / `60min` |
| `--session` | `day` | 分 K 用：`day` 日盤、`night` 夜盤、`all` 全部 |
| `--model` | `small` | `mini` (context 2048) / `small` / `base` (context 512) |
| `--lookback` | `400` | 餵給模型的歷史 K 棒數，超過模型上限會自動縮 |
| `--pred-len` | `10` | 預測幾根 |
| `--paths` | `1` | 獨立預測幾條路徑，>1 會輸出 p10/p50/p90 區間 |
| `--sample-count` | `1` | Kronos 內建：每條路徑內部取樣幾次後平均 |
| `--T` / `--top-p` / `--top-k` | `1.0` / `0.9` / `0` | 取樣參數 |
| `--holdout` | `0` | 回測模式，藏掉最後 N 根來比對 |
| `--holidays` | | 未來 K 棒要跳過的假日，例 `2027-01-01,2027-02-15`（不填只跳週末） |
| `--seed` | | 固定亂數，讓結果可重現 |
| `--device` | 自動 | `cuda:0` 或 `cpu` |
| `--csv` | | 改用自己的 K 線 CSV（欄位：`timestamps,open,high,low,close[,volume,amount]`） |
| `--no-plot` | | 不畫圖 |

## 輸出

每次執行建立 `outputs\tx_<週期>_<時段>_<模型>_<時間>\`：

* `summary.txt`：一頁摘要 + 預測表格，**最方便直接貼回來分析**
* `prediction.csv`：每根預測 K 棒（多路徑時是平均），含 `close_p10/p50/p90`、相對最後收盤的漲跌，回測模式另有 `actual_*`
* `paths.csv`：每條路徑的明細（`--paths` > 1 時）
* `run_info.json`：所有設定、資料區間、最後契約、回測指標
* `history_input.csv` / `data_all.csv`：實際餵進模型的歷史與抓到的全部資料
* `chart.png`：歷史 + 預測（+ 區間、實際）

要帶回來分析：把 `summary.txt` 內容貼上，或把整個資料夾壓縮上傳。

## 注意

* Kronos 是生成式模型，每次預測都有隨機性；看單一路徑意義不大，建議 `--paths 10` 以上，並用 `--holdout` 先看它在台指期上的歷史表現。
* 未來時間只跳週末，國定假日請用 `--holidays` 指定，否則時間軸會多出假日（不影響數值，只影響標籤與時間特徵）。
* 期交所網頁改版時下載可能失敗，錯誤訊息會說明是哪一步。
