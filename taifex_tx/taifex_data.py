# -*- coding: utf-8 -*-
"""
台指期 (TX) 資料抓取與整理，來源全部是臺灣期貨交易所 (TAIFEX) 官網的免費公開下載。

兩種資料：
1. 日 K：「期貨每日交易行情」下載 (POST /cht/3/futDataDown)，一次最多一個月，
   可往回抓數年。每天取「一般」(日盤) 時段、成交量最大的單月契約，接成連續月。
2. 分 K：「前30個交易日期貨每筆成交資料」(每天一個 zip，約 2.5 MB)，
   用逐筆成交自己組 1 分 K，再合成 5/15/30/60 分 K。
   期交所只保留最近 30 個交易日，所以本程式會把每天組好的 1 分 K 存在快取資料夾，
   只要定期執行，歷史就會越積越長。

這個檔案不需要 torch，可以單獨用來抓資料 (predict_tx.py --fetch-only)。
"""

import io
import os
import re
import time
import zipfile
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

BASE = "https://www.taifex.com.tw"
DAILY_URL = BASE + "/cht/3/futDataDown"
TICK_PAGE_URL = BASE + "/cht/3/dlFutPrevious30DaysSalesData"
TICK_ZIP_URL = BASE + "/file/taifex/Dailydownload/DailydownloadCSV/Daily_{y}_{m}_{d}.zip"
TICK_ZIP_RE = re.compile(r"DailydownloadCSV/Daily_(\d{4})_(\d{2})_(\d{2})\.zip")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Referer": BASE + "/cht/3/futDataDown",
}

TX_POINT_VALUE = 200  # 大台每點 200 元，用來估 amount (成交金額)

# 交易時段 (台北時間)。K 棒用「開始時間」標記，例如 08:45 的 5 分 K = 08:45~08:50。
DAY_START, DAY_MINUTES = (8, 45), 300      # 08:45 ~ 13:45
NIGHT_START, NIGHT_MINUTES = (15, 0), 840  # 15:00 ~ 次日 05:00

SUPPORTED_FREQS = {"1min": 1, "5min": 5, "15min": 15, "30min": 30, "60min": 60, "1D": None}

OUT_COLS = ["timestamps", "open", "high", "low", "close", "volume", "amount"]


def _log(msg):
    print(msg, flush=True)


def _get(session, url, retries=3, **kw):
    last = None
    for i in range(retries):
        try:
            r = session.get(url, headers=HEADERS, timeout=60, **kw)
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"下載失敗：{url} ({last})")


def _post(session, url, data, retries=3):
    last = None
    for i in range(retries):
        try:
            r = session.post(url, data=data, headers=HEADERS, timeout=60)
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"下載失敗：{url} ({last})")


# ---------------------------------------------------------------------------
# 日 K
# ---------------------------------------------------------------------------

def _parse_daily_csv(raw: bytes) -> pd.DataFrame:
    text = raw.decode("cp950", errors="replace")
    if "交易日期" not in text[:200]:
        return pd.DataFrame()  # 查無資料時期交所會回 HTML 或空白
    df = pd.read_csv(io.StringIO(text), index_col=False, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    for c in df.columns:
        df[c] = df[c].astype(str).str.strip()
    return df


def _month_ranges(months_back: int):
    today = date.today()
    first = today.replace(day=1)
    out = []
    for _ in range(months_back):
        last = (first.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
        out.append((first, min(last, today)))
        first = (first - timedelta(days=1)).replace(day=1)
    return out


def fetch_daily_raw(n_bars: int, cache_dir: str, session=None) -> pd.DataFrame:
    """抓足夠 n_bars 根的日行情原始資料 (TX 所有契約)，按月快取。"""
    session = session or requests.Session()
    os.makedirs(cache_dir, exist_ok=True)
    months_back = int(np.ceil(n_bars / 19)) + 2  # 每月約 19~22 個交易日
    frames, empty_streak = [], 0
    this_month = date.today().strftime("%Y%m")
    for start, end in _month_ranges(months_back):
        key = start.strftime("%Y%m")
        path = os.path.join(cache_dir, f"TX_daily_{key}.csv")
        if os.path.exists(path) and key != this_month:
            df = pd.read_csv(path, dtype=str, encoding="utf-8")
        else:
            _log(f"  下載日行情 {start:%Y/%m/%d} ~ {end:%Y/%m/%d}")
            r = _post(session, DAILY_URL, {
                "down_type": "1",
                "commodity_id": "TX",
                "commodity_id2": "",
                "queryStartDate": start.strftime("%Y/%m/%d"),
                "queryEndDate": end.strftime("%Y/%m/%d"),
            })
            df = _parse_daily_csv(r.content)
            if not df.empty:
                df.to_csv(path, index=False, encoding="utf-8")
            time.sleep(1.5)  # 別打太快，避免被擋
        if df.empty:
            empty_streak += 1
            if empty_streak >= 3:
                _log("  連續 3 個月查無資料，停止往回抓（期交所可能只提供到這裡）。")
                break
            continue
        empty_streak = 0
        frames.append(df)
    if not frames:
        raise RuntimeError("抓不到任何台指期日行情。請確認能連上 www.taifex.com.tw。")
    return pd.concat(frames, ignore_index=True)


def build_daily_bars(raw: pd.DataFrame) -> pd.DataFrame:
    """每天取日盤 (一般) 成交量最大的單月 / 週契約，組成連續日 K。"""
    df = raw.copy()
    df = df[df["契約"] == "TX"]
    df = df[~df["到期月份(週別)"].str.contains("/", na=False)]  # 去掉價差
    if "交易時段" in df.columns:
        df = df[df["交易時段"] == "一般"]
    for src, dst in [("開盤價", "open"), ("最高價", "high"), ("最低價", "low"),
                     ("收盤價", "close"), ("成交量", "volume")]:
        df[dst] = pd.to_numeric(df[src].str.replace(",", ""), errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    df = df[df["volume"] > 0]
    df["timestamps"] = pd.to_datetime(df["交易日期"], format="%Y/%m/%d")
    df = df.sort_values(["timestamps", "volume"]).groupby("timestamps").tail(1)
    df["contract"] = df["到期月份(週別)"]
    df["amount"] = df["close"] * df["volume"] * TX_POINT_VALUE
    return df.sort_values("timestamps")[OUT_COLS + ["contract"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 分 K (逐筆成交 -> 1 分 K -> N 分 K)
# ---------------------------------------------------------------------------

def list_tick_days(session) -> list:
    page = _get(session, TICK_PAGE_URL).text
    days = sorted({"".join(m) for m in TICK_ZIP_RE.findall(page)})
    if not days:
        raise RuntimeError("期交所逐筆成交下載頁找不到檔案連結，頁面可能改版了。")
    return days


def session_start(ts: pd.Series) -> pd.Series:
    """每個時間點所屬交易時段的開始時間 (日盤 08:45 / 夜盤 15:00)。"""
    minutes = ts.dt.hour * 60 + ts.dt.minute + ts.dt.second / 60.0
    day0 = ts.dt.normalize()
    day_open = DAY_START[0] * 60 + DAY_START[1]
    night_open = NIGHT_START[0] * 60 + NIGHT_START[1]
    is_day = (minutes >= day_open) & (minutes <= day_open + DAY_MINUTES)
    is_evening = minutes >= night_open
    start = pd.Series(pd.NaT, index=ts.index, dtype="datetime64[ns]")
    start[is_day] = day0[is_day] + pd.Timedelta(minutes=day_open)
    start[is_evening & ~is_day] = day0[is_evening & ~is_day] + pd.Timedelta(minutes=night_open)
    early = ~is_day & ~is_evening  # 午夜後的夜盤
    start[early] = day0[early] - pd.Timedelta(days=1) + pd.Timedelta(minutes=night_open)
    return start


def bucket(ts: pd.Series, freq_min: int) -> pd.Series:
    """把時間點歸到所屬 K 棒的開始時間；收盤那一刻的成交併入最後一根。"""
    start = session_start(ts)
    length = np.where(start.dt.hour == DAY_START[0], DAY_MINUTES, NIGHT_MINUTES)
    offset = (ts - start).dt.total_seconds() / 60.0
    offset = np.minimum(offset, length - 1e-6)
    k = np.floor(offset / freq_min) * freq_min
    return start + pd.to_timedelta(k, unit="m")


def ticks_to_1min(raw_csv: bytes, product: str = "TX") -> pd.DataFrame:
    """把一天的逐筆成交 CSV 轉成 1 分 K。取當天成交量最大的單月 (或週) 契約。"""
    text = raw_csv.decode("cp950", errors="replace")
    df = pd.read_csv(io.StringIO(text), dtype=str, index_col=False)
    df.columns = [c.strip() for c in df.columns]
    code = df["商品代號"].str.strip()
    month = df["到期月份(週別)"].str.strip()
    df = df[(code == product) & ~month.str.contains("/", na=False)].copy()
    if df.empty:
        return pd.DataFrame(columns=OUT_COLS + ["contract"])
    df["month"] = month[df.index]
    df["price"] = pd.to_numeric(df["成交價格"], errors="coerce")
    df["qty"] = pd.to_numeric(df["成交數量(B+S)"], errors="coerce") / 2.0  # B+S 是雙邊
    df = df.dropna(subset=["price", "qty"])
    contract = df.groupby("month")["qty"].sum().idxmax()
    df = df[df["month"] == contract]
    t = df["成交時間"].str.strip().str.zfill(6)
    df["ts"] = pd.to_datetime(df["成交日期"].str.strip() + t, format="%Y%m%d%H%M%S")
    df["seq"] = np.arange(len(df))  # 保留檔案中的成交順序
    df["bar"] = bucket(df["ts"], 1)
    df = df.sort_values(["ts", "seq"])
    g = df.groupby("bar")
    out = pd.DataFrame({
        "open": g["price"].first(), "high": g["price"].max(), "low": g["price"].min(),
        "close": g["price"].last(), "volume": g["qty"].sum(),
    })
    out.index.name = "timestamps"
    out = out.reset_index()
    out["amount"] = out["close"] * out["volume"] * TX_POINT_VALUE
    out["contract"] = contract
    return out[OUT_COLS + ["contract"]]


def resample_bars(df1: pd.DataFrame, freq_min: int) -> pd.DataFrame:
    if freq_min == 1:
        return df1.copy()
    df = df1.copy()
    df["bar"] = bucket(df["timestamps"], freq_min)
    g = df.groupby("bar")
    out = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
        "close": g["close"].last(), "volume": g["volume"].sum(), "amount": g["amount"].sum(),
        "contract": g["contract"].last(),
    })
    out.index.name = "timestamps"
    return out.reset_index()[OUT_COLS + ["contract"]]


def filter_session(df: pd.DataFrame, which: str) -> pd.DataFrame:
    if which == "all":
        return df
    is_day = session_start(df["timestamps"]).dt.hour == DAY_START[0]
    return df[is_day if which == "day" else ~is_day].reset_index(drop=True)


def fetch_intraday_1min(cache_dir: str, session=None) -> pd.DataFrame:
    """下載期交所最近 30 個交易日的逐筆成交，轉成 1 分 K 並逐日快取；回傳快取裡全部的 1 分 K。"""
    session = session or requests.Session()
    os.makedirs(cache_dir, exist_ok=True)
    days = list_tick_days(session)
    newest = days[-1]
    for d in days:
        path = os.path.join(cache_dir, f"TX_1min_{d}.csv")
        # 最新那天可能只有夜盤 (日盤還沒收)，所以每次都重抓
        if os.path.exists(path) and d != newest:
            continue
        _log(f"  下載逐筆成交 {d} ...")
        r = _get(session, TICK_ZIP_URL.format(y=d[:4], m=d[4:6], d=d[6:]))
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            raw = zf.read(zf.namelist()[0])
        bars = ticks_to_1min(raw)
        bars.to_csv(path, index=False, encoding="utf-8")
        time.sleep(1.0)
    files = sorted(f for f in os.listdir(cache_dir) if re.fullmatch(r"TX_1min_\d{8}\.csv", f))
    frames = [pd.read_csv(os.path.join(cache_dir, f), parse_dates=["timestamps"], encoding="utf-8") for f in files]
    frames = [f for f in frames if not f.empty]
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates("timestamps", keep="last").sort_values("timestamps").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 未來 K 棒時間
# ---------------------------------------------------------------------------

def future_timestamps(last_ts: pd.Timestamp, n: int, freq: str, which_session: str = "day",
                      holidays=None) -> pd.Series:
    """產生 last_ts 之後 n 根 K 棒的開始時間，跳過週末與 (可選) 假日。

    假日只能靠 holidays 參數 (日期字串清單) 排除，沒給就只跳週末。
    """
    holidays = {pd.Timestamp(h).date() for h in (holidays or [])}
    if freq == "1D":
        out, d = [], last_ts.normalize()
        while len(out) < n:
            d += pd.Timedelta(days=1)
            if d.weekday() < 5 and d.date() not in holidays:
                out.append(d)
        return pd.Series(out)

    step = SUPPORTED_FREQS[freq]
    out = []
    d = last_ts.normalize() - pd.Timedelta(days=1)
    while len(out) < n:
        # 日盤屬於當天；夜盤 15:00 開始，屬於「下一個交易日」，週一到週五晚上才有
        if d.weekday() < 5 and d.date() not in holidays:
            sessions = []
            if which_session in ("day", "all"):
                sessions.append((d + pd.Timedelta(hours=DAY_START[0], minutes=DAY_START[1]), DAY_MINUTES))
            if which_session in ("night", "all"):
                sessions.append((d + pd.Timedelta(hours=NIGHT_START[0], minutes=NIGHT_START[1]), NIGHT_MINUTES))
            for s, length in sessions:
                for k in range(0, length, step):
                    t = s + pd.Timedelta(minutes=k)
                    if t > last_ts:
                        out.append(t)
        d += pd.Timedelta(days=1)
    return pd.Series(sorted(out)[:n])


# ---------------------------------------------------------------------------
# 對外入口
# ---------------------------------------------------------------------------

def load_tx(freq: str, n_bars: int, cache_root: str, which_session: str = "day") -> pd.DataFrame:
    """回傳最少 n_bars 根 (若資料夠) 的台指期連續 K 線，欄位：timestamps, open, high, low, close, volume, amount, contract"""
    if freq not in SUPPORTED_FREQS:
        raise ValueError(f"不支援的週期 {freq}，可用：{list(SUPPORTED_FREQS)}")
    session = requests.Session()
    if freq == "1D":
        raw = fetch_daily_raw(n_bars, os.path.join(cache_root, "daily"), session)
        df = build_daily_bars(raw)
    else:
        df1 = fetch_intraday_1min(os.path.join(cache_root, "tx_1min"), session)
        df1 = filter_session(df1, which_session)
        df = resample_bars(df1, SUPPORTED_FREQS[freq])
    return df.reset_index(drop=True)


def load_csv(path: str) -> pd.DataFrame:
    """讀使用者自備的 K 線 CSV (例如券商匯出)。至少要有時間欄與 open/high/low/close。"""
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:  # 券商匯出的檔案常是 Big5 / cp950
        df = pd.read_csv(path, encoding="cp950")
    df.columns = [c.strip().lower() for c in df.columns]
    tcol = next((c for c in ["timestamps", "timestamp", "datetime", "date", "time"] if c in df.columns), None)
    if tcol is None:
        raise ValueError("CSV 需要時間欄位 (timestamps / datetime / date)")
    df = df.rename(columns={tcol: "timestamps"})
    df["timestamps"] = pd.to_datetime(df["timestamps"])
    if "volume" not in df.columns:
        df["volume"] = 0.0
    if "amount" not in df.columns:
        df["amount"] = df["close"] * df["volume"] * TX_POINT_VALUE
    if "contract" not in df.columns:
        df["contract"] = ""
    return df.sort_values("timestamps").reset_index(drop=True)[OUT_COLS + ["contract"]]
