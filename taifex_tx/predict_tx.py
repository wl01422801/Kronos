# -*- coding: utf-8 -*-
"""
用 Kronos 預測台指期 (TX)。

流程：抓期交所資料 -> 整理成 K 線 -> KronosPredictor 預測 -> 輸出 CSV / JSON / 圖。

常用範例 (在 Kronos repo 根目錄執行)：
    python taifex_tx/predict_tx.py                                  # 日 K、small 模型、預測 10 根
    python taifex_tx/predict_tx.py --freq 5min --pred-len 48        # 5 分 K (日盤)，預測 48 根 (= 4 小時)
    python taifex_tx/predict_tx.py --freq 15min --session all       # 15 分 K，含夜盤
    python taifex_tx/predict_tx.py --model base --paths 20          # base 模型，跑 20 條路徑看分布
    python taifex_tx/predict_tx.py --holdout 20                     # 回測：藏掉最後 20 根，預測後和實際比較
    python taifex_tx/predict_tx.py --fetch-only                     # 只抓資料，不跑模型
    python taifex_tx/predict_tx.py --csv my_bars.csv --freq 5min    # 用自己的 K 線 CSV

輸出在 outputs/tx_<週期>_<時間>/ 資料夾，把整個資料夾 (或 summary.txt + prediction.csv) 帶回來分析即可。
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT))

import taifex_data as td  # noqa: E402

MODELS = {
    # 名稱: (模型, tokenizer, 最大 context)
    "mini": ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-Tokenizer-2k", 2048),
    "small": ("NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base", 512),
    "base": ("NeoQuasar/Kronos-base", "NeoQuasar/Kronos-Tokenizer-base", 512),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Kronos 台指期預測")
    p.add_argument("--freq", default="1D", choices=list(td.SUPPORTED_FREQS),
                   help="K 線週期。1D 用日行情 (可回溯數年)；分 K 用期交所最近 30 個交易日的逐筆成交")
    p.add_argument("--session", default="day", choices=["day", "night", "all"],
                   help="分 K 用哪個時段：day=日盤 08:45-13:45，night=夜盤，all=全部。日 K 固定用日盤")
    p.add_argument("--model", default="small", choices=list(MODELS))
    p.add_argument("--lookback", type=int, default=400, help="餵給模型的歷史 K 棒數 (small/base 最多 512)")
    p.add_argument("--pred-len", type=int, default=10, help="預測未來幾根 K 棒")
    p.add_argument("--sample-count", type=int, default=1,
                   help="每條路徑內部取樣幾次再平均 (Kronos 內建參數，越大越平滑、越慢)")
    p.add_argument("--paths", type=int, default=1,
                   help="獨立預測幾條路徑，用來看分布 (輸出 p10/p50/p90)。>1 時會用 predict_batch 一次跑完")
    p.add_argument("--T", type=float, default=1.0, help="取樣溫度")
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--holdout", type=int, default=0,
                   help="回測模式：藏掉最後 N 根，預測這 N 根並和實際比較 (會覆蓋 --pred-len)")
    p.add_argument("--device", default=None, help="cuda:0 / cpu，不填自動偵測")
    p.add_argument("--seed", type=int, default=None, help="固定亂數種子，讓結果可重現")
    p.add_argument("--holidays", default="",
                   help="未來 K 棒要跳過的假日，逗號分隔，例如 2027-01-01,2027-02-15")
    p.add_argument("--csv", default=None, help="改用自己的 K 線 CSV (需有時間欄與 open/high/low/close)")
    p.add_argument("--cache-dir", default=str(HERE / "data_cache"))
    p.add_argument("--out-dir", default=str(REPO_ROOT / "outputs"))
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--fetch-only", action="store_true", help="只抓資料存成 CSV，不跑模型")
    return p.parse_args(argv)


def load_model(name, device):
    from model import Kronos, KronosTokenizer, KronosPredictor  # 需要 torch
    model_id, tok_id, max_ctx = MODELS[name]
    print(f"載入模型 {model_id} / {tok_id} (第一次會從 Hugging Face 下載) ...", flush=True)
    tokenizer = KronosTokenizer.from_pretrained(tok_id)
    model = Kronos.from_pretrained(model_id)
    predictor = KronosPredictor(model, tokenizer, device=device, max_context=max_ctx)
    print(f"使用裝置：{predictor.device}", flush=True)
    return predictor, max_ctx


def run_paths(predictor, x_df, x_ts, y_ts, pred_len, args):
    """回傳 list[DataFrame]，每個是一條預測路徑。"""
    kw = dict(pred_len=pred_len, T=args.T, top_k=args.top_k, top_p=args.top_p,
              sample_count=args.sample_count, verbose=True)
    if args.paths <= 1:
        return [predictor.predict(df=x_df, x_timestamp=x_ts, y_timestamp=y_ts, **kw)]
    return predictor.predict_batch(df_list=[x_df] * args.paths, x_timestamp_list=[x_ts] * args.paths,
                                   y_timestamp_list=[y_ts] * args.paths, **kw)


def summarize(paths, y_ts):
    cols = ["open", "high", "low", "close", "volume", "amount"]
    stack = np.stack([p[cols].values for p in paths])  # (paths, pred_len, 6)
    mean = pd.DataFrame(stack.mean(axis=0), columns=cols)
    mean.insert(0, "timestamps", pd.Series(y_ts).values)
    close = stack[:, :, 3]
    mean["close_p10"] = np.percentile(close, 10, axis=0)
    mean["close_p50"] = np.percentile(close, 50, axis=0)
    mean["close_p90"] = np.percentile(close, 90, axis=0)
    long = []
    for i, p in enumerate(paths):
        d = p[cols].reset_index(drop=True).copy()
        d.insert(0, "timestamps", pd.Series(y_ts).values)
        d.insert(0, "path", i)
        long.append(d)
    return mean, pd.concat(long, ignore_index=True)


def evaluate(pred, actual, last_close):
    a = actual["close"].values
    p = pred["close"].values
    err = p - a
    dir_pred = np.sign(np.diff(np.r_[last_close, p]))
    dir_act = np.sign(np.diff(np.r_[last_close, a]))
    return {
        "close_MAE": float(np.mean(np.abs(err))),
        "close_RMSE": float(np.sqrt(np.mean(err ** 2))),
        "close_MAPE_pct": float(np.mean(np.abs(err) / a) * 100),
        "step_direction_hit_rate": float(np.mean(dir_pred == dir_act)),
        "final_direction_correct": bool(np.sign(p[-1] - last_close) == np.sign(a[-1] - last_close)),
        "actual_final_close": float(a[-1]),
        "pred_final_close": float(p[-1]),
    }


def plot(hist, pred, actual, out_path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 6))
    n = len(hist)
    xh = np.arange(n)
    xp = np.arange(n, n + len(pred))
    ax.plot(xh, hist["close"].values, color="#1f4e79", lw=1.2, label="History close")
    ax.plot(xp, pred["close"].values, color="#c0392b", lw=1.6, ls="--", label="Forecast (mean)")
    if "close_p10" in pred and not np.allclose(pred["close_p10"], pred["close_p90"]):
        ax.fill_between(xp, pred["close_p10"], pred["close_p90"], color="#c0392b", alpha=0.15,
                        label="p10-p90")
    if actual is not None:
        ax.plot(xp, actual["close"].values, color="#27ae60", lw=1.4, label="Actual")
    ts = pd.concat([hist["timestamps"], pred["timestamps"]], ignore_index=True)
    ticks = np.linspace(0, len(ts) - 1, 8).astype(int)
    ax.set_xticks(ticks)
    ax.set_xticklabels([pd.Timestamp(ts[i]).strftime("%m-%d %H:%M") for i in ticks], rotation=20)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _safe_console():
    """Windows 主控台 (cp950) 遇到無法顯示的字元時用 ? 取代，不要讓程式掛掉。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:  # noqa: BLE001
            pass


def main(argv=None):
    _safe_console()
    args = parse_args(argv)
    pred_len = args.holdout if args.holdout > 0 else args.pred_len
    max_ctx = MODELS[args.model][2]
    if args.lookback > max_ctx:
        print(f"[注意] lookback {args.lookback} 超過 {args.model} 的上限 {max_ctx}，改用 {max_ctx}")
        args.lookback = max_ctx

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sess_tag = "" if args.freq == "1D" else f"_{args.session}"
    out_dir = Path(args.out_dir) / f"tx_{args.freq}{sess_tag}_{args.model}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 資料
    print("== 1/3 抓取台指期資料 ==", flush=True)
    if args.csv:
        df = td.load_csv(args.csv)
    else:
        df = td.load_tx(args.freq, args.lookback + args.holdout, args.cache_dir, args.session)
    print(f"共 {len(df)} 根 K 棒：{df['timestamps'].iloc[0]} ~ {df['timestamps'].iloc[-1]}", flush=True)
    df.to_csv(out_dir / "data_all.csv", index=False, encoding="utf-8")

    need = args.lookback + args.holdout
    if len(df) < need:
        new_lb = len(df) - args.holdout
        if new_lb < 64:
            sys.exit(f"資料只有 {len(df)} 根，不夠預測。分 K 只能拿到最近 30 個交易日，請改用較小週期或縮短 lookback。")
        print(f"[注意] 資料只有 {len(df)} 根，lookback 從 {args.lookback} 調成 {new_lb}")
        args.lookback = new_lb

    if args.fetch_only:
        print(f"已存檔：{out_dir / 'data_all.csv'}")
        return

    if args.holdout > 0:
        hist = df.iloc[-(args.lookback + args.holdout):-args.holdout].reset_index(drop=True)
        actual = df.iloc[-args.holdout:].reset_index(drop=True)
        y_ts = actual["timestamps"].reset_index(drop=True)
    else:
        hist = df.iloc[-args.lookback:].reset_index(drop=True)
        actual = None
        holidays = [h for h in args.holidays.split(",") if h.strip()]
        y_ts = td.future_timestamps(hist["timestamps"].iloc[-1], pred_len, args.freq, args.session, holidays)

    x_df = hist[["open", "high", "low", "close", "volume", "amount"]].astype("float64")
    x_ts = pd.Series(pd.to_datetime(hist["timestamps"]).values)
    y_ts = pd.Series(pd.to_datetime(y_ts).values)

    # 2. 模型
    print("== 2/3 執行 Kronos 預測 ==", flush=True)
    if args.seed is not None:
        import random
        import torch
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    predictor, _ = load_model(args.model, args.device)
    t0 = time.time()
    paths = run_paths(predictor, x_df, x_ts, y_ts, pred_len, args)
    elapsed = time.time() - t0
    pred, paths_long = summarize(paths, y_ts)

    # 3. 輸出
    print("== 3/3 輸出結果 ==", flush=True)
    last_close = float(hist["close"].iloc[-1])
    pred["chg_from_last_close"] = pred["close"] - last_close
    pred["chg_pct"] = pred["chg_from_last_close"] / last_close * 100
    if actual is not None:
        pred["actual_close"] = actual["close"].values
        pred["actual_high"] = actual["high"].values
        pred["actual_low"] = actual["low"].values
    pred.round(2).to_csv(out_dir / "prediction.csv", index=False, encoding="utf-8")
    if args.paths > 1:
        paths_long.round(2).to_csv(out_dir / "paths.csv", index=False, encoding="utf-8")
    hist.to_csv(out_dir / "history_input.csv", index=False, encoding="utf-8")

    info = {
        "run_time": stamp,
        "symbol": "TX (臺股期貨, 連續近月)" if not args.csv else f"CSV: {args.csv}",
        "freq": args.freq,
        "session": args.session if args.freq != "1D" else "day (一般)",
        "model": MODELS[args.model][0],
        "tokenizer": MODELS[args.model][1],
        "lookback": args.lookback,
        "pred_len": pred_len,
        "sample_count": args.sample_count,
        "paths": args.paths,
        "T": args.T, "top_p": args.top_p, "top_k": args.top_k, "seed": args.seed,
        "holdout": args.holdout,
        "history_start": str(hist["timestamps"].iloc[0]),
        "history_end": str(hist["timestamps"].iloc[-1]),
        "last_close": last_close,
        "last_contract": str(hist["contract"].iloc[-1]),
        "pred_final_close": float(pred["close"].iloc[-1]),
        "pred_final_chg_pct": float(pred["chg_pct"].iloc[-1]),
        "inference_seconds": round(elapsed, 1),
    }
    if actual is not None:
        info["holdout_metrics"] = evaluate(pred, actual, last_close)
    with open(out_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    lines = [f"Kronos 台指期預測 {stamp}",
             f"週期 {args.freq} / 時段 {info['session']} / 模型 {args.model} / lookback {args.lookback} / "
             f"預測 {pred_len} 根 / paths {args.paths} / sample_count {args.sample_count}",
             f"歷史 {info['history_start']} ~ {info['history_end']}，最後收盤 {last_close:.0f} (契約 {info['last_contract']})",
             f"預測最後一根收盤 {info['pred_final_close']:.0f} ({info['pred_final_chg_pct']:+.2f}%)",
             "",
             pred.round(1).to_string(index=False)]
    if actual is not None:
        m = info["holdout_metrics"]
        lines += ["", "回測指標：" + json.dumps(m, ensure_ascii=False)]
    (out_dir / "summary.txt").write_text("\n".join(lines), encoding="utf-8")

    if not args.no_plot:
        try:
            title = f"TX {args.freq} Kronos-{args.model} forecast ({stamp})"
            plot(hist.tail(min(len(hist), max(120, pred_len * 4))).reset_index(drop=True),
                 pred, actual, out_dir / "chart.png", title)
        except Exception as e:  # noqa: BLE001
            print(f"畫圖失敗 (不影響結果)：{e}")

    print("\n".join(lines[:4]))
    print(f"\n[完成]，結果在：{out_dir}")


if __name__ == "__main__":
    main()
