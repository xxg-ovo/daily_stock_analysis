#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
US Stock Mover & Bullish Momentum Scanner (Nasdaq-100 / S&P 500 / Hot Tech)
---------------------------------------------------------------------------
Designed as an add-on step before `main.py` in `ZhuLinsen/daily_stock_analysis`.

What it does:
1. Preserves the user's own watchlist (`STOCK_LIST`, e.g. purchased holdings).
2. Scans a curated liquid universe of Nasdaq-100, S&P 500 leaders, and hot US
   tech / AI / semiconductor / growth stocks (plus optional Yahoo Finance live
   day-gainers / most-actives).
3. Computes 1-day return, 5-day return, volume ratio (vs. 20-day avg), and
   moving-average trend alignment (price vs. MA5 / MA20).
4. Selects top bullish-momentum candidates (potential uptrend signals) plus
   sharp absolute movers (risk/volatility alerts), excluding duplicates already
   in the user's watchlist.
5. Writes a Markdown summary to `reports/us_movers_scan.md` and prints the
   merged comma-separated ticker list to stdout (or `--output-env-file`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import requests

# Curated high-liquidity US universe:
# Covers Nasdaq-100 core constituents + S&P 500 tech/AI/semi/cloud/finance/energy/healthcare leaders.
US_CORE_UNIVERSE: Tuple[str, ...] = (
    # Mega-cap Tech & AI Platform
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "NFLX", "ORCL", "IBM",
    # Semiconductors & AI Infrastructure
    "AVGO", "AMD", "TSM", "ASML", "QCOM", "TXN", "AMAT", "LRCX", "KLAC", "MU",
    "INTC", "ARM", "MRVL", "SMCI", "SNPS", "CDNS", "NXPI", "ADI", "ON", "MCHP",
    "ANET", "DELL", "HPE", "VRT", "MPWR",
    # Cloud, SaaS, Data & Cybersecurity
    "PLTR", "CRM", "ADBE", "NOW", "INTU", "PANW", "CRWD", "FTNT", "ZS", "NET",
    "DDOG", "SNOW", "MDB", "WDAY", "TEAM", "APP", "UBER", "DASH", "ABNB", "SHOP",
    "TTD", "SPOT", "ADSK", "ROP", "FICO", "CSCO", "ACN",
    # Fintech, Crypto-linked & Consumer Internet
    "COIN", "HOOD", "PYPL", "XYZ", "SOFI", "V", "MA", "BKNG", "MELI", "PDD",
    "BABA", "JD", "RBLX", "DUOL",
    # AI Power, Energy & Industrials (S&P 500 movers)
    "CEG", "VST", "GEV", "GE", "CAT", "DE", "BA", "LMT", "RTX", "HON", "ETN",
    "XOM", "CVX", "NEE", "RKLB", "AXON",
    # Healthcare, Biotech & Consumer Staples/Discretionary (S&P 500 leaders)
    "LLY", "UNH", "JNJ", "ABBV", "MRK", "ISRG", "VRTX", "REGN", "AMGN", "GILD",
    "TMO", "COST", "WMT", "HD", "LOW", "MCD", "SBUX", "NKE", "DIS", "CMCSA",
    # Major US Financials (S&P 500 bellwethers)
    "JPM", "BAC", "GS", "MS", "WFC", "C", "BLK", "SCHW", "BRK-B",
)

YAHOO_SCREENER_IDS: Tuple[str, ...] = (
    "day_gainers",
    "most_actives",
    "day_losers",
)

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}


@dataclass
class StockSignal:
    ticker: str
    close: float
    pct_1d: float
    pct_5d: float
    vol_ratio: float
    ma5: float
    ma20: float
    above_ma5: bool
    above_ma20: bool
    ma_bullish: bool
    momentum_score: float
    mover_score: float
    category: str


def parse_stock_list(raw: str) -> List[str]:
    """Parse comma/newline/space separated ticker list while preserving order."""
    if not raw:
        return []
    tokens: List[str] = []
    seen = set()
    for part in raw.replace("\n", ",").replace(";", ",").split(","):
        t = part.strip().upper()
        if not t:
            continue
        if t not in seen:
            seen.add(t)
            tokens.append(t)
    return tokens


def is_valid_us_ticker(ticker: str) -> bool:
    """Filter out warrants, preferred shares, foreign suffixes, or malformed symbols."""
    if not ticker or len(ticker) > 5:
        return False
    if "." in ticker or "^" in ticker or "=" in ticker:
        return False
    if not all(ch.isalpha() or ch == "-" for ch in ticker):
        return False
    return True


def fetch_yahoo_screener_tickers(limit_per_list: int = 12, timeout: int = 8) -> List[str]:
    """Optionally enrich the scan universe with live US day gainers / actives / losers."""
    extra: List[str] = []
    seen = set()
    for scr_id in YAHOO_SCREENER_IDS:
        url = (
            "https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved"
            f"?formatted=false&lang=en-US&region=US&scrIds={scr_id}&count={limit_per_list}"
        )
        try:
            resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout)
            if resp.status_code != 200:
                continue
            data = resp.json()
            results = data.get("finance", {}).get("result") or []
            if not results:
                continue
            quotes = results[0].get("quotes") or []
            for q in quotes:
                sym = str(q.get("symbol", "")).strip().upper()
                market_cap = q.get("marketCap") or 0
                price = q.get("regularMarketPrice") or 0
                # Filter out small/speculative tickers: require >= $10B market cap & >= $10 price
                if (
                    is_valid_us_ticker(sym)
                    and market_cap >= 10_000_000_000
                    and price >= 10.0
                    and sym not in seen
                ):
                    seen.add(sym)
                    extra.append(sym)
        except Exception:
            continue
    return extra


def compute_signal_from_series(
    ticker: str,
    closes: Sequence[float],
    volumes: Sequence[float],
) -> Optional[StockSignal]:
    """Compute momentum & anomaly metrics from daily closes and volumes."""
    valid_pairs = [
        (float(c), float(v) if v is not None and not math.isnan(float(v)) else 0.0)
        for c, v in zip(closes, volumes)
        if c is not None and not math.isnan(float(c)) and float(c) > 0
    ]
    if len(valid_pairs) < 6:
        return None

    c_vals = [p[0] for p in valid_pairs]
    v_vals = [p[1] for p in valid_pairs]

    latest_close = c_vals[-1]
    prev_close = c_vals[-2]
    if prev_close <= 0:
        return None

    pct_1d = ((latest_close - prev_close) / prev_close) * 100.0
    base_5d = c_vals[-6] if len(c_vals) >= 6 else c_vals[0]
    pct_5d = ((latest_close - base_5d) / base_5d) * 100.0 if base_5d > 0 else 0.0

    ma5 = sum(c_vals[-5:]) / 5.0
    ma20_window = c_vals[-20:] if len(c_vals) >= 20 else c_vals
    ma20 = sum(ma20_window) / len(ma20_window)

    # Compare latest completed volume against preceding 20-day average volume
    hist_vols = [v for v in v_vals[-21:-1] if v > 0]
    latest_vol = v_vals[-1]
    avg_vol = (sum(hist_vols) / len(hist_vols)) if hist_vols else 0.0
    vol_ratio = (latest_vol / avg_vol) if avg_vol > 0 else 1.0

    above_ma5 = latest_close >= ma5
    above_ma20 = latest_close >= ma20
    ma_bullish = ma5 >= ma20 and above_ma5 and above_ma20

    # Potential uptrend score: favors positive 1D move, healthy 5D trend,
    # above MA5/MA20, and rising volume confirmation (capped to avoid extreme noise).
    vol_bonus = min(max(vol_ratio - 1.0, 0.0), 3.0) * 1.8
    trend_bonus = (2.0 if above_ma20 else -1.5) + (1.5 if above_ma5 else 0.0) + (1.5 if ma_bullish else 0.0)
    momentum_score = (pct_1d * 1.35) + (max(min(pct_5d, 25.0), -15.0) * 0.25) + vol_bonus + trend_bonus

    # Volatility / mover alert score: catches both sharp surges and sharp drops
    mover_score = abs(pct_1d) * 1.4 + min(max(vol_ratio - 1.0, 0.0), 4.0) * 1.5

    if pct_1d >= 2.0 and ma_bullish and vol_ratio >= 1.1:
        category = "放量多头启动"
    elif pct_1d >= 3.0:
        category = "强势上涨异动"
    elif pct_1d <= -3.5:
        category = "大幅回调预警"
    elif pct_1d >= 1.5 and above_ma20:
        category = "温和上行趋势"
    else:
        category = "常规波动"

    return StockSignal(
        ticker=ticker,
        close=latest_close,
        pct_1d=pct_1d,
        pct_5d=pct_5d,
        vol_ratio=vol_ratio,
        ma5=ma5,
        ma20=ma20,
        above_ma5=above_ma5,
        above_ma20=above_ma20,
        ma_bullish=ma_bullish,
        momentum_score=momentum_score,
        mover_score=mover_score,
        category=category,
    )


def fetch_signals_yfinance(tickers: Sequence[str]) -> Dict[str, StockSignal]:
    """Primary fast batch loader using yfinance (pre-installed in GitHub Actions)."""
    import yfinance as yf  # type: ignore

    signals: Dict[str, StockSignal] = {}
    chunk_size = 50
    for i in range(0, len(tickers), chunk_size):
        chunk = list(tickers[i : i + chunk_size])
        try:
            df = yf.download(
                tickers=chunk,
                period="35d",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
        except Exception as exc:
            print(f"[scan_us_movers] yfinance batch error: {exc}", file=sys.stderr)
            continue

        if df is None or df.empty:
            continue

        is_multi = hasattr(df.columns, "levels") and len(df.columns.levels) > 1
        for sym in chunk:
            try:
                if is_multi:
                    if sym not in df.columns.get_level_values(0):
                        continue
                    sub = df[sym].dropna(subset=["Close"])
                else:
                    if len(chunk) != 1:
                        continue
                    sub = df.dropna(subset=["Close"])
                if sub.empty:
                    continue
                sig = compute_signal_from_series(
                    sym,
                    sub["Close"].tolist(),
                    sub["Volume"].tolist() if "Volume" in sub.columns else [0.0] * len(sub),
                )
                if sig is not None:
                    signals[sym] = sig
            except Exception:
                continue
    return signals


def _fetch_single_yahoo_chart(ticker: str, timeout: int = 8) -> Optional[StockSignal]:
    """Lightweight HTTP fallback using Yahoo Finance v8 chart API (no yfinance needed)."""
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
        "?range=2mo&interval=1d&includePrePost=false"
    )
    try:
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout)
        if resp.status_code != 200:
            return None
        payload = resp.json()
        result = (payload.get("chart", {}).get("result") or [None])[0]
        if not result:
            return None
        quote = (result.get("indicators", {}).get("quote") or [{}])[0]
        closes = quote.get("close") or []
        volumes = quote.get("volume") or [0.0] * len(closes)
        return compute_signal_from_series(ticker, closes, volumes)
    except Exception:
        return None


def fetch_signals_http_fallback(tickers: Sequence[str], max_workers: int = 12) -> Dict[str, StockSignal]:
    """Concurrent Yahoo Finance chart API fallback when yfinance is unavailable."""
    signals: Dict[str, StockSignal] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {pool.submit(_fetch_single_yahoo_chart, sym): sym for sym in tickers}
        for fut in concurrent.futures.as_completed(future_map):
            sym = future_map[fut]
            try:
                sig = fut.result()
                if sig is not None:
                    signals[sym] = sig
            except Exception:
                continue
    return signals


def select_top_movers(
    signals: Dict[str, StockSignal],
    exclude: Iterable[str],
    top_n: int = 6,
    min_abs_pct: float = 2.0,
) -> List[StockSignal]:
    """
    Pick a balanced set of movers:
    - Majority (~70%): top bullish-momentum / potential-uptrend candidates.
    - Remainder (~30%): biggest sharp drops / extreme volatility alerts.
    """
    if top_n <= 0:
        return []

    excluded = {t.upper() for t in exclude}
    pool = [s for t, s in signals.items() if t.upper() not in excluded]
    if not pool:
        return []

    bullish_quota = max(1, round(top_n * 0.7))
    alert_quota = max(0, top_n - bullish_quota)

    # 1. Bullish momentum candidates: positive day move, ideally above MA20 / with volume
    bullish_strict = [
        s for s in pool if s.pct_1d >= min_abs_pct and (s.above_ma20 or s.pct_1d >= 4.0)
    ]
    bullish_fallback = [s for s in pool if s.pct_1d > 0]
    bullish_candidates = sorted(
        bullish_strict if len(bullish_strict) >= bullish_quota else bullish_fallback,
        key=lambda s: s.momentum_score,
        reverse=True,
    )

    selected: List[StockSignal] = []
    selected_tickers = set()
    for s in bullish_candidates:
        if len(selected) >= bullish_quota:
            break
        selected.append(s)
        selected_tickers.add(s.ticker)

    # 2. Sharp volatility / pullback alerts (especially notable drops or huge volume spikes)
    if alert_quota > 0:
        drop_candidates = [
            s for s in pool
            if s.ticker not in selected_tickers and s.pct_1d <= -min_abs_pct
        ]
        drop_candidates.sort(key=lambda s: s.mover_score, reverse=True)
        for s in drop_candidates:
            if len(selected) >= top_n:
                break
            selected.append(s)
            selected_tickers.add(s.ticker)

    # 3. Fill any remaining slots with highest overall mover_score
    if len(selected) < top_n:
        rest = [s for s in pool if s.ticker not in selected_tickers]
        rest.sort(key=lambda s: s.mover_score, reverse=True)
        for s in rest:
            if len(selected) >= top_n:
                break
            selected.append(s)
            selected_tickers.add(s.ticker)

    return selected


def write_scan_report(
    report_path: Path,
    base_stocks: Sequence[str],
    selected: Sequence[StockSignal],
    total_scanned: int,
) -> None:
    """Save a Markdown summary of the US mover scan into reports/."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    now_str = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S (UTC+8)")
    lines = [
        "# 美股纳指100 / 标普500 异动与潜在趋势雷达扫描",
        "",
        f"- 扫描时间: {now_str}",
        f"- 扫描样本数: {total_scanned} 只高流动性美股（热门科技 + 纳指100 + 标普500核心龙头）",
        f"- 用户自选持仓 ({len(base_stocks)} 只): `{', '.join(base_stocks) if base_stocks else '未配置'}`",
        f"- 自动追加异动股 ({len(selected)} 只): `{', '.join(s.ticker for s in selected) if selected else '无'}`",
        "",
        "| 代码 | 最新价($) | 1日涨跌 | 5日涨跌 | 量比(20日) | 均线状态 | 异动分类 |",
        "| :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    for s in selected:
        ma_desc = "多头(站上MA5/20)" if s.ma_bullish else ("站上MA20" if s.above_ma20 else "MA20下方")
        lines.append(
            f"| **{s.ticker}** | {s.close:.2f} | {s.pct_1d:+.2f}% | {s.pct_5d:+.2f}% "
            f"| {s.vol_ratio:.2f}x | {ma_desc} | {s.category} |"
        )
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan US Nasdaq-100 / S&P 500 movers and merge into STOCK_LIST")
    parser.add_argument(
        "--base-stocks",
        default=os.environ.get("STOCK_LIST", ""),
        help="Comma-separated user watchlist / holdings",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=int(os.environ.get("US_MOVER_TOP_N", "6") or "6"),
        help="Number of extra US movers to append (default: 6)",
    )
    parser.add_argument(
        "--min-abs-pct",
        type=float,
        default=float(os.environ.get("US_MOVER_MIN_ABS_PCT", "2.0") or "2.0"),
        help="Minimum absolute daily pct move for priority alert (default: 2.0)",
    )
    parser.add_argument(
        "--enable-live-screener",
        action="store_true",
        default=os.environ.get("US_MOVER_LIVE_SCREENER", "true").lower() in ("1", "true", "yes", "on"),
        help="Also include live Yahoo Finance US day gainers / most actives / losers",
    )
    parser.add_argument(
        "--report-path",
        default="reports/us_movers_scan.md",
        help="Path to write Markdown scan summary",
    )
    parser.add_argument(
        "--output-file",
        default="",
        help="Optional file path to write the merged comma-separated STOCK_LIST",
    )
    args = parser.parse_args()

    base_stocks = parse_stock_list(args.base_stocks)
    universe: List[str] = list(US_CORE_UNIVERSE)
    if args.enable_live_screener:
        live_extra = fetch_yahoo_screener_tickers(limit_per_list=10)
        for sym in live_extra:
            if sym not in universe:
                universe.append(sym)

    print(
        f"[scan_us_movers] 正在扫描 {len(universe)} 只美股（热门科技 + 纳指100 + 标普500）...",
        file=sys.stderr,
    )

    signals: Dict[str, StockSignal] = {}
    try:
        import yfinance  # noqa: F401
        signals = fetch_signals_yfinance(universe)
    except ImportError:
        print("[scan_us_movers] 未检测到 yfinance，自动切换到 Yahoo Chart HTTP 接口...", file=sys.stderr)
    except Exception as exc:
        print(f"[scan_us_movers] yfinance 批量扫描异常({exc})，尝试 HTTP 回退...", file=sys.stderr)

    if len(signals) < 10:
        signals = fetch_signals_http_fallback(universe)

    selected = select_top_movers(
        signals=signals,
        exclude=base_stocks,
        top_n=args.top_n,
        min_abs_pct=args.min_abs_pct,
    )

    merged = list(base_stocks)
    for s in selected:
        if s.ticker not in merged:
            merged.append(s.ticker)

    merged_str = ",".join(merged)

    if args.report_path:
        try:
            write_scan_report(Path(args.report_path), base_stocks, selected, len(signals))
        except Exception as exc:
            print(f"[scan_us_movers] 写入报告失败: {exc}", file=sys.stderr)

    print(f"[scan_us_movers] 成功获取 {len(signals)} 只有效行情，筛选出 {len(selected)} 只重点异动股:", file=sys.stderr)
    for s in selected:
        print(
            f"  - {s.ticker:<5} 价=${s.close:>7.2f} | 1日={s.pct_1d:+6.2f}% | 5日={s.pct_5d:+6.2f}% | "
            f"量比={s.vol_ratio:4.2f}x | {s.category}",
            file=sys.stderr,
        )

    if args.output_file:
        out_path = Path(args.output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(merged_str, encoding="utf-8")

    # Print ONLY the merged STOCK_LIST to stdout for clean shell capture
    print(merged_str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
