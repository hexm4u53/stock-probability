"""
Tech & Pharma Universe Deep-Dive + Heuristic Probability Generator

- Builds universe from S&P 500 (Wikipedia) + top pharma list (Wikipedia/aggregator).
- Uses yfinance to fetch price history & fundamentals.
- Computes simple, transparent heuristics and combines them into a 0-100 "probability score".
- Writes per-company CSV deep-dive files to ./dives/<TICKER>.csv and a master CSV.
- Slow, polite pace configurable with SLEEP_SECONDS.

DISCLAIMER: This is illustrative, not investment advice.
"""

import time
import os
import math
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime
from bs4 import BeautifulSoup
from scipy.stats import zscore

# --- Configuration ---
SLEEP_SECONDS = 1.5       # seconds between companies (slow, polite)
SEED = 42                 # reproducible randomness for tie-breaks (optional)
UNIVERSE_OUTPUT = "universe_probabilities.csv"
DEEP_DIVE_DIR = "dives"
HIST_DAYS = 365           # how many days of history to download for indicators
PROB_MIN = 0.0
PROB_MAX = 100.0

# --- Sources (used to build ticker lists; cited in output) ---
SOURCES = {
    "sp500_wikipedia": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "largest_biomedical": "https://en.wikipedia.org/wiki/List_of_largest_biomedical_companies_by_revenue"
}

# --- Utilities: fetch S&P 500 tickers from Wikipedia ---
def fetch_sp500_tickers():
    """Return list of tickers from Wikipedia S&P 500 table."""
    url = SOURCES["sp500_wikipedia"]
    print(f"Fetching S&P-500 constituents from Wikipedia: {url}")
    tables = pd.read_html(url)
    # the first table on the page is the constituents table
    df = tables[0]
    if 'Symbol' in df.columns:
        tickers = df['Symbol'].astype(str).str.replace('.', '-', regex=False).tolist()
    elif 'Ticker' in df.columns:
        tickers = df['Ticker'].astype(str).tolist()
    else:
        # fallback: look for first column that looks like tickers
        tickers = df.iloc[:,0].astype(str).tolist()
    tickers = [t.strip().upper() for t in tickers if isinstance(t, str) and t.strip()]
    return tickers

def fetch_top_pharma_tickers(limit=60):
    """
    Attempt to extract company names from the 'largest biomedical companies' page,
    then try to map to tickers using yfinance search. Returns tickers list.
    """
    url = SOURCES["largest_biomedical"]
    print(f"Fetching top biomedical company names: {url}")
    resp = requests.get(url, timeout=20)
    soup = BeautifulSoup(resp.text, "lxml")
    # Attempt to parse table rows for company names
    candidates = []
    table = soup.find("table")
    if table:
        for row in table.find_all("tr"):
            cols = row.find_all(["td", "th"])
            if len(cols) >= 3:
                name = cols[2].get_text(strip=True)
                if name and not name.lower().startswith("rank"):
                    candidates.append(name)
    # fallback: look for h3 or bold items
    if not candidates:
        for tag in soup.select("li, p, h3, strong"):
            txt = tag.get_text(strip=True)
            if txt and len(txt.split()) < 6 and any(c.isalpha() for c in txt):
                candidates.append(txt)
    candidates = list(dict.fromkeys(candidates))  # dedupe, preserve order

    # Try to map company names to tickers (best effort) using yfinance search
    tickers = []
    for name in candidates[:limit]:
        try:
            # yfinance's ticker lookup
            search = yf.utils.get_tickers(name)
            if search:
                # pick the first US-equity style ticker if present
                cand = None
                for t in search:
                    # prefer tickers without '.' (avoid ADR weirdness), uppercase
                    cand = t.upper()
                    break
                if cand and cand not in tickers:
                    tickers.append(cand)
            time.sleep(0.2)
        except Exception:
            continue
    return tickers

# --- Indicator calculations ---
def indicators_for_ticker(ticker, hist_days=HIST_DAYS):
    """
    Download price history and compute simple indicators:
    - recent_return_30d (%)
    - momentum_180d (%)
    - volatility_30d (std dev of daily returns)
    - pe_ratio (from info, if available)
    - market_cap (from info)
    Returns dict of metrics. Nulls allowed.
    """
    try:
        tk = yf.Ticker(ticker)
        info = tk.info or {}
        hist = tk.history(period=f"{hist_days}d", interval="1d", actions=False)
        metrics = {}
        metrics['ticker'] = ticker
        metrics['shortName'] = info.get('shortName') or info.get('longName') or ''
        metrics['sector'] = info.get('sector', '')
        metrics['industry'] = info.get('industry', '')
        metrics['marketCap'] = info.get('marketCap', np.nan)
        metrics['trailingPE'] = info.get('trailingPE', np.nan)
        metrics['forwardPE'] = info.get('forwardPE', np.nan)
        metrics['beta'] = info.get('beta', np.nan)
        # compute returns and volatility
        if hist is not None and len(hist) >= 10:
            hist = hist.dropna(subset=['Close'])
            hist['pct'] = hist['Close'].pct_change()
            # 30-day return (approx)
            if len(hist) >= 30:
                recent_return_30d = (hist['Close'].iloc[-1] / hist['Close'].iloc[-30] - 1) * 100.0
            else:
                recent_return_30d = (hist['Close'].iloc[-1] / hist['Close'].iloc[0] - 1) * 100.0
            # 180-day momentum
            if len(hist) >= 180:
                momentum_180d = (hist['Close'].iloc[-1] / hist['Close'].iloc[-180] - 1) * 100.0
            else:
                momentum_180d = (hist['Close'].iloc[-1] / hist['Close'].iloc[0] - 1) * 100.0
            vol30 = hist['pct'].tail(30).std() * math.sqrt(252) if len(hist) >= 30 else hist['pct'].std() * math.sqrt(252)
            metrics.update({
                'recent_return_30d_pct': float(recent_return_30d),
                'momentum_180d_pct': float(momentum_180d),
                'volatility_annualized': float(vol30 if not pd.isna(vol30) else np.nan),
                'last_close': float(hist['Close'].iloc[-1]),
                'hist_points': len(hist)
            })
        else:
            metrics.update({
                'recent_return_30d_pct': np.nan,
                'momentum_180d_pct': np.nan,
                'volatility_annualized': np.nan,
                'last_close': np.nan,
                'hist_points': 0
            })
        return metrics
    except Exception as e:
        print(f"  [!] Failed to fetch {ticker}: {e}")
        return None

# --- Heuristic probability function ---
def heuristic_probability(metrics):
    """
    Combine indicators into a heuristic score (0-100).
    Steps (explainable):
      - Positive momentum adds to score.
      - Lower volatility prefers higher score (less risk).
      - Attractive P/E adds modestly.
      - Market cap weighting (large caps assumed more stable -> slight boost).
    All components normalized and clamped.
    """
    # define components with safe defaults
    momentum = metrics.get('momentum_180d_pct', 0.0) or 0.0
    recent30 = metrics.get('recent_return_30d_pct', 0.0) or 0.0
    vol = metrics.get('volatility_annualized', np.nan)
    pe = metrics.get('trailingPE', np.nan)
    mcap = metrics.get('marketCap', np.nan)

    # momentum component: scale tanh for robustness
    momentum_score = math.tanh(max(min(momentum / 200.0, 3.0), -3.0)) * 50.0 + 50.0  # 0-100
    recent_score = math.tanh(max(min(recent30 / 50.0, 3.0), -3.0)) * 25.0 + 50.0       # 25-75 influence

    # volatility component: lower vol => boost. vol is annualized stdev (e.g., 0.40 = 40%)
    if not pd.isna(vol) and vol > 0:
        vol_score = max(0.0, 100.0 - (vol * 200.0))  # high vol reduces score
    else:
        vol_score = 50.0

    # pe component: moderate P/E is preferred; extremely high or very low reduce score.
    if not pd.isna(pe) and pe > 0:
        # typical desirable PE might be < 40 for this heuristic: map to 0-100
        pe_score = max(0.0, 100.0 - (max(pe - 25.0, 0.0) * 2.0))  # penalize pe above 25
    else:
        pe_score = 50.0

    # market cap: larger cap tends to be slightly favored for "stability"
    if not pd.isna(mcap) and mcap > 0:
        # scale log market cap (1e9 .. 1e12)
        mcap_log = math.log10(mcap)
        mcap_score = min(100.0, max(0.0, (mcap_log - 8.0) / 4.0 * 100.0))  # rough scaling
    else:
        mcap_score = 50.0

    # weights (explainable)
    w_mom = 0.35
    w_recent = 0.20
    w_vol = 0.20
    w_pe = 0.15
    w_mcap = 0.10

    raw = (momentum_score * w_mom +
           recent_score * w_recent +
           vol_score * w_vol +
           pe_score * w_pe +
           mcap_score * w_mcap)

    # normalize and jitter slightly for variety (but deterministic with seed if used)
    final = min(PROB_MAX, max(PROB_MIN, raw))
    return float(final)

# --- Main orchestration ---
def run_universe(sleep_seconds=SLEEP_SECONDS, limit=None):
    # prepare output dir
    os.makedirs(DEEP_DIVE_DIR, exist_ok=True)

    # build universe
    sp500 = fetch_sp500_tickers()
    pharma = fetch_top_pharma_tickers(limit=60)
    universe = []
    # combine and dedupe preserving order: sp500 first then pharma extras
    seen = set()
    for t in sp500 + pharma:
        t = t.upper().strip()
        if t and t not in seen:
            seen.add(t)
            universe.append(t)
    if limit:
        universe = universe[:limit]

    print(f"Universe size: {len(universe)} tickers (S&P + pharma extras).")
    print(f"Outputs will be written to: {UNIVERSE_OUTPUT} and {DEEP_DIVE_DIR}/<TICKER>.csv")
    print("Source lists:", SOURCES['sp500_wikipedia'], "and", SOURCES['largest_biomedical'])
    print("Beginning downloads... (press Ctrl+C to stop)\n")

    results = []
    try:
        for idx, ticker in enumerate(universe, start=1):
            print(f"[{idx:04d}/{len(universe)}] Processing {ticker} ...", end="", flush=True)
            metrics = indicators_for_ticker(ticker)
            if metrics is None:
                print(" FAILED")
                continue
            prob = heuristic_probability(metrics)
            metrics['heuristic_probability_pct'] = prob
            metrics['computed_at'] = datetime.utcnow().isoformat() + "Z"

            # write per-ticker CSV deep dive (single-row summary plus can include historical values later)
            df = pd.DataFrame([metrics])
            csv_path = os.path.join(DEEP_DIVE_DIR, f"{ticker}.csv")
            df.to_csv(csv_path, index=False)

            results.append(metrics)
            print(f" done — score: {prob:.2f}%  (wrote {csv_path})")

            time.sleep(sleep_seconds)

    except KeyboardInterrupt:
        print("\nInterrupted by user. Saving progress...")

    # final master CSV
    if results:
        master_df = pd.DataFrame(results)
        master_df.to_csv(UNIVERSE_OUTPUT, index=False)
        print(f"\nMaster results saved to {UNIVERSE_OUTPUT} ({len(results)} records).")
    else:
        print("No results to save.")

    return results

# --- Run if executed directly ---
if __name__ == "__main__":
    np.random.seed(SEED)
    results = run_universe()
    print("Finished.")

