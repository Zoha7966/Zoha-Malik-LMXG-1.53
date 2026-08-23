"""
feature_engineering.py
=======================
Turns (ticker, event_date) events into numeric market-reaction features.

Design decision worth flagging explicitly: your OHLCV is DAILY bars, not
intraday minute bars, so "5-minute return" / "15-minute return" from the
original assignment sketch aren't computable here. Instead we do a proper
daily event study:

  - day-of reaction   : close_t vs close_{t-1}
  - short drift        : close_{t+5} vs close_{t-1}   (does the move hold up?)
  - intraday range     : (high_t - low_t) / close_{t-1}
  - volume spike        : volume_t / mean(volume_{t-20..t-1})
  - high/low excursion  : (high_t - close_{t-1}) / close_{t-1}, same for low

The one addition beyond the original sketch: ABNORMAL RETURN.
A stock can move +2% purely because the whole market rallied 2% that day —
that's not the news having an effect, that's beta. We subtract the SPY
same-day return from every stock's return to isolate the company-specific
reaction. This is the textbook "market-adjusted return" event-study method,
and it materially changes which events look like real Spikes/Crashes versus
which just rode the market. For SPY-proxy events (market-wide news) there is
nothing to subtract — the market is its own benchmark — so their abnormal
return is just their own return.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ohlcv_loader import load_ohlcv, OHLCVIndex

VOL_BASELINE_DAYS = 20     # trading days used for the "normal" volume baseline
DRIFT_DAYS = 5             # how many sessions ahead we check for short-term drift
MARKET_PROXY = "SPY"


def _session_features(idx: OHLCVIndex, ticker: str, event_date: pd.Timestamp):
    """Compute the raw (non-market-adjusted) feature set for one ticker at
    one event date. Returns a dict, or None if there isn't enough history/
    future data around this event to compute every feature honestly."""
    if not idx.has_full_context(ticker, event_date, VOL_BASELINE_DAYS, DRIFT_DAYS):
        return None

    day0 = idx.session_row(ticker, event_date, 0)
    day_m1 = idx.session_row(ticker, event_date, -1)
    day_p5 = idx.session_row(ticker, event_date, DRIFT_DAYS)
    baseline = idx.window_before(ticker, event_date, VOL_BASELINE_DAYS)

    if day0 is None or day_m1 is None or day_p5 is None or baseline.empty:
        return None

    prev_close = day_m1["close"]
    if prev_close <= 0:
        return None

    avg_vol_baseline = baseline["volume"].mean()
    if avg_vol_baseline <= 0:
        return None

    return dict(
        ret_0d=(day0["close"] - prev_close) / prev_close,
        ret_5d=(day_p5["close"] - prev_close) / prev_close,
        high_change=(day0["high"] - prev_close) / prev_close,
        low_change=(day0["low"] - prev_close) / prev_close,
        intraday_range=(day0["high"] - day0["low"]) / prev_close,
        volume_ratio=day0["volume"] / avg_vol_baseline,
        event_session_date=day0["date"],
    )


def build_features(events: pd.DataFrame, ohlcv: pd.DataFrame | None = None,
                    verbose: bool = True) -> pd.DataFrame:
    """events: DataFrame with columns ticker, event_date, n_articles,
    article_ids (output of pipeline_lib.build_events).

    Returns a DataFrame with one row per event that had complete OHLCV
    context, with raw features PLUS the SPY-adjusted abnormal_return_0d /
    abnormal_return_5d used for clustering.
    """
    if ohlcv is None:
        ohlcv = load_ohlcv()
    idx = OHLCVIndex(ohlcv)

    # Precompute SPY's own day-of return for every session so every other
    # ticker can subtract it in O(1).
    spy_feats = {}
    spy_dates = idx.by_ticker[MARKET_PROXY]["date"]
    for d in spy_dates:
        f = _session_features(idx, MARKET_PROXY, d)
        if f is not None:
            spy_feats[d] = f

    rows = []
    dropped_no_context = 0
    dropped_no_spy = 0

    for _, ev in events.iterrows():
        ticker = ev["ticker"]
        event_date = pd.Timestamp(ev["event_date"])

        feat = _session_features(idx, ticker, event_date)
        if feat is None:
            dropped_no_context += 1
            continue

        session_date = feat["event_session_date"]
        spy = spy_feats.get(session_date)
        if spy is None:
            dropped_no_spy += 1
            continue

        # ── Abnormal (market-adjusted) return ────────────────────────────────
        # For a COMPANY, subtract SPY's same-day move so we isolate the
        # company-specific reaction instead of crediting it for a market rally.
        #
        # For the MARKET PROXY itself (SPY = market-wide news), there is nothing
        # to adjust against: the market IS the benchmark. Its abnormal return is
        # simply its own return. Setting it to 0 here (an earlier bug) made every
        # market-wide event mathematically Neutral, which silently destroyed the
        # label signal for ~94% of this dataset.
        is_market_proxy = (ticker == MARKET_PROXY)
        if is_market_proxy:
            abnormal_0d = feat["ret_0d"]
            abnormal_5d = feat["ret_5d"]
        else:
            abnormal_0d = feat["ret_0d"] - spy["ret_0d"]
            abnormal_5d = feat["ret_5d"] - spy["ret_5d"]

        rows.append(dict(
            ticker=ticker,
            is_market=is_market_proxy,
            event_date=event_date.date(),
            n_articles=ev["n_articles"],
            article_ids=ev["article_ids"],
            ret_0d=feat["ret_0d"],
            ret_5d=feat["ret_5d"],
            abnormal_return_0d=abnormal_0d,
            abnormal_return_5d=abnormal_5d,
            high_change=feat["high_change"],
            low_change=feat["low_change"],
            intraday_range=feat["intraday_range"],
            volume_ratio=feat["volume_ratio"],
        ))

    out = pd.DataFrame(rows)
    if verbose:
        print(f"  events in: {len(events):,}")
        print(f"  dropped (no OHLCV context, e.g. too near start/end of window): {dropped_no_context:,}")
        print(f"  dropped (SPY had no session that day): {dropped_no_spy:,}")
        print(f"  events with full features: {len(out):,}")
    return out


if __name__ == "__main__":
    import pipeline_lib as pl
    import datetime as dt

    df = pl.stream_load_clean()
    mapped = pl.map_targets(df)
    sessions = pl.nyse_sessions(mapped["publish_date"].min(),
                                 mapped["publish_date"].max() + dt.timedelta(days=20))
    _, events = pl.build_events(mapped, sessions)

    feats = build_features(events)
    print(feats.describe())
    feats.to_csv("event_features.csv", index=False)
    print("\nSaved event_features.csv")
