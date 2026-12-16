#!/usr/bin/env python3
"""메이슨 'QQQ 실전 VWAP' 글을 장중 규칙으로 옮긴 백테스트 (15분봉·1시간봉)

규칙 (QQQ 정규장 09:30~16:00 뉴욕 시간, 신호는 QQQ, 매매는 QQQ 또는 TQQQ, 매수만):
  1) 세션 VWAP과 거래량 가중 표준편차 밴드(+1σ)를 개장부터 계산 (가격 = (고+저+종)/3)
  2) 어떤 봉이 +1σ 위에서 마감 → '돌파 후보'
  3) 그 뒤 눌림 봉이 저가로 +1σ 안을 찍었는데 종가는 다시 +1σ 위 → '위에서 지켜냄' → 다음 봉 시가 매수
  4) 종가가 VWAP 중심선 아래로 마감하면 판단을 접고 다음 봉 시가 매도
  5) 장 마감 봉 종가에는 무조건 정리 (밤새 들고 가지 않음)

무료 야후 데이터 한계: 15분봉은 최근 60일, 1시간봉은 최근 약 730일만 받을 수 있어요.

실행:  pip install yfinance pandas numpy
       python v2_vwap_intraday.py            # 결과: results/vwap_intraday.csv, 화면 표
       python v2_vwap_intraday.py --selftest
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")


def fetch(ticker, interval):
    import yfinance as yf
    period = "60d" if interval == "15m" else "730d"
    df = yf.download(ticker, period=period, interval=interval, prepost=False, auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    idx = df.index.tz_convert("America/New_York") if df.index.tz is not None else df.index.tz_localize("UTC").tz_convert("America/New_York")
    df.index = idx
    t = df.index.time
    return df[(t >= pd.Timestamp("09:30").time()) & (t < pd.Timestamp("16:00").time())]


def signals(q: pd.DataFrame) -> pd.Series:
    """봉마다 '이 봉 종가 기준 보유 여부'(다음 봉 시가에 반영)."""
    day = q.index.date
    tp = (q.High + q.Low + q.Close) / 3
    v = q.Volume.astype(float).clip(lower=1)
    g = pd.Series(day, q.index)
    vv = v.groupby(g).cumsum()
    vw = (tp * v).groupby(g).cumsum() / vv
    sd = np.sqrt(((tp * tp * v).groupby(g).cumsum() / vv - vw * vw).clip(lower=0))
    up = vw + sd
    hold = np.zeros(len(q), bool)
    c, l, u, m = q.Close.to_numpy(), q.Low.to_numpy(), up.to_numpy(), vw.to_numpy()
    last_of_day = pd.Series(day, q.index).ne(pd.Series(day, q.index).shift(-1)).to_numpy()
    st = broke = False
    for i in range(len(q)):
        if i == 0 or day[i] != day[i - 1]:
            st = broke = False
        if st and c[i] < m[i]:
            st = False
        elif not st:
            if broke and l[i] <= u[i] < c[i]:
                st = True
            elif c[i] > u[i] and sd.iloc[i] > 0:
                broke = True
            if c[i] < m[i]:
                broke = False
        if last_of_day[i]:
            st = False
        hold[i] = st
    return pd.Series(hold, q.index), pd.Series(last_of_day, q.index)


def backtest(q, px, cost):
    """q: 신호용 QQQ, px: 매매 종목(같은 시각 봉). 다음 봉 시가 체결, 마감 봉은 종가 청산."""
    hold, last = signals(q)
    px = px.reindex(q.index).ffill()
    o, c = px.Open.to_numpy(), px.Close.to_numpy()
    h, lst = hold.to_numpy(), last.to_numpy()
    eq, pos, entry, trades = [1.0], False, None, []
    V = 1.0
    for i in range(1, len(q)):
        # 직전 봉에서 정한 상태를 이번 봉 시가에 반영
        want = h[i - 1] and not lst[i - 1]
        if want and not pos:
            V *= 1 - cost
            entry, pos, mark = V, True, o[i]
        elif not want and pos and not lst[i - 1]:
            V *= o[i] / mark
            V *= 1 - cost
            trades.append(V / entry - 1)
            pos = False
        if pos:
            V *= c[i] / (mark if mark else c[i])
            mark = c[i]
            if lst[i]:                   # 마감 봉 종가 청산
                V *= 1 - cost
                trades.append(V / entry - 1)
                pos = False
        eq.append(V)
    eq = pd.Series(eq, q.index)
    t = np.array(trades)
    days = len(set(q.index.date))
    tot = eq.iloc[-1] - 1
    return dict(
        기간=f"{q.index[0].date()}~{q.index[-1].date()}", 거래일=days, 매매횟수=len(t),
        승률=float((t > 0).mean()) if len(t) else np.nan,
        평균손익=float(t.mean()) if len(t) else np.nan,
        손익비=float(t[t > 0].mean() / -t[t <= 0].mean()) if (t > 0).any() and (t <= 0).any() else np.nan,
        이익팩터=float(t[t > 0].sum() / -t[t <= 0].sum()) if (t > 0).any() and (t <= 0).any() else np.nan,
        누적수익=tot, 연환산=(1 + tot) ** (252 / days) - 1 if days else np.nan,
        MDD=float((eq / eq.cummax() - 1).min()),
        같은기간보유=float(px.Close.iloc[-1] / px.Open.iloc[0] - 1),
    )


def fake(interval, seed=1):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(end="2026-12-15", periods=60 if interval == "15m" else 500)
    step = 15 if interval == "15m" else 60
    rows = []
    p = 600.0
    for d in days:
        drift = rng.normal(0, 0.0015)
        for k in range(0, 390, step):
            ts = pd.Timestamp(d.date()) + pd.Timedelta(hours=9, minutes=30 + k)
            r = rng.normal(drift, 0.002 * np.sqrt(step / 15))
            o, cl = p, p * np.exp(r)
            rows.append((ts, o, max(o, cl) * 1.0007, min(o, cl) * 0.9993, cl, rng.lognormal(13, .5)))
            p = cl
    df = pd.DataFrame(rows, columns=["t", "Open", "High", "Low", "Close", "Volume"]).set_index("t")
    df.index = df.index.tz_localize("America/New_York")
    t = df.copy()
    r = t.Close.pct_change().fillna(0) * 3
    t["Close"] = 50 * (1 + r).cumprod()
    t["Open"] = t.Close.shift(1).fillna(50) * (1 + 3 * (df.Open / df.Close.shift(1) - 1).fillna(0))
    return df, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    rows = []
    for iv in ("15m", "1h"):
        if a.selftest:
            q, t = fake(iv)
        else:
            q, t = fetch("QQQ", iv), fetch("TQQQ", iv)
        for name, px in (("QQQ", q), ("TQQQ", t)):
            for cost in (0.0005, 0.001):
                r = backtest(q, px, cost)
                rows.append(dict(봉=iv, 매매종목=name, 편도비용=cost, **r))
    R = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    R.to_csv(os.path.join(OUT, "vwap_intraday.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(R.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
