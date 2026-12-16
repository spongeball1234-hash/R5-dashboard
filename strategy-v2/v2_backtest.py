#!/usr/bin/env python3
"""TQQQ 자동매매 전략 v2 백테스트 (R5 대체 후보 비교)

신호는 모두 QQQ 종가로 계산하고, 매매는 다음 거래일 시가에 해요.
TQQQ가 없던 2010년 2월 이전은 QQQ 3배 합성 시리즈(운용보수 + 2배 차입비용 반영)를 써요.

실행 (내 PC):
    pip install yfinance pandas numpy matplotlib
    python v2_backtest.py                # 야후에서 받아서 전체 실행 (data/ 에 CSV 저장)
    python v2_backtest.py --offline      # data/ 에 저장된 CSV로만 실행
    python v2_backtest.py --cost 0.002   # 편도 비용 0.2%로 민감도 확인
    python v2_backtest.py --selftest     # 가짜 가격으로 코드 동작만 확인
    python v2_backtest.py --today        # 추천 전략의 오늘 목표 비중만 출력

결과: results/summary.csv, results/periods.csv, results/oos.csv, results/report.md, results/equity.png
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "results")

# ─────────────────────── 기본 가정 ───────────────────────
COST = 0.001          # 편도 매매비용(수수료+슬리피지) 0.1%
TQQQ_FEE = 0.0095     # TQQQ 운용보수(연)
SWAP_SPREAD = 0.004   # 차입 스프레드(연). 차입비용 = 2 × (단기금리 + 스프레드)
TQQQ_START = "2010-02-11"
IS_END = "2012-12-31"   # 표본 내(파라미터 고르기) 구간 끝
OOS_START = "2013-01-01"

PERIODS = {
    "2000-02": ("2000-01-01", "2002-12-31"),
    "2008": ("2008-01-01", "2008-12-31"),
    "2020": ("2020-01-01", "2020-12-31"),
    "2022": ("2022-01-01", "2022-12-31"),
}

TICKERS = {
    "QQQ": "QQQ", "TQQQ": "TQQQ", "IRX": "^IRX",
    "HY": "VWEHX", "TR": "VFITX",          # 하이일드 채권펀드 ÷ 중기국채 펀드 (1990년대부터, HYG/IEF 대용)
    "HYG": "HYG", "IEF": "IEF",
    "RSP": "RSP", "SPY": "SPY",            # 시장 폭 대용: 동일가중 ÷ 시총가중 (2003년부터)
}


# ─────────────────────── 데이터 ───────────────────────
def fetch(offline: bool = False) -> dict[str, pd.DataFrame]:
    os.makedirs(DATA, exist_ok=True)
    out = {}
    for key, tk in TICKERS.items():
        path = os.path.join(DATA, f"{key}.csv")
        if offline or os.path.exists(path) and not _stale(path):
            if os.path.exists(path):
                out[key] = pd.read_csv(path, index_col=0, parse_dates=True)
            continue
        import yfinance as yf
        df = yf.download(tk, start="1993-01-01", auto_adjust=False, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if df.empty:
            print(f"[경고] {tk} 데이터를 못 받았어요", file=sys.stderr)
            continue
        df = df[[c for c in ("Open", "High", "Low", "Close", "Adj Close", "Volume") if c in df]].dropna(subset=["Close"])
        df.to_csv(path)
        out[key] = df
    return out


def _stale(path: str) -> bool:
    import time
    return time.time() - os.path.getmtime(path) > 12 * 3600


def build(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """한 표로 합치기. 모든 가격은 날짜 정렬, QQQ 거래일 기준."""
    q = raw["QQQ"].copy()
    idx = q.index
    f = q["Adj Close"] / q["Close"]
    D = pd.DataFrame(index=idx)
    D["qo"], D["qc"] = q["Open"] * f, q["Adj Close"]        # 배당 포함(총수익) QQQ
    D["qpc"], D["qpo"] = q["Close"], q["Open"]                # 가격 수익(합성 TQQQ용)
    D["qh"], D["ql"] = q["High"] * f, q["Low"] * f
    D["qv"] = q["Volume"] if "Volume" in q else 1.0
    irx = raw.get("IRX")
    rf = (irx["Close"].reindex(idx).ffill() / 100) if irx is not None else pd.Series(0.02, idx)
    D["rf"] = rf.fillna(0.0).clip(lower=0)                    # 연율
    # 합성 TQQQ: 3 × QQQ 가격수익 − (보수 + 2×(금리+스프레드))/252
    pr = D["qpc"].pct_change().fillna(0.0)
    drag = (TQQQ_FEE + 2 * (D["rf"] + SWAP_SPREAD)) / 252
    sc = (1 + (3 * pr - drag)).clip(lower=1e-6).cumprod()
    so = sc.shift(1) * (1 + 3 * (D["qpo"] / D["qpc"].shift(1) - 1))
    so.iloc[0] = sc.iloc[0]
    t = raw.get("TQQQ")
    if t is not None and len(t):
        ft = t["Adj Close"] / t["Close"]
        to, tc = (t["Open"] * ft).reindex(idx), t["Adj Close"].reindex(idx)
        d0 = tc.first_valid_index()
        k = sc.loc[d0] / tc.loc[d0]                           # 실제 TQQQ를 합성 시리즈 수준에 이어 붙이기
        use = idx >= d0
        sc = sc.where(~use, tc * k)
        so = so.where(~use, to * k)
        D["tqqq_real_from"] = str(d0.date())
    D["to"], D["tc"] = so, sc
    # 신용: 하이일드 ÷ 중기국채 (총수익)
    if "HY" in raw and "TR" in raw:
        D["credit"] = (raw["HY"]["Adj Close"] / raw["TR"]["Adj Close"]).reindex(idx).ffill()
    if "RSP" in raw and "SPY" in raw:
        D["breadth"] = (raw["RSP"]["Adj Close"] / raw["SPY"]["Adj Close"]).reindex(idx).ffill()
    return D.dropna(subset=["qc", "qo", "tc", "to"])


# ─────────────────────── 지표 ───────────────────────
def sma(s, n):
    return s.rolling(n, min_periods=n).mean()


def rvol(s, n):
    return np.log(s).diff().rolling(n, min_periods=n).std() * math.sqrt(252)


def rsi(s, n):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def hysteresis(on_cond, off_cond, init=False):
    """on_cond가 참이면 켜고 off_cond가 참이면 끄고, 둘 다 아니면 직전 상태 유지."""
    st, out = init, np.zeros(len(on_cond), bool)
    on, off = on_cond.to_numpy(), off_cond.to_numpy()
    for i in range(len(on)):
        if on[i]:
            st = True
        elif off[i]:
            st = False
        out[i] = st
    return pd.Series(out, on_cond.index)


# ─────────────────────── 전략 (반환: 종가 기준 목표 TQQQ 비중 0~1) ───────────────────────
def s_qqq_like(D):           # 비교용: TQQQ 1/3 = QQQ와 비슷한 노출
    return pd.Series(1 / 3, D.index)


def s_hold(D):
    return pd.Series(1.0, D.index)


def s_r5(D):
    """R5 (2026-09 확정본, 채팅 기록의 규칙을 다시 옮김)."""
    c = D["qc"]
    ma145, ma20, ma3 = sma(c, 145), sma(c, 20), sma(c, 3)
    v10, r7 = rvol(c, 10), rsi(c, 7)
    cn, m145, m20, m3, vv, rr = (x.to_numpy() for x in (c, ma145, ma20, ma3, v10, r7))
    m20up = (ma20.diff() > 0).to_numpy()
    w = np.zeros(len(c))
    trend = base_hi = hv = dip = emg = False
    base_hi = True
    for i in range(len(c)):
        if np.isnan(m145[i]) or np.isnan(vv[i]):
            continue
        if cn[i] > m145[i] * 1.005:
            trend = True
        elif cn[i] < m145[i] * 0.99:
            trend = False
        if vv[i] > 0.22:
            hv = True
        elif vv[i] < 0.18:
            hv = False
        if emg:
            if cn[i] > m3[i] and vv[i] < 0.60:
                emg = False
        elif cn[i] < m20[i] and vv[i] > 0.50:
            emg = True
        if emg:
            w[i] = 0.0
            dip = False
            continue
        if trend:
            dip = False
            if cn[i] < m20[i] * 0.995:
                base_hi = False
            elif cn[i] > m20[i] * 1.0125 and m20up[i]:
                base_hi = True
            x = 1.0 if base_hi else 0.7
            w[i] = min(x, 0.6) if hv else x
        else:
            if not dip and rr[i] < 25:
                dip = True
            elif dip and rr[i] > 55:
                dip = False
            w[i] = 0.7 if dip else 0.0
    return pd.Series(w, c.index)


def s_trend_vol(D, ma=200, vol_hi=0.25, buf=0.01):
    """① 추세 + 변동성 필터: 200일선 위·변동성 낮음 → 100%, 200일선 위·변동성 높음 → 1/3, 아래 → 0."""
    c = D["qc"]
    m, v = sma(c, ma), rvol(c, 20)
    trend = hysteresis(c > m * (1 + buf / 2), c < m * (1 - buf))
    calm = hysteresis(v < vol_hi - 0.03, v > vol_hi, init=True)
    w = np.where(trend & calm, 1.0, np.where(trend, 1 / 3, 0.0))
    return pd.Series(w, c.index).where(m.notna() & v.notna(), 0.0)


def _vt(D, target):
    v = rvol(D["qc"], 20).ewm(span=10, adjust=False).mean()
    w = (target / (3 * v)).clip(upper=1.0)
    return np.floor(w * 10) / 10            # 10% 단위로 끊어서 잦은 매매 줄이기


def s_voltarget(D, target=0.45, ma=200, buf=0.01):
    """② 변동성 맞춤 비중: TQQQ 예상 변동성이 목표(연)에 맞게 비중 조절, 200일선 아래면 0."""
    c = D["qc"]
    m = sma(c, ma)
    trend = hysteresis(c > m * (1 + buf / 2), c < m * (1 - buf))
    w = _vt(D, target).where(trend, 0.0)
    return w.where(m.notna(), 0.0).fillna(0.0)


def _votes(D, use_breadth=False):
    # 신호마다 여유 폭을 둬서 경계선 근처에서 매일 뒤집히지 않게 해요
    c = D["qc"]
    m200, mom, v20 = sma(c, 200), c / c.shift(126), rvol(c, 20)
    sig = {
        "trend": hysteresis(c > m200 * 1.005, c < m200 * 0.99),
        "mom": hysteresis(mom > 1.02, mom < 0.98),
        "vol": hysteresis(v20 < 0.22, v20 > 0.25, init=True),
    }
    if "credit" in D:
        cr = D["credit"]
        mc = sma(cr, 100)
        sig["credit"] = hysteresis(cr > mc * 1.002, cr < mc * 0.998, init=True)
    if use_breadth and "breadth" in D:
        b = D["breadth"]
        mb = sma(b, 100)
        sig["breadth"] = hysteresis(b > mb * 1.002, b < mb * 0.998, init=True) | mb.isna()
    S = pd.DataFrame(sig)
    ok = sma(c, 200).notna()
    return S.sum(axis=1).where(ok, 0), S.shape[1]


def s_vote(D, use_breadth=False):
    """③ 여러 신호 투표: 추세·모멘텀·변동성·신용(·폭) 중 찬성 수로 비중."""
    n, k = _votes(D, use_breadth)
    w = ((n - (k - 3)) / 3).clip(0, 1)        # 4개 중 4=100%, 3=67%, 2=33%, 1 이하=0
    return np.round(w, 2)


def s_vote_vt(D, target=0.45):
    """④ 투표 × 변동성 맞춤 (①~③ 결합)."""
    w = s_vote(D) * _vt(D, target)
    return (np.floor(w * 10) / 10).fillna(0.0)


def credit_ok(D):
    if "credit" not in D:
        return pd.Series(True, D.index)
    cr = D["credit"]
    mc = sma(cr, 100)
    return hysteresis(cr > mc * 1.002, cr < mc * 0.998, init=True) | mc.isna()


def s_r5_credit(D):
    """⑥ R5 + 신용 안전장치: 하이일드÷국채 비율이 100일 평균 아래로 꺾이면 R5 신호를 무시하고 현금."""
    return s_r5(D).where(credit_ok(D), 0.0)


def s_r5_vote(D):
    """⑦ R5 + 투표 안전장치: 4신호 중 찬성이 1개 이하면 현금 (R5의 약세장 반등 매수를 막음)."""
    n, k = _votes(D)
    return s_r5(D).where(n >= k - 2, 0.0)


# ─────────────── ⑤ VWAP (메이슨 글을 일봉·월간 기준으로 옮김) ───────────────
def anchored_vwap(D, key):
    """key가 바뀔 때마다 새로 시작하는 VWAP과 거래량 가중 표준편차(트레이딩뷰 방식, 가격=(고+저+종)/3)."""
    tp = (D["qh"] + D["ql"] + D["qc"]) / 3
    v = D["qv"].astype(float).clip(lower=1)
    g = key
    pv, vv, p2v = (tp * v).groupby(g).cumsum(), v.groupby(g).cumsum(), (tp * tp * v).groupby(g).cumsum()
    vw = pv / vv
    sd = np.sqrt((p2v / vv - vw * vw).clip(lower=0))
    return vw, sd


def s_vwap_band(D, period="M", k=1.0):
    """⑤a 월간 VWAP 밴드: 종가가 +1σ 위로 마감한 뒤, 눌림에서 저가가 +1σ 안을 찍고도 종가는 위에서 끝나면(지켜냄) 매수.
    종가가 VWAP 중심선 아래로 내려오면 판단을 접고 매도."""
    key = D.index.to_period(period)
    vw, sd = anchored_vwap(D, key)
    up = vw + k * sd
    c, l = D["qc"].to_numpy(), D["ql"].to_numpy()
    u, m = up.to_numpy(), vw.to_numpy()
    w = np.zeros(len(D))
    broke = hold = False
    prevkey = None
    for i in range(len(D)):
        if key[i] != prevkey:          # 새 달: 돌파 기억은 지우되 보유는 중심선 규칙으로만 정리
            broke, prevkey = False, key[i]
        if hold and c[i] < m[i]:
            hold = False
        if not hold:
            if c[i] > u[i] and sd.iloc[i] > 0:
                broke = True
            elif broke and l[i] <= u[i] and c[i] > u[i]:
                hold = True
            if broke and c[i] < m[i]:
                broke = False
        if broke and not hold and i > 0 and l[i] <= u[i] < c[i]:
            hold = True
        w[i] = 1.0 if hold else 0.0
    return pd.Series(w, D.index)


def s_vwap_wm(D):
    """⑤b 주간·월간 VWAP: 종가가 주간 VWAP과 월간 VWAP 둘 다 위면 보유, 월간 VWAP 아래로 마감하면 매도."""
    wv, _ = anchored_vwap(D, D.index.to_period("W"))
    mv, _ = anchored_vwap(D, D.index.to_period("M"))
    pm = mv.groupby(D.index.to_period("M")).transform("last").shift(1)   # 직전 달 최종 VWAP
    c = D["qc"]
    on = (c > wv) & (c > mv) & (c > pm)
    off = c < mv
    return hysteresis(on, off).astype(float)


# ─────────────────────── 엔진 ───────────────────────
def run(D, w_target, cost=COST, band=0.0, start=None, end=None):
    """종가 t의 목표비중을 t+1 시가에 체결. 현금은 단기국채 금리."""
    X = D.loc[start:end]
    wt = w_target.reindex(X.index).fillna(0.0).to_numpy()
    o, c = X["to"].to_numpy(), X["tc"].to_numpy()
    rf = (X["rf"] / 252).to_numpy()
    V = np.ones(len(X))
    w, last, trades, turnover = 0.0, 0.0, 0, 0.0
    for i in range(1, len(X)):
        r_on = o[i] / c[i - 1] - 1
        g = w * (1 + r_on) + (1 - w)
        v = V[i - 1] * g
        w = w * (1 + r_on) / g if g > 0 else 0.0
        tgt = wt[i - 1]
        dw = tgt - w
        # 목표가 바뀐 날만 매매 (부분 비중의 매일 미세 재조정은 하지 않음)
        if tgt != last and (band == 0 or abs(tgt - last) >= band - 1e-9 or tgt in (0.0, 1.0)):
            v -= v * abs(dw) * cost
            turnover += abs(dw)
            trades += 1
            w = last = tgt
        r_id = c[i] / o[i] - 1
        g = w * (1 + r_id) + (1 - w) * (1 + rf[i])
        V[i] = v * g
        w = w * (1 + r_id) / g if g > 0 else 0.0
    eq = pd.Series(V, X.index)
    eq.attrs.update(trades=trades, turnover=turnover,
                    exposure=float(np.mean(wt)), win=trade_stats(eq, wt))
    return eq


def trade_stats(eq, wt):
    """한 번 들어가서(0→양수) 다시 0이 될 때까지를 1회 매매로 보고 승률·평균 손익을 계산."""
    res, ent = [], None
    for i in range(1, len(wt)):
        if ent is None and wt[i - 1] > 0:
            ent = i                       # i일 시가에 진입 → 직전 종가 기준
        elif ent is not None and wt[i - 1] == 0:
            res.append(eq.iloc[i] / eq.iloc[ent - 1] - 1)
            ent = None
    if ent is not None:
        res.append(eq.iloc[-1] / eq.iloc[ent - 1] - 1)
    r = np.array(res)
    if not len(r):
        return dict(n=0, win=np.nan, avg=np.nan, avg_win=np.nan, avg_loss=np.nan)
    return dict(n=len(r), win=float((r > 0).mean()), avg=float(r.mean()),
                avg_win=float(r[r > 0].mean()) if (r > 0).any() else np.nan,
                avg_loss=float(r[r <= 0].mean()) if (r <= 0).any() else np.nan)


def stats(eq):
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan
    dd = (eq / eq.cummax() - 1).min()
    r = eq.pct_change().dropna()
    sh = r.mean() / r.std() * math.sqrt(252) if r.std() > 0 else np.nan
    tw = eq.attrs.get("win") or {}
    return dict(CAGR=cagr, MDD=dd, Calmar=cagr / abs(dd) if dd < 0 else np.nan, Sharpe=sh,
                승률=tw.get("win", np.nan), 매매횟수=tw.get("n", 0), 평균손익=tw.get("avg", np.nan),
                **{"거래/년": eq.attrs.get("trades", 0) / yrs if yrs else np.nan,
                   "평균비중": eq.attrs.get("exposure", np.nan), "최종배수": eq.iloc[-1]})


def window(eq, a, b):
    x = eq.loc[a:b]
    if len(x) < 5:
        return np.nan, np.nan
    return x.iloc[-1] / x.iloc[0] - 1, (x / x.cummax() - 1).min()


# ─────────────────────── 실행 ───────────────────────
def strategies():
    return {
        "QQQ 보유(비교)": (s_qqq_like, 0.0, "qqq"),
        "TQQQ 보유(비교)": (s_hold, 0.0, None),
        "R5(기존)": (s_r5, 0.0, None),
        "①추세+변동성": (s_trend_vol, 0.0, None),
        "②변동성맞춤": (s_voltarget, 0.1, None),
        "③투표(4신호)": (s_vote, 0.0, None),
        "③b투표+폭(2004~)": (lambda D: s_vote(D, True), 0.0, None),
        "④투표×변동성": (s_vote_vt, 0.1, None),
        "⑤aVWAP월간밴드": (s_vwap_band, 0.0, None),
        "⑥R5+신용": (s_r5_credit, 0.0, None),
        "⑦R5+투표": (s_r5_vote, 0.0, None),
        "⑤bVWAP주간+월간": (s_vwap_wm, 0.0, None),
    }


GRID = {
    "①추세+변동성": (s_trend_vol, 0.0, [dict(ma=m, vol_hi=v) for m in (150, 200) for v in (0.22, 0.25, 0.30)]),
    "②변동성맞춤": (s_voltarget, 0.1, [dict(target=t, ma=m) for t in (0.35, 0.45, 0.60) for m in (150, 200)]),
    "④투표×변동성": (s_vote_vt, 0.1, [dict(target=t) for t in (0.35, 0.45, 0.60)]),
}


def qqq_equity(D, cost, start=None, end=None):
    """QQQ 단순보유(배당 포함)."""
    X = D.loc[start:end]
    eq = X["qc"] / X["qc"].iloc[0]
    eq.attrs.update(trades=0, exposure=1.0)
    return eq


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--cost", type=float, default=COST)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--today", action="store_true")
    a = ap.parse_args(argv)

    raw = fake_raw() if a.selftest else fetch(a.offline)
    D = build(raw)
    start = D.index[0] + pd.Timedelta(days=300)        # 200일선 등 준비 기간
    os.makedirs(OUT, exist_ok=True)

    if a.today:
        for name in ("①추세+변동성", "②변동성맞춤", "③투표(4신호)", "④투표×변동성", "R5(기존)", "⑥R5+신용", "⑦R5+투표"):
            f = strategies()[name][0]
            w = f(D)
            print(f"{D.index[-1].date()} 종가 기준 {name}: 내일 시가 목표 TQQQ 비중 {w.iloc[-1]:.0%}")
        return

    rows, per, curves = [], [], {}
    for name, (f, band, kind) in strategies().items():
        eq = qqq_equity(D, a.cost, start) if kind == "qqq" else run(D, f(D), a.cost, band, start)
        curves[name] = eq
        s = stats(eq)
        s["전략"] = name
        for p, (x, y) in PERIODS.items():
            ret, dd = window(eq, x, y)
            s[f"{p} 수익"], s[f"{p} MDD"] = ret, dd
        e2 = eq.loc["2010-02-11":]
        e2 = e2 / e2.iloc[0]
        e2.attrs.update(eq.attrs)
        s2 = stats(e2)
        s["2010~ CAGR"], s["2010~ MDD"] = s2["CAGR"], s2["MDD"]
        rows.append(s)
    S = pd.DataFrame(rows).set_index("전략")
    S.to_csv(os.path.join(OUT, "summary.csv"), encoding="utf-8-sig")

    # 표본 외 검증: 2012년까지로 파라미터 고르고 2013년부터 그대로 적용
    oos = []
    for name, (f, band, grid) in GRID.items():
        best, bp = -1e9, None
        for p in grid:
            st = stats(run(D, f(D, **p), a.cost, band, start, IS_END))
            if st["Calmar"] > best:
                best, bp = st["Calmar"], p
        so = stats(run(D, f(D, **bp), a.cost, band, OOS_START))
        oos.append(dict(전략=name, 고른값=str(bp), 표본내Calmar=best, **{f"표본외 {k}": v for k, v in so.items()}))
    for name in ("R5(기존)", "⑥R5+신용", "⑦R5+투표", "③투표(4신호)", "⑤aVWAP월간밴드", "⑤bVWAP주간+월간", "TQQQ 보유(비교)"):
        f, band, _ = strategies()[name]
        so = stats(run(D, f(D), a.cost, band, OOS_START))
        oos.append(dict(전략=name, 고른값="고정", 표본내Calmar=np.nan, **{f"표본외 {k}": v for k, v in so.items()}))
    so = stats(qqq_equity(D, a.cost, OOS_START))
    oos.append(dict(전략="QQQ 보유(비교)", 고른값="-", 표본내Calmar=np.nan, **{f"표본외 {k}": v for k, v in so.items()}))
    O = pd.DataFrame(oos).set_index("전략")
    O.to_csv(os.path.join(OUT, "oos.csv"), encoding="utf-8-sig")

    write_report(S, O, D, start, a.cost)
    try:
        plot(curves)
    except Exception as e:  # matplotlib 없으면 건너뜀
        print("그래프 생략:", e)
    pd.set_option("display.width", 200)
    print(S[["CAGR", "MDD", "Calmar", "승률", "거래/년", "2010~ CAGR", "2010~ MDD"]].round(3).to_string())
    print()
    print(O[["고른값", "표본외 CAGR", "표본외 MDD", "표본외 Calmar", "표본외 승률", "표본외 거래/년"]].round(3).to_string())
    print(f"\n결과 저장: {OUT}")


def pct(x):
    return "-" if pd.isna(x) else f"{x*100:.1f}%"


def write_report(S, O, D, start, cost):
    L = [f"# TQQQ 전략 v2 백테스트 결과",
         f"- 기간 {start.date()} ~ {D.index[-1].date()}, 신호 QQQ 종가, 다음 날 시가 체결, 편도 비용 {cost*100:.2f}%, 현금은 단기국채 금리",
         f"- 실제 TQQQ 사용 시작: {D.get('tqqq_real_from', pd.Series(['-'])).iloc[-1]} (그 전은 합성 3배)", "",
         "| 전략 | CAGR | MDD | Calmar | 승률 | 거래/년 | 2000-02 | 2008 | 2020 | 2022 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in S.sort_values("Calmar", ascending=False).iterrows():
        L.append(f"| {n} | {pct(r.CAGR)} | {pct(r.MDD)} | {r.Calmar:.2f} | {pct(r['승률'])} | {r['거래/년']:.1f} | "
                 + " | ".join(f"{pct(r[f'{p} 수익'])} ({pct(r[f'{p} MDD'])})" for p in PERIODS) + " |")
    L += ["", "## 표본 외 (2012년까지로 고르고 2013년부터 적용)", "",
          "| 전략 | 고른 값 | CAGR | MDD | Calmar | 승률 | 거래/년 |", "|---|---|---|---|---|---|---|"]
    for n, r in O.iterrows():
        L.append(f"| {n} | {r['고른값']} | {pct(r['표본외 CAGR'])} | {pct(r['표본외 MDD'])} | "
                 f"{r['표본외 Calmar']:.2f} | {pct(r['표본외 승률'])} | {r['표본외 거래/년']:.1f} |")
    with open(os.path.join(OUT, "report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def plot(curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 6))
    for k, eq in curves.items():
        ax.plot(eq.index, eq, lw=1.1, label=k)
    ax.set_yscale("log"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "equity.png"), dpi=110)


# ─────────────────────── 가짜 가격 (코드 점검용) ───────────────────────
def fake_raw(seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("1999-03-10", "2026-12-15")
    n = len(idx)
    reg = np.zeros(n)
    for a, b in (("2000-03-01", "2002-10-01"), ("2008-01-01", "2009-03-01"), ("2020-02-20", "2020-03-23"), ("2022-01-01", "2022-12-31")):
        reg[(idx >= a) & (idx <= b)] = 1
    mu = np.where(reg == 1, -0.0018, 0.0007)
    sd = np.where(reg == 1, 0.028, 0.012)
    r = rng.normal(mu, sd)
    c = 25 * np.exp(np.cumsum(r))
    o = c * np.exp(rng.normal(0, 0.004, n))
    def df(close, opn):
        hi = np.maximum(opn, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
        lo = np.minimum(opn, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
        return pd.DataFrame({"Open": opn, "High": hi, "Low": lo, "Close": close, "Adj Close": close,
                             "Volume": rng.lognormal(17, 0.4, n)}, index=idx)
    hy = 10 * np.exp(np.cumsum(rng.normal(np.where(reg == 1, -0.0006, 0.0002), 0.003)))
    tr = 10 * np.exp(np.cumsum(rng.normal(0.0001, 0.002, n)))
    return {"QQQ": df(c, o), "IRX": pd.DataFrame({"Close": np.full(n, 2.0)}, index=idx),
            "HY": df(hy, hy), "TR": df(tr, tr)}


def check(argv=None):
    """VWAP 신호 점검: 켜진 날과 꺼진 날 다음 날 QQQ 시가→종가·종가→종가 평균 수익."""
    D = build(fetch(True))
    nxt = D["qc"].shift(-1) / D["qc"] - 1
    for name, f in (("⑤a", s_vwap_band), ("⑤b", s_vwap_wm), ("①", s_trend_vol), ("R5", s_r5)):
        w = f(D)
        on = w > 0
        print(f"{name}: 켜진 날 {on.mean():.0%}, 다음날 QQQ 평균 켜짐 {nxt[on].mean()*100:.3f}% / 꺼짐 {nxt[~on].mean()*100:.3f}%, "
              f"신호 바뀐 횟수 {(w.diff().abs() > 0).sum()}")
        eq = run(D, w, 0.0, 0.0, D.index[0] + pd.Timedelta(days=300))
        print(f"   비용 0일 때 CAGR {stats(eq)['CAGR']:.3f}")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    else:
        main()
