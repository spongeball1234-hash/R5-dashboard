"""인터넷·논문에 공개된 매매법 모음을 같은 조건으로 시험. 연구용 백테스트, 실거래·증권사 연결 없음.
- 규칙은 출처에 적힌 기본값 그대로(조정 안 함). 학습 2000~2014, 검증 2015~.
- 체결: 종가 t에 판단 → 다음 거래일 종가에 매매(보수적). 비용 편도 0.1%. 쉬는 돈은 단기국채 금리, 빌린 돈은 금리+0.4%.
- 레버리지 상품은 합성: L×일간수익 - (보수 0.95% + (L-1)×(금리+0.4%))/252.
- 보유 구간 = 들고 있는 종목 묶음이 바뀌기 전까지. 승률·손익비는 보유 구간 수익(0 기준)으로.
- 견고성: (1) 학습 순위와 검증 순위의 상관 (2) 한 종목 규칙은 다른 시장 5곳(SPY, IWM, EWJ, EWG, 신흥국)에도 그대로 적용.
"""
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_library")
COST, SPREAD, FEE = 0.001, 0.004, 0.0095
IS, OOS = ("2000-01-01", "2014-12-31"), ("2015-01-01", None)
FAKE = "--fake" in sys.argv

TICK = ["QQQ", "^NDX", "SPY", "IWM", "^RUT", "EWJ", "EWG", "VEIEX", "VGTSX", "VINEX",
        "VBMFX", "VUSTX", "VFITX", "VFISX", "VWESX", "^IRX", "^GSPC"]


# ---------------------------------------------------------------- 데이터
def fetch():
    if FAKE:
        idx = pd.bdate_range("1996-01-01", "2026-12-15")
        rng = np.random.default_rng(1)
        C, O = {}, {}
        for t in TICK:
            r = rng.normal(0.0004, 0.015 if t[0] != "V" else 0.004, len(idx))
            C[t] = pd.Series(100 * np.exp(np.cumsum(r)), idx)
            O[t] = C[t].shift(1).fillna(100) * (1 + rng.normal(0.0002, 0.004, len(idx)))
        C["^IRX"] = pd.Series(3.0, idx)
        return pd.DataFrame(C), pd.DataFrame(O)
    import yfinance as yf
    C, O = {}, {}
    for t in TICK:
        d = yf.download(t, start="1995-01-01", auto_adjust=True, progress=False)
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        if len(d) == 0:
            print("  데이터 없음:", t)
            continue
        C[t], O[t] = d["Close"], d["Open"]
        print(f"  {t}: {d.index[0].date()} ~ {d.index[-1].date()} ({len(d)})")
    return pd.DataFrame(C), pd.DataFrame(O)


def splice(C, a, b):
    """a가 상장 전이면 b(지수)의 수익률로 앞을 이어 붙임."""
    s = C[a].dropna()
    first = s.index[0]
    pre = C[b][C.index <= first].dropna()
    pre = pre / pre.iloc[-1] * s.iloc[0]
    return pd.concat([pre.iloc[:-1], s])


def prep():
    C, O = fetch()
    idx = C["^GSPC"].dropna().index
    C = C.reindex(idx).ffill()
    O = O.reindex(idx).ffill()
    P = pd.DataFrame(index=idx)
    P["QQQ"] = splice(C, "QQQ", "^NDX").reindex(idx)
    P["IWM"] = splice(C, "IWM", "^RUT").reindex(idx)
    for t in ["SPY", "EWJ", "EWG", "VEIEX", "VGTSX", "VINEX", "VBMFX", "VUSTX", "VFITX", "VFISX", "VWESX"]:
        if t in C:
            P[t] = C[t]
    rf = (C["^IRX"].ffill() / 100).fillna(0.0)
    P = P.loc["1998-01-01":]
    rf = rf.reindex(P.index).ffill().fillna(0.0)
    R = P.pct_change().fillna(0.0)
    # 합성 레버리지
    for L in (2, 3):
        R[f"QQQx{L}"] = L * R["QQQ"] - (FEE + (L - 1) * (rf + SPREAD)) / 252
        R[f"SPYx{L}"] = L * R["SPY"] - (FEE + (L - 1) * (rf + SPREAD)) / 252
    R["VUSTXx3"] = 3 * R["VUSTX"] - (FEE + 2 * (rf + SPREAD)) / 252
    # 밤 사이(종가→다음 시가) 수익, QQQ 상장 뒤만
    qo = O["QQQ"].reindex(P.index)
    qc = C["QQQ"].reindex(P.index)
    night = (qo / qc.shift(1) - 1).where(qc.shift(1).notna() & qo.notna()).fillna(0.0)
    return P, R, rf, night


# ---------------------------------------------------------------- 엔진
def sim(R, W, rf, start, end=None, cost=COST, lag=1):
    """W: 판단일 종가 기준 목표 비중(행=판단일, 열=종목). 남는 몫은 현금(음수면 차입).
    다음 거래일 종가에 맞춤."""
    R = R.loc[start:end]
    sparse = len(W.loc[start:end]) < 0.5 * len(R)  # 월말·분기말처럼 정해진 날에만 판단하면 그날마다 비중을 다시 맞춤
    reb = pd.Series(W.index.isin(W.index), W.index).reindex(R.index).fillna(False).astype(bool).shift(lag).fillna(False).values if sparse else None
    W = W.reindex(R.index).ffill().fillna(0.0).shift(lag).fillna(0.0)  # lag=1: 다음 날 종가, 0: 그날 종가
    cols = list(W.columns)
    r = R[cols].values
    w = W.values
    rfv = rf.reindex(R.index).values
    n = len(R)
    v = np.zeros(len(cols))
    cash = 1.0
    eq = np.empty(n)
    held = np.empty(n, dtype=object)
    expo = np.empty(n)
    prev_t = None
    for i in range(n):
        if i > 0:
            v = v * (1 + r[i])
            cash *= 1 + (rfv[i] if cash >= 0 else rfv[i] + SPREAD) / 252
        tot = v.sum() + cash
        t = w[i]
        if prev_t is None or np.any(np.abs(t - prev_t) > 1e-9) or (reb is not None and reb[i]):
            nv = t * tot
            c = cost * np.abs(nv - v).sum()
            tot -= c
            v = t * tot
            cash = tot - v.sum()
            prev_t = t
        eq[i] = v.sum() + cash
        held[i] = tuple(cols[j] for j in range(len(cols)) if v[j] > 1e-9 * max(eq[i], 1e-9))
        expo[i] = v.sum() / eq[i] if eq[i] > 0 else 0
    E = pd.Series(eq, R.index)
    H = pd.Series(held, R.index)
    return E, H, pd.Series(expo, R.index)


def spells(E, H):
    out = []
    cur, s0 = None, None
    for d, h in H.items():
        if h != cur:
            if cur:
                out.append(E[d] / E[s0] - 1)
            cur, s0 = h, d
    if cur:
        out.append(E.iloc[-1] / E[s0] - 1)
    return out


def stats(E, H=None, X=None):
    yrs = (E.index[-1] - E.index[0]).days / 365.25
    cagr = (E.iloc[-1] / E.iloc[0]) ** (1 / yrs) - 1
    mdd = (E / E.cummax() - 1).min()
    s = {"CAGR": cagr, "MDD": mdd, "칼마": cagr / abs(mdd) if mdd < 0 else np.nan}
    if H is not None:
        sp = spells(E, H)
        wins = [x for x in sp if x > 0]
        loss = [x for x in sp if x <= 0]
        s["매매수"] = len(sp)
        s["승률"] = len(wins) / len(sp) if len(sp) >= 3 else np.nan
        s["손익비"] = (np.mean(wins) / abs(np.mean(loss))) if wins and loss and len(sp) >= 3 else np.nan
    if X is not None:
        s["투자비중"] = X.mean()
    return s


def pc(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x*100:.1f}%"


# ---------------------------------------------------------------- 도구
def month_end(idx):
    s = idx.to_series()
    return s.dt.month != s.shift(-1).dt.month


def quarter_end(idx):
    s = idx.to_series()
    return (s.dt.quarter != s.shift(-1).dt.quarter)


def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def latch(on, off):
    st, out = False, []
    for a, b in zip(on.values, off.values):
        if not st and a:
            st = True
        elif st and b:
            st = False
        out.append(1.0 if st else 0.0)
    return pd.Series(out, on.index)


def one(w, col):
    return pd.DataFrame({col: w})


def at_month_end(w):
    me = month_end(w.index)
    return w.where(me).ffill().fillna(0.0)


# ---------------------------------------------------------------- 한 종목 규칙 (가격 c → 0~1 비중)
def r_faber(c):               # Faber(2007): 월말 종가 > 10개월 이평이면 보유
    me = month_end(c.index)
    m = c[me]
    sig = (m > m.rolling(10).mean()).astype(float)
    return sig.reindex(c.index).ffill().fillna(0.0)


def r_ma200(c):               # Gayed·Bilello(2016) 등: 종가 > 200일선
    return (c > c.rolling(200).mean()).astype(float)


def r_golden(c):              # 골든크로스 50/200
    return (c.rolling(50).mean() > c.rolling(200).mean()).astype(float)


def r_turtle(c):              # 터틀 1번 시스템: 20일 신고가 진입, 10일 신저가 청산(종가 기준)
    hi = c.rolling(20).max().shift(1)
    lo = c.rolling(10).min().shift(1)
    return latch(c > hi, c < lo)


def r_macd(c):                # MACD(12,26,9) > 시그널이면 보유
    m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    return (m > m.ewm(span=9, adjust=False).mean()).astype(float)


def r_rsi2(c):                # Connors RSI(2): 200일선 위 + RSI2<10 매수, 종가>5일선 청산
    on = (c > c.rolling(200).mean()) & (rsi(c, 2) < 10)
    off = c > c.rolling(5).mean()
    return latch(on, off)


def r_boll(c):                # 볼린저 평균회귀: 종가<하단(20,2) 매수, 종가>중앙 청산
    m = c.rolling(20).mean()
    sd = c.rolling(20).std()
    return latch(c < m - 2 * sd, c > m)


def r_halloween(c):           # Bouman·Jacobsen(2002): 11~4월만 보유
    mo = c.index.month
    return pd.Series(np.where((mo >= 11) | (mo <= 4), 1.0, 0.0), c.index)


def r_tom(c):                 # 월말 효과: 월 마지막 거래일 ~ 다음 달 3번째 거래일 보유
    s = c.index.to_series()
    ym = s.dt.year * 12 + s.dt.month
    k = s.groupby(ym).cumcount()               # 그 달 몇 번째 날(0부터)
    left = s.groupby(ym).transform("count") - k  # 끝에서 몇 번째(1=마지막)
    hold = (left == 1) | (k <= 2)
    # 판단은 전날 종가 → 보유하려는 날의 전날에 1. 마지막 날 종가에 들어가려면 끝에서 2번째 날 판단.
    want = hold.shift(-1)  # 그날 종가 체결(lag 0)로 돌리므로 하루 앞에서 판단
    return want.fillna(False).astype(bool).astype(float)


def r_both(c):                # 앞서 만든 '둘 다 켜질 때만': 20일 변동성<20% & 52주 고점 -15% 안
    vol = c.pct_change().rolling(20).std() * math.sqrt(252)
    hi = c.rolling(252).max()
    return ((vol < 0.20) & (c >= hi * 0.85)).astype(float)


def r_voltgt(c, target):      # Moreira·Muir(2017): 지난달 분산에 반비례, 월말 조정, 2배 상한
    var = (c.pct_change() ** 2).rolling(21).mean() * 252
    w = (target ** 2 / var).clip(upper=2.0)
    return at_month_end(w.fillna(0.0))


SHORT = {"Connors RSI(2)", "볼린저 평균회귀", "월말 효과"}  # 출처처럼 그날 종가에 체결(장 마감 직전 주문)


def lag_of(nm):
    return 0 if nm in SHORT else 1


SINGLE = {
    "Faber 10개월 이평": r_faber,
    "200일선 위 보유": r_ma200,
    "골든크로스 50/200": r_golden,
    "터틀 20/10 돌파": r_turtle,
    "MACD 12/26/9": r_macd,
    "Connors RSI(2)": r_rsi2,
    "볼린저 평균회귀": r_boll,
    "핼러윈(11~4월)": r_halloween,
    "월말 효과": r_tom,
    "둘 다 켜질 때만(앞서 만든 것)": r_both,
}


# ---------------------------------------------------------------- 여러 종목 규칙
def mom(P, n):
    return P / P.shift(n) - 1


def gem(P, rf, risk="SPY", intl="VGTSX", bond="VBMFX"):
    """Antonacci 듀얼 모멘텀(GEM): 월말, risk 12개월 > 단기금리 12개월이면 risk·해외 중 강한 것, 아니면 채권."""
    me = month_end(P.index)
    m12 = mom(P, 252)
    bill = (1 + rf / 252).cumprod()
    b12 = bill / bill.shift(252) - 1
    W = pd.DataFrame(0.0, P.index, [risk, intl, bond])
    for d in P.index[me]:
        if np.isnan(m12.at[d, risk]) or np.isnan(m12.at[d, intl]):
            continue
        if m12.at[d, risk] > b12.at[d]:
            W.loc[d, risk if m12.at[d, risk] >= m12.at[d, intl] else intl] = 1.0
        else:
            W.loc[d, bond] = 1.0
    return W[me]


def adm(P, a="SPY", b="VINEX", bond="VUSTX"):
    """가속 듀얼 모멘텀(EngineeredPortfolio): 1+3+6개월 수익 합, 큰 쪽이 0보다 크면 그것, 아니면 장기채."""
    me = month_end(P.index)
    sc = mom(P, 21) + mom(P, 63) + mom(P, 126)
    W = pd.DataFrame(0.0, P.index, [a, b, bond])
    for d in P.index[me]:
        x, y = sc.at[d, a], sc.at[d, b]
        if np.isnan(x) or np.isnan(y):
            continue
        best = a if x >= y else b
        W.loc[d, best if max(x, y) > 0 else bond] = 1.0
    return W[me]


def vaa(P, off=("SPY", "VGTSX", "VEIEX", "VBMFX"), dfn=("VWESX", "VFITX", "VFISX")):
    """Keller VAA-G4(2017): 13612W 모멘텀. 공격 4개 모두 >0이면 공격 1등, 아니면 방어 1등."""
    me = month_end(P.index)
    s = 12 * mom(P, 21) + 4 * mom(P, 63) + 2 * mom(P, 126) + mom(P, 252)
    W = pd.DataFrame(0.0, P.index, list(off) + list(dfn))
    for d in P.index[me]:
        o = s.loc[d, list(off)]
        q = s.loc[d, list(dfn)]
        if o.isna().any() or q.isna().any():
            continue
        W.loc[d, o.idxmax() if (o > 0).all() else q.idxmax()] = 1.0
    return W[me]


def fixed_mix(idx, w, every="Q"):
    mk = quarter_end(idx) if every == "Q" else month_end(idx)
    W = pd.DataFrame([w] * len(idx), idx)
    return W[mk]


def nine_sig(R, rf, start, end=None, risky="QQQx3", safe="VBMFX", growth=0.09):
    """Jason Kelly 9% 신호(단순화): 3배 나스닥/채권 60/40으로 시작, 분기마다 3배 몫의 목표 = 지난 목표×1.09.
    넘치면 채권으로 팔고 모자라면 채권으로 삼(채권이 바닥나면 있는 만큼). '30 down' 등 보조 규칙은 뺌."""
    R = R.loc[start:end]
    qe = quarter_end(R.index).values
    rfv = rf.reindex(R.index).values
    a, b = 0.6, 0.4
    tgt = a
    eq, held, expo = [], [], []
    pend = None
    for i, d in enumerate(R.index):
        if i > 0:
            a *= 1 + R[risky].iat[i]
            b *= 1 + R[safe].iat[i]
            if pend is not None:  # 전날 판단분을 오늘 종가에
                tgt_i = pend
                diff = a - tgt_i
                if diff > 0:
                    move = diff
                else:
                    move = -min(-diff, b)
                c = COST * abs(move) * 2
                a -= move
                b += move - c
                tgt = a  # 다음 분기 기준은 맞춘 뒤 실제 잔고
                pend = None
        if qe[i]:
            pend = tgt * (1 + growth)
        e = a + b
        eq.append(e)
        held.append((risky, safe))
        expo.append(a / e)
    E = pd.Series(eq, R.index)
    return E, pd.Series(held, R.index), pd.Series(expo, R.index)


def infinite(R, P, rf, start, end=None, risky="QQQx3", n=40, take=0.10):
    """라오어 무한매수법(1.0 단순화): 한 판 돈을 40등분, 매일 종가에 1회분 매수
    (반은 종가≤평단일 때만, 반은 종가≤평단×1.1일 때만, 첫날은 1회분). 종가가 평단×1.1 이상이면 전량 매도,
    40회분을 다 쓰면 전량 매도(손절)하고 새 판. 안 쓴 돈은 단기금리."""
    R = R.loc[start:end]
    rfv = rf.reindex(R.index).values
    r = R[risky].values
    cash, units_val, cost_basis, used = 1.0, 0.0, 0.0, 0.0
    cycle = cash
    eq, held, expo = [], [], []
    px = 1.0
    for i in range(len(R)):
        if i > 0:
            units_val *= 1 + r[i]
            px *= 1 + r[i]
            cash *= 1 + rfv[i] / 252
        # 오늘 종가 판단·체결(신호와 체결이 같은 종가: LOC 주문과 같음)
        sold = False
        if units_val > 0:
            shares = units_val / px
            avg = cost_basis / shares
            if px >= avg * (1 + take) or used >= n - 1e-9:
                cash += units_val * (1 - COST)
                units_val, cost_basis, used = 0.0, 0.0, 0.0
                cycle = cash
                sold = True
        if used < n - 1e-9 and not sold:
            unit = cycle / n
            if units_val == 0:
                buy = unit
            else:
                shares = units_val / px
                avg = cost_basis / shares
                buy = unit * (0.5 * (px <= avg) + 0.5 * (px <= avg * (1 + take)))
            buy = min(buy, cash)
            if buy > 0:
                units_val += buy * (1 - COST)
                cost_basis += buy
                cash -= buy
                used += buy / unit
        e = cash + units_val
        eq.append(e)
        held.append((risky,) if units_val > 0 else ())
        expo.append(units_val / e)
    return pd.Series(eq, R.index), pd.Series(held, R.index), pd.Series(expo, R.index)


# ---------------------------------------------------------------- 실행
def main():
    os.makedirs(OUT, exist_ok=True)
    P, R, rf, night = prep()
    c = P["QQQ"]
    # 변동성 목표: 학습 구간 QQQ 실현 변동성(장기 평균)으로 맞춤
    vt = c.loc[:IS[1]].pct_change().std() * math.sqrt(252)
    print(f"QQQ 학습 구간 변동성 {vt*100:.1f}% (변동성 맞춤 목표로 씀)")

    S = {}  # 이름 -> (W 또는 함수, 출처)
    S["QQQ 계속 보유"] = (one(pd.Series(1.0, P.index), "QQQ"), "비교 기준")
    S["QQQ 2배 계속 보유"] = (one(pd.Series(1.0, P.index), "QQQx2"), "비교 기준(QLD형 합성)")
    S["QQQ 3배 계속 보유"] = (one(pd.Series(1.0, P.index), "QQQx3"), "비교 기준(TQQQ형 합성)")
    src = {
        "Faber 10개월 이평": "Faber, A Quantitative Approach to TAA (2007)",
        "200일선 위 보유": "Gayed·Bilello, Leverage for the Long Run (2016)",
        "골든크로스 50/200": "널리 알려진 이평 교차",
        "터틀 20/10 돌파": "터틀 트레이딩 1번 시스템",
        "MACD 12/26/9": "Appel의 MACD 교차",
        "Connors RSI(2)": "Connors·Alvarez, Short Term Trading Strategies That Work",
        "볼린저 평균회귀": "Bollinger 밴드 평균회귀",
        "핼러윈(11~4월)": "Bouman·Jacobsen, The Halloween Indicator (2002)",
        "월말 효과": "Lakonishok·Smidt / Quantpedia 월말 효과",
        "둘 다 켜질 때만(앞서 만든 것)": "이번 작업에서 만든 판",
    }
    for nm, f in SINGLE.items():
        S[nm] = (one(f(c), "QQQ"), src[nm])
    S["변동성 맞춤(Moreira·Muir)"] = (one(r_voltgt(c, vt), "QQQ"), "Moreira·Muir, Volatility-Managed Portfolios (2017)")
    S["200일선 + 2배(Gayed)"] = (one(r_ma200(c), "QQQx2"), "Gayed·Bilello (2016), 나스닥에 적용")
    S["200일선 + 3배(Gayed)"] = (one(r_ma200(c), "QQQx3"), "Gayed·Bilello (2016), 나스닥에 적용")
    sp = P["SPY"]
    m = sp.rolling(200).mean()
    S["SPY 200일선 +4%/-3% → TQQQ"] = (one(latch(sp > m * 1.04, sp < m * 0.97), "QQQx3"), "트레이딩뷰 등에 퍼진 TQQQ 규칙")
    S["둘 다 켜질 때만 2배"] = (one(r_both(c), "QQQx2"), "이번 작업에서 만든 판의 2배")
    try:
        S["듀얼 모멘텀 GEM(SPY/해외/채권)"] = (gem(P, rf), "Antonacci, Dual Momentum Investing (2014)")
    except KeyError as ex:
        print('건너뜀', ex)
    try:
        S["듀얼 모멘텀 GEM 나스닥판"] = (gem(P, rf, risk="QQQ"), "GEM에서 SPY 자리에 QQQ")
    except KeyError as ex:
        print('건너뜀', ex)
    try:
        S["가속 듀얼 모멘텀"] = (adm(P), "EngineeredPortfolio, Accelerating Dual Momentum")
    except KeyError as ex:
        print('건너뜀', ex)
    try:
        S["VAA-G4"] = (vaa(P), "Keller·Keuning, Vigilant Asset Allocation (2017)")
    except KeyError as ex:
        print('건너뜀', ex)
    S["HFEA 3배 주식55/3배 장기채45"] = (fixed_mix(P.index, {"SPYx3": 0.55, "VUSTXx3": 0.45}), "Bogleheads 'Hedgefundie's Excellent Adventure'")
    S["HFEA 나스닥판(TQQQ55/TMF45)"] = (fixed_mix(P.index, {"QQQx3": 0.55, "VUSTXx3": 0.45}), "HFEA에서 UPRO 자리에 TQQQ")
    S["QQQ 60 / 장기채 40"] = (fixed_mix(P.index, {"QQQ": 0.6, "VUSTX": 0.4}), "고정 비율 분산(비교용)")
    S["9% 신호(9sig, 단순화)"] = ("9sig", "Jason Kelly, 3% Signal / 9sig")
    S["무한매수법(단순화)"] = ("inf", "라오어 무한매수법 1.0")
    S["밤에만 보유(종가→시가)"] = ("night", "Cooper·Cliff·Gulen, Return Differences between Trading and Non-trading Hours (2008)")
    S["밤에만 보유(비용 빼기 전, 참고)"] = ("night0", "위와 같음, 매매비용 0으로 가정")

    rows = []
    curves = {}
    for nm, (W, so) in S.items():
      try:
        out = {"전략": nm, "출처": so}
        for key, (a, b) in (("학습", IS), ("검증", OOS)):
            if isinstance(W, str):
                if W == "9sig":
                    E, H, X = nine_sig(R, rf, a, b)
                elif W == "inf":
                    E, H, X = infinite(R, P, rf, a, b)
                else:  # 밤에만: 매일 두 번 매매
                    rr = night.loc[a:b] - (2 * COST if W == "night" else 0.0)
                    rr[night.loc[a:b] == 0] = 0.0
                    E = (1 + rr).cumprod()
                    H, X = None, pd.Series(0.5, E.index)
            else:
                E, H, X = sim(R, W, rf, a, b, lag=lag_of(nm))
            s = stats(E, H, X)
            for k, v in s.items():
                out[f"{key} {k}"] = v
            if key == "학습":
                E2 = E
        # 곡선은 2000~ 전체
        if isinstance(W, str):
            if W == "9sig":
                Ef = nine_sig(R, rf, IS[0])[0]
            elif W == "inf":
                Ef = infinite(R, P, rf, IS[0])[0]
            else:
                rr = night.loc[IS[0]:] - (2 * COST if W == "night" else 0.0)
                rr[night.loc[IS[0]:] == 0] = 0.0
                Ef = (1 + rr).cumprod()
        else:
            Ef = sim(R, W, rf, IS[0], lag=lag_of(nm))[0]
        curves[nm] = Ef / Ef.iloc[0]
        sf = stats(Ef)
        out["전체 CAGR"], out["전체 MDD"] = sf["CAGR"], sf["MDD"]
        rows.append(out)
        print(f"{nm}: 학습 {pc(out['학습 CAGR'])}/{pc(out['학습 MDD'])} 칼마 {out['학습 칼마']:.2f} | "
              f"검증 {pc(out['검증 CAGR'])}/{pc(out['검증 MDD'])} 칼마 {out['검증 칼마']:.2f} "
              f"승률 {pc(out.get('검증 승률'))} 손익비 {out.get('검증 손익비', np.nan):.2f} 매매 {out.get('검증 매매수', '-')} | "
              f"전체 {pc(sf['CAGR'])}/{pc(sf['MDD'])}")
      except Exception as ex:  # noqa: BLE001
        print(f"{nm}: 건너뜀 ({type(ex).__name__}: {ex})")

    T = pd.DataFrame(rows)
    q = T[T["전략"] == "QQQ 계속 보유"].iloc[0]
    T["학습 QQQ 넘음"] = (T["학습 CAGR"] > q["학습 CAGR"]) & (T["학습 MDD"] > q["학습 MDD"])
    T["검증 QQQ 넘음"] = (T["검증 CAGR"] > q["검증 CAGR"]) & (T["검증 MDD"] > q["검증 MDD"])
    T["검증 칼마>QQQ"] = T["검증 칼마"] > q["검증 칼마"]
    cand = T[~T["전략"].str.contains("계속 보유")]
    rho = cand["학습 칼마"].rank().corr(cand["검증 칼마"].rank())
    print(f"\n학습 칼마 순위와 검증 칼마 순위의 상관(스피어만): {rho:.2f}  (1이면 학습 순위가 그대로 유지)")
    top = cand.sort_values("학습 칼마", ascending=False).head(5)["전략"].tolist()
    print("학습 칼마 상위 5:", top)
    print("그 5개의 검증 칼마 순위:", [int(cand["검증 칼마"].rank(ascending=False)[cand["전략"] == t].iloc[0]) for t in top],
          f"(전략 {len(cand)}개 중)")
    print("\n학습·검증 모두 연수익도 높고 낙폭도 얕아서 QQQ 보유를 넘은 것:",
          T[T["학습 QQQ 넘음"] & T["검증 QQQ 넘음"]]["전략"].tolist())
    print("검증 칼마가 QQQ 보유보다 높은 것:", T[T["검증 칼마>QQQ"]]["전략"].tolist())

    # 다른 시장 견고성 (한 종목 규칙, 2000~ 전체, 1배)
    print("\n=== 다른 시장에도 그대로 적용 (2000~ 전체, 칼마가 그 시장 보유보다 높은지)")
    mk = ["SPY", "IWM", "EWJ", "EWG", "VEIEX"]
    rob = []
    for nm, f in list(SINGLE.items()) + [("변동성 맞춤(Moreira·Muir)", None)]:
        res = {"전략": nm}
        win = 0
        for t in mk:
            pt = P[t].dropna()
            if f is None:
                v = pt.loc[:IS[1]].pct_change().std() * math.sqrt(252)
                w = r_voltgt(pt, v)
            else:
                w = f(pt)
            Rt = R[[t]].loc[pt.index]
            E, _, _ = sim(Rt, one(w, t), rf, IS[0], lag=lag_of(nm))
            Eh, _, _ = sim(Rt, one(pd.Series(1.0, pt.index), t), rf, IS[0])
            a, h = stats(E), stats(Eh)
            res[t] = f"{pc(a['CAGR'])}/{pc(a['MDD'])} (보유 {pc(h['CAGR'])}/{pc(h['MDD'])})"
            win += int(a["칼마"] > h["칼마"])
        res["칼마로 이긴 시장 수"] = f"{win}/{len(mk)}"
        rob.append(res)
        print(f"  {nm}: {win}/{len(mk)}  " + "  ".join(f"{t} {res[t]}" for t in mk))
    pd.DataFrame(rob).to_csv(os.path.join(OUT, "robust.csv"), index=False, encoding="utf-8-sig")

    # 연도별(검증 구간) 상위 몇 개
    T.to_csv(os.path.join(OUT, "library.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(curves).to_csv(os.path.join(OUT, "curves.csv"), encoding="utf-8-sig")
    print("\n저장:", OUT)


if __name__ == "__main__":
    main()
