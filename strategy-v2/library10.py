"""공개 매매법 약 100개 + 레버리지·섞기·로테이션. 연구용 백테스트, 실거래·증권사 연결 없음.
- 규칙은 출처의 기본값 그대로. 체결: 판단 다음 날 종가(단기 평균회귀·장중 규칙은 출처처럼 그날 종가/장중).
- 비용 편도 0.1%, 쉬는 돈 단기국채 금리, 빌린 돈 금리+0.4%, 합성 레버리지에 보수 반영.
- 모든 곡선은 2000-01-03에 시작해 한 번에 돌리고 학습(2000~2014)·검증(2015~)으로 잘라 봄.
- 우연 거르기: (1) 무작위 들락날락 규칙 1000개와 비교 (2) 다른 시장 4~5곳 (3) 시작 연도 2000~2018 바꿔 보기
  (4) 학습 순위와 검증 순위 상관.
- 공정성 점검: QQQ 배당 포함 여부, 엔진으로 돌린 QQQ 보유 = 자료 그대로 계산한 값인지, 현금 금리 평균.
"""
import io
import math
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_library10")
COST, SPREAD = 0.001, 0.004
START = "2000-01-03"
IS_END, OOS_START = "2014-12-31", "2015-01-01"
FAKE = "--fake" in sys.argv

ETF_HL = ["QQQ", "SPY", "IWM", "EWJ", "EWG"]
FUNDS = ["VEIEX", "VGTSX", "VINEX", "VBMFX", "VUSTX", "VFITX", "VFISX", "VWESX", "VWEHX", "VGSIX", "VIPSX",
         "VIVAX", "VISVX"]
IDX = ["^NDX", "^RUT", "^GSPC", "^IRX", "^TNX", "^VIX", "^VIX3M", "GC=F", "^SPGSCI"]
SECT = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"]
# 현재 나스닥100 구성 종목(대략). 지금 남아 있는 종목만이라 생존 편향이 큼 → 참고용, 판정에서 뺌.
NDX = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "AVGO", "TSLA", "COST", "NFLX", "AMD", "PEP", "ADBE", "CSCO",
       "TMUS", "QCOM", "INTU", "TXN", "AMGN", "ISRG", "CMCSA", "BKNG", "HON", "AMAT", "VRTX", "ADP", "PANW", "SBUX",
       "GILD", "MU", "ADI", "LRCX", "MDLZ", "REGN", "INTC", "KLAC", "SNPS", "CDNS", "MAR", "PYPL", "CTAS", "ORLY",
       "MRVL", "CSX", "NXPI", "ROP", "ADSK", "PCAR", "MNST", "FTNT", "CPRT", "PAYX", "ROST", "ODFL", "KDP", "AEP",
       "FAST", "EA", "CHTR", "KHC", "EXC", "VRSK", "CTSH", "XEL", "IDXX", "BIIB", "DLTR", "MCHP", "ANSS", "ON",
       "LULU", "CSGP", "TTWO", "WBD", "ILMN", "EBAY", "ZS", "TEAM", "DDOG", "CRWD", "MELI", "ASML", "ABNB", "WDAY",
       "GEHC", "FANG", "BKR", "CEG", "DXCM", "MRNA", "SIRI", "LIN", "AZN", "PDD", "GFS", "CCEP", "TTD", "MDB", "ARM",
       "DASH"]


# ================================================================ 데이터
def fetch():
    if FAKE:
        idx = pd.bdate_range("1996-01-01", "2026-12-15")
        rng = np.random.default_rng(1)
        D = {}
        for t in ETF_HL + FUNDS + IDX + SECT + NDX[:15]:
            r = rng.normal(0.0004, 0.015, len(idx))
            c = pd.Series(100 * np.exp(np.cumsum(r)), idx)
            o = c.shift(1).fillna(100) * (1 + rng.normal(0, 0.004, len(idx)))
            h = np.maximum(o, c) * (1 + abs(rng.normal(0, 0.005, len(idx))))
            lo = np.minimum(o, c) * (1 - abs(rng.normal(0, 0.005, len(idx))))
            D[t] = pd.DataFrame({"Open": o, "High": h, "Low": lo, "Close": c, "Raw": c * 0.9})
        D["^IRX"]["Close"] = 3.0
        D["^TNX"]["Close"] = 4.0
        D["^VIX"]["Close"] = 15 + 10 * rng.random(len(idx))
        D["^VIX3M"]["Close"] = 18 + 5 * rng.random(len(idx))
        un = pd.Series(5 + np.sin(np.arange(len(idx)) / 500), idx).resample("MS").first()
        return D, un
    import yfinance as yf
    D = {}
    for t in ETF_HL + FUNDS + IDX + SECT + NDX:
        try:
            d = yf.download(t, start="1995-01-01", auto_adjust=True, progress=False)
            raw = yf.download(t, start="1995-01-01", auto_adjust=False, progress=False) if t == "QQQ" else None
        except Exception as ex:  # noqa: BLE001
            print("  실패:", t, ex)
            continue
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        if len(d) == 0:
            print("  데이터 없음:", t)
            continue
        if raw is not None:
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            d["Raw"] = raw["Close"]
        D[t] = d
    print(f"  받은 종목 {len(D)}개")
    try:
        req = urllib.request.Request("https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE",
                                     headers={"User-Agent": "research-backtest"})
        txt = urllib.request.urlopen(req, timeout=30).read().decode()
        u = pd.read_csv(io.StringIO(txt))
        u.columns = ["date", "v"]
        un = pd.Series(pd.to_numeric(u["v"], errors="coerce").values, pd.to_datetime(u["date"]))
        print(f"  실업률: {un.index[0].date()} ~ {un.index[-1].date()}")
    except Exception as ex:  # noqa: BLE001
        print("  실업률 실패:", ex)
        un = None
    return D, un


class Mkt:
    pass


def prep():
    D, un = fetch()
    idx = D["^GSPC"].index
    idx = idx[idx >= "1998-01-01"]
    C = pd.DataFrame({t: d["Close"] for t, d in D.items()}).reindex(idx).ffill()
    # QQQ·IWM 상장 전은 지수 수익률로 앞을 이음(신호 계산용; 시험은 2000년부터라 QQQ는 실제 값)
    for a, b in (("QQQ", "^NDX"), ("IWM", "^RUT")):
        s = C[a].dropna()
        if len(s) and b in C:
            pre = C[b][C.index < s.index[0]].dropna()
            if len(pre):
                C.loc[pre.index, a] = pre / C[b].loc[s.index[0]] * s.iloc[0]
    rf = (C["^IRX"].ffill() / 100).fillna(0.0)
    R = C.pct_change(fill_method=None).fillna(0.0)
    # 상장 전(값 없음) 구간은 수익 0 → 그 종목을 고르면 현금처럼 됨. 모멘텀 계산에서 NaN이라 고르지 않음.
    bars = {}
    for t in ETF_HL:
        if t not in D:
            continue
        d = D[t].reindex(idx)
        b = Mkt()
        b.c = C[t]
        b.o, b.h, b.l = d["Open"], d["High"], d["Low"]
        b.name = t
        bars[t] = b
    if un is not None:
        # 발표 지연 1개월 반영: 그달 값은 다음 달 초부터 사용
        un = un.copy()
        un.index = un.index + pd.offsets.MonthBegin(1) + pd.Timedelta(days=7)
        un = un.reindex(idx, method="ffill")
    raw = D["QQQ"]["Raw"].reindex(idx) if "Raw" in D["QQQ"] else None
    return C, R, rf, bars, un, raw


def lev(r, rf, L):
    if L == 1:
        return r
    fee = 0.0095 if L >= 2 else 0.0095 * (L - 1)
    return L * r - (fee + (L - 1) * (rf + SPREAD)) / 252


# ================================================================ 엔진
def vsim(r, w, rf, lag=1):
    """한 종목 비중 w(판단일 종가 기준). lag=1: 다음 날 종가 체결, 0: 그날 종가."""
    r = r.loc[START:]
    p = w.reindex(r.index).ffill().fillna(0.0).shift(lag).fillna(0.0)
    pp = p.shift(1).fillna(0.0)
    cash = 1 - pp
    rfv = rf.reindex(r.index).fillna(0.0)
    cr = np.where(cash >= 0, rfv, rfv + SPREAD) / 252
    ret = pp * r + cash * cr - COST * (p - pp).abs()
    E = (1 + ret).cumprod()
    return E, p


def msim(R, W, rf, lag=1):
    """여러 종목. W 행=판단일. 정해진 날(월말 등)에만 판단하면 그날마다 비중을 다시 맞춤."""
    R = R.loc[START:]
    sparse = len(W.loc[START:]) < 0.5 * len(R)
    reb = None
    if sparse:
        reb = pd.Series(1.0, W.index).reindex(R.index).fillna(0.0).shift(lag).fillna(0.0).values > 0
    W = W.reindex(R.index).ffill().fillna(0.0).shift(lag).fillna(0.0)
    cols = list(W.columns)
    r = R.reindex(columns=cols).fillna(0.0).values
    w = W.values
    rfv = rf.reindex(R.index).fillna(0.0).values
    n = len(R)
    v = np.zeros(len(cols))
    cash = 1.0
    eq = np.empty(n)
    expo = np.empty(n)
    prev = None
    for i in range(n):
        if i > 0:
            v = v * (1 + r[i])
            cash *= 1 + (rfv[i] if cash >= 0 else rfv[i] + SPREAD) / 252
        tot = v.sum() + cash
        t = w[i]
        if prev is None or np.any(np.abs(t - prev) > 1e-9) or (reb is not None and reb[i]):
            nv = t * tot
            tot -= COST * np.abs(nv - v).sum()
            v = t * tot
            cash = tot - v.sum()
            prev = t
        eq[i] = v.sum() + cash
        expo[i] = v.sum() / eq[i] if eq[i] > 0 else 0.0
    E = pd.Series(eq, R.index)
    # 보유 구간: 고른 종목 묶음이 바뀌기 전까지
    key = pd.Series([",".join(map(str, np.nonzero(row > 1e-9)[0])) for row in w], R.index)
    return E, pd.Series(expo, R.index), key


def seg_stats(E, p=None, key=None):
    E = E / E.iloc[0]
    yrs = (E.index[-1] - E.index[0]).days / 365.25
    cagr = E.iloc[-1] ** (1 / yrs) - 1
    mdd = (E / E.cummax() - 1).min()
    s = {"CAGR": cagr, "MDD": mdd, "칼마": cagr / abs(mdd) if mdd < 0 else np.nan, "승률": np.nan, "손익비": np.nan,
         "매매수": np.nan, "투자비중": np.nan}
    if key is None and p is not None:
        key = (p > 1e-9).astype(int)
    if key is not None:
        grp = (key != key.shift(1)).cumsum()
        rets = []
        for _, idx in key.groupby(grp).groups.items():
            k = key.loc[idx[0]]
            if isinstance(k, str) and k == "" or (not isinstance(k, str) and k == 0):
                continue
            a, b = idx[0], idx[-1]
            pa = E.index.get_loc(a)
            base = E.iloc[pa - 1] if pa > 0 else E.iloc[0]
            rets.append(E.loc[b] / base - 1)
        s["매매수"] = len(rets)
        if len(rets) >= 3:
            wins = [x for x in rets if x > 0]
            loss = [x for x in rets if x <= 0]
            s["승률"] = len(wins) / len(rets)
            if wins and loss:
                s["손익비"] = np.mean(wins) / abs(np.mean(loss))
    if p is not None:
        s["투자비중"] = p.clip(lower=0).mean()
    return s


def pc(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x*100:.1f}%"


# ================================================================ 도구
def month_end(idx):
    s = idx.to_series()
    return (s.dt.month != s.shift(-1).dt.month).values


def at_me(w):
    me = month_end(w.index)
    return w.where(me).ffill()


def latch(on, off):
    st, out = False, np.empty(len(on))
    for i, (a, b) in enumerate(zip(on.values, off.values)):
        if not st and a:
            st = True
        elif st and b:
            st = False
        out[i] = 1.0 if st else 0.0
    return pd.Series(out, on.index)


def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def sma(c, n):
    return c.rolling(n).mean()


def vol(c, n=20):
    return c.pct_change().rolling(n).std() * math.sqrt(252)


def mom(c, n):
    return c / c.shift(n) - 1


def atr(b, n):
    tr = pd.concat([b.h - b.l, (b.h - b.c.shift(1)).abs(), (b.l - b.c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


# ================================================================ 한 종목 규칙  f(b) -> 비중
def F(x):
    return x.astype(float)


RULES = {}   # 이름 -> (함수, 출처, lag, 고가저가 필요)


def rule(nm, src, lag=1, hl=False):
    def deco(f):
        RULES[nm] = (f, src, lag, hl)
        return f
    return deco


# 추세: 이동평균
for n in (50, 100, 150, 200):
    rule(f"종가 > {n}일선", "이평 추세 추종(Gayed·Bilello 2016 등)")(lambda b, n=n: F(b.c > sma(b.c, n)))
rule("종가 > 200일 지수이평", "EMA 추세 추종")(lambda b: F(b.c > b.c.ewm(span=200, adjust=False).mean()))
for k in (0.01, 0.02, 0.03):
    rule(f"200일선 ±{int(k*100)}% 띠", "이평 띠(잦은 들락날락 줄이기)")(
        lambda b, k=k: latch(b.c > sma(b.c, 200) * (1 + k), b.c < sma(b.c, 200) * (1 - k)))
rule("200일선 이틀 연속 확인", "이평 확인 규칙")(
    lambda b: latch((b.c > sma(b.c, 200)) & (b.c.shift(1) > sma(b.c, 200).shift(1)),
                    (b.c < sma(b.c, 200)) & (b.c.shift(1) < sma(b.c, 200).shift(1))))
rule("Faber 10개월 이평", "Faber, A Quantitative Approach to TAA (2007)")(
    lambda b: at_me(F(b.c > b.c.where(month_end(b.c.index)).dropna().rolling(10).mean().reindex(b.c.index).ffill())))
rule("12개월 이평(월말)", "Faber 변형 / 12개월 추세")(
    lambda b: at_me(F(b.c > b.c.where(month_end(b.c.index)).dropna().rolling(12).mean().reindex(b.c.index).ffill())))
rule("골든크로스 50/200", "널리 알려진 이평 교차")(lambda b: F(sma(b.c, 50) > sma(b.c, 200)))
rule("이평 교차 20/100", "이평 교차 변형")(lambda b: F(sma(b.c, 20) > sma(b.c, 100)))
rule("주봉 10/40 교차", "Ivy Portfolio류 주간 이평(50/200일)")(lambda b: F(sma(b.c, 50) > sma(b.c, 200)).where(
    b.c.index.weekday == 4).ffill())
rule("MACD 12/26/9", "Appel MACD")(lambda b: F((b.c.ewm(span=12).mean() - b.c.ewm(span=26).mean()) >
                                             (b.c.ewm(span=12).mean() - b.c.ewm(span=26).mean()).ewm(span=9).mean()))
rule("MACD 0선 위", "MACD 0선")(lambda b: F(b.c.ewm(span=12).mean() > b.c.ewm(span=26).mean()))
rule("3중 이평 정배열 20>50>200", "이평 정배열")(
    lambda b: F((sma(b.c, 20) > sma(b.c, 50)) & (sma(b.c, 50) > sma(b.c, 200))))
# 돌파
for a, z in ((20, 10), (55, 20), (100, 50), (200, 100)):
    rule(f"돈치안 {a}/{z} 돌파", "터틀 트레이딩(Dennis) 채널 돌파")(
        lambda b, a=a, z=z: latch(b.c > b.c.rolling(a).max().shift(1), b.c < b.c.rolling(z).min().shift(1)))
for k in (0.05, 0.10, 0.15, 0.20):
    rule(f"52주 고점 -{int(k*100)}% 안", "George·Hwang(2004) 52주 고점")(
        lambda b, k=k: F(b.c >= b.c.rolling(252).max() * (1 - k)))
rule("슈퍼트렌드 10/3", "트레이딩뷰 슈퍼트렌드", hl=True)(lambda b: supertrend(b, 10, 3))
rule("일목 구름 위", "일목균형표(호소다)", hl=True)(lambda b: ichimoku(b))
# 모멘텀
for n, lab in ((21, 1), (63, 3), (126, 6), (189, 9), (252, 12)):
    rule(f"절대 모멘텀 {lab}개월", "Moskowitz·Ooi·Pedersen(2012) 시계열 모멘텀")(
        lambda b, n=n: at_me(F(mom(b.c, n) > 0)))
rule("12-1개월 모멘텀", "Jegadeesh·Titman 12-1")(lambda b: at_me(F(b.c.shift(21) / b.c.shift(252) - 1 > 0)))
rule("평균 모멘텀 스코어", "systrader79 평균모멘텀스코어(1~12개월)")(
    lambda b: at_me(sum(F(mom(b.c, 21 * k) > 0) for k in range(1, 13)) / 12))
rule("13612W 모멘텀 > 0", "Keller 13612W")(
    lambda b: at_me(F(12 * mom(b.c, 21) + 4 * mom(b.c, 63) + 2 * mom(b.c, 126) + mom(b.c, 252) > 0)))
# 평균회귀 (출처처럼 그날 종가 체결)
rule("Connors RSI(2)<10", "Connors·Alvarez", lag=0)(
    lambda b: latch((b.c > sma(b.c, 200)) & (rsi(b.c, 2) < 10), b.c > sma(b.c, 5)))
rule("Connors RSI(2)<5", "Connors·Alvarez", lag=0)(
    lambda b: latch((b.c > sma(b.c, 200)) & (rsi(b.c, 2) < 5), b.c > sma(b.c, 5)))
rule("RSI(2)<10 필터 없음", "Connors 변형", lag=0)(lambda b: latch(rsi(b.c, 2) < 10, b.c > sma(b.c, 5)))
rule("누적 RSI(2) 2일 < 35", "Connors 누적 RSI", lag=0)(
    lambda b: latch((b.c > sma(b.c, 200)) & (rsi(b.c, 2).rolling(2).sum() < 35), rsi(b.c, 2) > 65))
rule("더블 7s", "Connors 더블 7", lag=0)(
    lambda b: latch((b.c > sma(b.c, 200)) & (b.c <= b.c.rolling(7).min()), b.c >= b.c.rolling(7).max()))
rule("3일 연속 하락 매수", "연속 하락 평균회귀", lag=0)(
    lambda b: latch((b.c < b.c.shift(1)) & (b.c.shift(1) < b.c.shift(2)) & (b.c.shift(2) < b.c.shift(3)),
                    b.c > b.c.shift(1)))
rule("IBS < 0.2", "Internal Bar Strength 평균회귀", lag=0, hl=True)(
    lambda b: latch((b.c - b.l) / (b.h - b.l).replace(0, np.nan) < 0.2,
                    (b.c - b.l) / (b.h - b.l).replace(0, np.nan) > 0.8))
rule("볼린저 하단 매수", "Bollinger 평균회귀", lag=0)(
    lambda b: latch(b.c < sma(b.c, 20) - 2 * b.c.rolling(20).std(), b.c > sma(b.c, 20)))
# 변동성
for th in (0.15, 0.20, 0.25, 0.30):
    rule(f"20일 변동성 < {int(th*100)}%", "저변동성 국면 보유")(lambda b, th=th: F(vol(b.c) < th))
for tg in (0.10, 0.15, 0.20, 0.25):
    rule(f"목표 변동성 {int(tg*100)}% (최대 1배)", "변동성 타깃(Harvey 외 2018)")(
        lambda b, tg=tg: at_me((tg / vol(b.c)).clip(upper=1.0)))
rule("Moreira·Muir 1배 상한", "Moreira·Muir(2017)")(lambda b: mm(b, 1.0))
rule("Moreira·Muir 2배 상한", "Moreira·Muir(2017)")(lambda b: mm(b, 2.0))
# 계절성
rule("핼러윈(11~4월)", "Bouman·Jacobsen(2002)")(
    lambda b: pd.Series(np.where((b.c.index.month >= 11) | (b.c.index.month <= 4), 1.0, 0.0), b.c.index))
rule("월말 효과", "Lakonishok·Smidt(1988), Quantpedia", lag=0)(lambda b: tom(b.c))
rule("중간선거 해 1~9월 쉼", "Hirsch, Stock Trader's Almanac 대통령 주기")(
    lambda b: pd.Series(np.where((b.c.index.year % 4 == 2) & (b.c.index.month <= 9), 0.0, 1.0), b.c.index))
# 앞서 만든 것
rule("둘 다 켜질 때만", "이번 작업(변동성<20% & 52주 고점 -15% 안)")(
    lambda b: F((vol(b.c) < 0.20) & (b.c >= b.c.rolling(252).max() * 0.85)))


def supertrend(b, n, m):
    a = atr(b, n)
    mid = (b.h + b.l) / 2
    up, dn = (mid + m * a).values, (mid - m * a).values
    c = b.c.values
    st = np.zeros(len(c))
    fu, fd = up.copy(), dn.copy()
    trend = 1
    for i in range(1, len(c)):
        if np.isnan(up[i]) or np.isnan(fu[i - 1]):
            continue
        fu[i] = up[i] if (up[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fd[i] = dn[i] if (dn[i] > fd[i - 1] or c[i - 1] < fd[i - 1]) else fd[i - 1]
        if trend == 1 and c[i] < fd[i]:
            trend = -1
        elif trend == -1 and c[i] > fu[i]:
            trend = 1
        st[i] = 1.0 if trend == 1 else 0.0
    return pd.Series(st, b.c.index)


def ichimoku(b):
    t = (b.h.rolling(9).max() + b.l.rolling(9).min()) / 2
    k = (b.h.rolling(26).max() + b.l.rolling(26).min()) / 2
    sa = ((t + k) / 2).shift(26)
    sb = ((b.h.rolling(52).max() + b.l.rolling(52).min()) / 2).shift(26)
    return F(b.c > pd.concat([sa, sb], axis=1).max(axis=1))


def mm(b, cap):
    var = (b.c.pct_change() ** 2).rolling(21).mean() * 252
    tgt = (b.c.loc[:IS_END].pct_change().std() * math.sqrt(252)) ** 2   # 학습 구간 평균 분산(출처처럼 보유와 같은 변동성)
    return at_me((tgt / var).clip(upper=cap))


def tom(c):
    s = c.index.to_series()
    ym = s.dt.year * 12 + s.dt.month
    k = s.groupby(ym).cumcount()
    left = s.groupby(ym).transform("count") - k
    hold = (left == 1) | (k <= 2)
    return hold.shift(-1).fillna(False).astype(bool).astype(float)


# ---------------------------------------------------------------- 장중 규칙(직접 수익 계산)
def vol_breakout(b, k=0.5):
    """래리 윌리엄스 변동성 돌파(강환국 소개): 시가 + k×전일 범위 돌파 시 매수, 다음 날 시가 매도."""
    rng = (b.h - b.l).shift(1)
    entry = b.o + k * rng
    hit = (b.h >= entry) & rng.notna()
    px = np.maximum(entry, b.o)
    ret = (b.o.shift(-1) / px - 1 - 2 * COST).where(hit, 0.0).fillna(0.0)
    ret = ret.shift(1).fillna(0.0)   # 수익은 다음 날 시가에 실현
    p = F(hit).shift(1).fillna(0.0)
    return ret, p


def night_only(b, cost=True):
    ret = (b.o / b.c.shift(1) - 1 - (2 * COST if cost else 0.0)).fillna(0.0)
    return ret, pd.Series(0.5, b.c.index)


# ================================================================ 여러 종목 규칙
def mom_tbl(C, ns):
    return {n: C / C.shift(n) - 1 for n in ns}


def W_me(C, cols):
    me = month_end(C.index)
    return pd.DataFrame(0.0, C.index[me], cols)


def gem(C, rf, risk="SPY", intl="VGTSX", bond="VBMFX"):
    m = C / C.shift(252) - 1
    bill = (1 + rf / 252).cumprod()
    b12 = bill / bill.shift(252) - 1
    W = W_me(C, [risk, intl, bond])
    for d in W.index:
        x, y = m.at[d, risk], m.at[d, intl]
        if np.isnan(x) or np.isnan(y):
            continue
        if x > b12.at[d]:
            W.loc[d, risk if x >= y else intl] = 1.0
        else:
            W.loc[d, bond] = 1.0
    return W


def adm(C, a="SPY", b="VINEX", bond="VUSTX"):
    sc = sum(C / C.shift(n) - 1 for n in (21, 63, 126))
    W = W_me(C, [a, b, bond])
    for d in W.index:
        x, y = sc.at[d, a], sc.at[d, b]
        if np.isnan(x) or np.isnan(y):
            continue
        best = a if x >= y else b
        W.loc[d, best if max(x, y) > 0 else bond] = 1.0
    return W


def s13612w(C):
    return 12 * (C / C.shift(21) - 1) + 4 * (C / C.shift(63) - 1) + 2 * (C / C.shift(126) - 1) + (C / C.shift(252) - 1)


def s13612u(C):
    return sum(C / C.shift(n) - 1 for n in (21, 63, 126, 252)) / 4


def vaa(C, off=("SPY", "VGTSX", "VEIEX", "VBMFX"), dfn=("VWESX", "VFITX", "VFISX")):
    s = s13612w(C)
    W = W_me(C, list(off) + list(dfn))
    for d in W.index:
        o, q = s.loc[d, list(off)], s.loc[d, list(dfn)]
        if o.isna().any() or q.isna().any():
            continue
        W.loc[d, o.idxmax() if (o > 0).all() else q.idxmax()] = 1.0
    return W


def daa(C):
    risky = ["SPY", "IWM", "QQQ", "VGTSX", "VEIEX", "VGSIX", "GC=F", "^SPGSCI", "VUSTX", "VFITX", "VWESX", "VWEHX"]
    risky = [t for t in risky if t in C]
    dfn = ["VFISX", "VFITX", "VWESX"]
    can = ["VEIEX", "VBMFX"]
    s = s13612w(C)
    W = W_me(C, sorted(set(risky + dfn)))
    for d in W.index:
        cs = s.loc[d, can]
        rs = s.loc[d, risky].dropna()
        if cs.isna().any() or len(rs) < 6:
            continue
        bad = int((cs <= 0).sum())
        fd = {0: 0.0, 1: 0.5, 2: 1.0}[bad]
        top = rs.sort_values(ascending=False).index[:6]
        for t in top:
            W.loc[d, t] += (1 - fd) / 6
        if fd > 0:
            W.loc[d, s.loc[d, dfn].idxmax()] += fd
    return W


def haa(C, rf):
    off = [t for t in ["SPY", "IWM", "VGTSX", "VEIEX", "VGSIX", "^SPGSCI", "VFITX", "VUSTX"] if t in C]
    s = s13612u(C)
    bill = (1 + rf / 252).cumprod()
    sb = s13612u(pd.DataFrame({"b": bill}))["b"]
    W = W_me(C, off + ["VFITX"] if "VFITX" not in off else off)
    for d in W.index:
        if np.isnan(s.at[d, "VIPSX"]) or s.loc[d, off].isna().any():
            continue
        safe_bond = s.at[d, "VFITX"] > sb.at[d]
        if s.at[d, "VIPSX"] > 0:
            top = s.loc[d, off].sort_values(ascending=False).index[:4]
            for t in top:
                if s.at[d, t] > 0:
                    W.loc[d, t] += 0.25
                elif safe_bond:
                    W.loc[d, "VFITX"] += 0.25
        elif safe_bond:
            W.loc[d, "VFITX"] = 1.0
    return W


def laa(C, un):
    cols = ["VIVAX", "GC=F", "VFITX", "QQQ", "VFISX"]
    W = W_me(C, cols)
    s200 = C["SPY"].rolling(200).mean()
    for d in W.index:
        bad = (C.at[d, "SPY"] < s200.at[d]) and (un is not None and un.at[d] > un.rolling(252).mean().at[d])
        W.loc[d, ["VIVAX", "GC=F", "VFITX"]] = 0.25
        W.loc[d, "VFISX" if bad else "QQQ"] = 0.25
    return W


def gtaa5(C):
    cols = ["SPY", "VGTSX", "VFITX", "VGSIX", "^SPGSCI"]
    me = month_end(C.index)
    M = C[cols][me]
    W = (M > M.rolling(10).mean()).astype(float) * 0.2
    return W


def fixed(C, w, months=(3, 6, 9, 12)):
    s = C.index.to_series()
    mk = month_end(C.index) & s.dt.month.isin(months).values
    return pd.DataFrame([w] * int(mk.sum()), C.index[mk])


def sector_rot(C, n=3, trend=False):
    cols = [t for t in SECT if t in C]
    sc = sum(C[cols] / C[cols].shift(k) - 1 for k in (63, 126, 252)) / 3
    W = W_me(C, cols)
    for d in W.index:
        x = sc.loc[d].dropna()
        if len(x) < n:
            continue
        if trend and C.at[d, "SPY"] < C["SPY"].rolling(200).mean().at[d]:
            continue
        for t in x.sort_values(ascending=False).index[:n]:
            W.loc[d, t] = 1.0 / n
    return W


def stock_rot(C, n=10, trend=True):
    cols = [t for t in NDX if t in C]
    sc = C[cols].shift(21) / C[cols].shift(252) - 1
    W = W_me(C, cols)
    for d in W.index:
        x = sc.loc[d].dropna()
        if len(x) < n:
            continue
        if trend and C.at[d, "QQQ"] < C["QQQ"].rolling(200).mean().at[d]:
            continue
        for t in x.sort_values(ascending=False).index[:n]:
            W.loc[d, t] = 1.0 / n
    return W


def nine_sig(R, rf, risky, safe="VBMFX", g=0.09):
    R = R.loc[START:]
    s = R.index.to_series()
    qe = (s.dt.quarter != s.shift(-1).dt.quarter).values
    a, b, tgt, pend = 0.6, 0.4, 0.6, None
    eq = []
    for i in range(len(R)):
        if i > 0:
            a *= 1 + R[risky].iat[i]
            b *= 1 + R[safe].iat[i]
            if pend is not None:
                diff = a - pend
                move = diff if diff > 0 else -min(-diff, b)
                a -= move
                b += move - COST * abs(move) * 2
                tgt, pend = a, None
        if qe[i]:
            pend = tgt * (1 + g)
        eq.append(a + b)
    E = pd.Series(eq, R.index)
    return E, pd.Series(1.0, R.index)


def infinite(r, rf, n=40, take=0.10):
    r = r.loc[START:]
    rfv = rf.reindex(r.index).fillna(0).values
    cash, val, cb, used, px = 1.0, 0.0, 0.0, 0.0, 1.0
    cycle = cash
    eq, pos = [], []
    for i in range(len(r)):
        if i > 0:
            val *= 1 + r.iat[i]
            px *= 1 + r.iat[i]
            cash *= 1 + rfv[i] / 252
        sold = False
        if val > 0:
            avg = cb / (val / px)
            if px >= avg * (1 + take) or used >= n - 1e-9:
                cash += val * (1 - COST)
                val, cb, used, sold = 0.0, 0.0, 0.0, True
                cycle = cash
        if used < n - 1e-9 and not sold:
            unit = cycle / n
            if val == 0:
                buy = unit
            else:
                avg = cb / (val / px)
                buy = unit * (0.5 * (px <= avg) + 0.5 * (px <= avg * (1 + take)))
            buy = min(buy, cash)
            if buy > 0:
                val += buy * (1 - COST)
                cb += buy
                cash -= buy
                used += buy / unit
        eq.append(cash + val)
        pos.append(val / (cash + val))
    return pd.Series(eq, r.index), pd.Series(pos, r.index)


# ================================================================ 실행
def main():
    os.makedirs(OUT, exist_ok=True)
    C, R, rf, bars, un, raw = prep()
    q = bars["QQQ"]
    rq = R["QQQ"]

    # ---- 1) 공정성 점검
    print("=== 공정성 점검")
    E_hold, _ = vsim(rq, pd.Series(1.0, rq.index), rf)
    direct = C["QQQ"].loc[START:]
    yrs = (direct.index[-1] - direct.index[0]).days / 365.25
    print(f"  엔진 QQQ 보유 {pc(E_hold.iloc[-1]**(1/yrs)-1)} vs 자료 그대로 {pc((direct.iloc[-1]/direct.iloc[0])**(1/yrs)-1)} "
          f"(2000-01-03 ~ {direct.index[-1].date()})")
    if raw is not None:
        rr = raw.loc[START:].dropna()
        print(f"  배당 뺀 가격만 {pc((rr.iloc[-1]/rr.iloc[0])**(1/yrs)-1)} → 차이가 배당 재투자분(보유 쪽에 유리하게 포함됨)")
    for a, b in ((START, IS_END), (OOS_START, None)):
        e = E_hold.loc[a:b]
        print(f"  QQQ 보유 {a[:4]}~: {pc(seg_stats(e)['CAGR'])} / {pc(seg_stats(e)['MDD'])}")
    print(f"  현금 금리 평균 {pc(rf.loc[START:].mean())} (2000~), {pc(rf.loc[OOS_START:].mean())} (2015~)")

    S = {}

    def add(nm, src, kind, E, p=None, key=None, fam="", single=None):
        S[nm] = dict(src=src, kind=kind, E=E, p=p, key=key, fam=fam, single=single)

    add("QQQ 계속 보유", "비교 기준", "기준", E_hold, pd.Series(1.0, E_hold.index), fam="기준")
    for L in (2, 3):
        E, p = vsim(lev(rq, rf, L), pd.Series(1.0, rq.index), rf)
        add(f"QQQ {L}배 계속 보유", "비교 기준(합성)", "기준", E, p, fam="기준")

    # ---- 한 종목 규칙
    sig = {}
    for nm, (f, src, lag, hl) in RULES.items():
        w = f(q).reindex(rq.index).fillna(0.0)
        sig[nm] = w
        E, p = vsim(rq, w, rf, lag)
        fam = ("추세" if any(k in nm for k in ("일선", "이평", "교차", "MACD", "정배열", "Faber", "슈퍼", "일목", "이틀"))
               else "돌파" if ("돈치안" in nm or "52주" in nm) else "모멘텀" if "모멘텀" in nm or "13612" in nm
               else "평균회귀" if any(k in nm for k in ("RSI", "7s", "하락", "IBS", "볼린저"))
               else "변동성" if any(k in nm for k in ("변동성", "Moreira")) else "계절성" if any(
                   k in nm for k in ("핼러윈", "월말", "선거")) else "이번 작업")
        add(nm, src, "한 종목", E, p, fam=fam, single=nm)

    # 장중 규칙
    ret, p = vol_breakout(q)
    E = (1 + ret.loc[START:]).cumprod()
    add("변동성 돌파 k=0.5", "Larry Williams / 강환국 소개", "장중", E, p.loc[START:], fam="장중")
    for cst in (True, False):
        ret, p = night_only(q, cst)
        E = (1 + ret.loc[START:]).cumprod()
        add("밤에만 보유" + ("" if cst else " (비용 빼기 전, 참고)"), "Cooper·Cliff·Gulen(2008)", "장중", E, None, fam="장중")

    # 거시·시장 간
    vix = C["^VIX"]
    add_rule = lambda nm, src, w, lag=1, fam="거시": add(nm, src, "한 종목", *vsim(rq, w.reindex(rq.index).fillna(0.0), rf, lag), fam=fam)
    add_rule("VIX < 20일 때 보유", "VIX 수준 필터", F(vix < 20))
    add_rule("VIX < 50일 평균", "VIX 추세 필터", F(vix < sma(vix, 50)))
    if "^VIX3M" in C:
        add_rule("VIX < VIX3M(정상 기간구조)", "VIX 기간구조(2006~ 자료, 그 전엔 보유)",
                 F((vix < C["^VIX3M"]) | C["^VIX3M"].isna()))
    spread = C["^TNX"] - C["^IRX"]
    add_rule("장단기 금리 역전 때 쉼", "Estrella·Mishkin 수익률곡선", F(spread > 0))
    add_rule("역전 + 200일선 아래일 때만 쉼", "수익률곡선 + 추세", F((spread > 0) | (q.c > sma(q.c, 200))))
    cr = C["VWEHX"] / C["VFITX"]
    add_rule("하이일드/국채 비율 > 200일선", "신용 스프레드 추세", F(cr > sma(cr, 200)))
    add_rule("신용 OR 200일선", "신용 + 추세", F((cr > sma(cr, 200)) | (q.c > sma(q.c, 200))))
    if un is not None:
        add_rule("실업률 추세 + 200일선(성장·추세)", "Philosophical Economics GTT",
                 F(~((q.c < sma(q.c, 200)) & (un > un.rolling(252).mean()))))
    sm = C["IWM"] / C["SPY"]
    add_rule("소형/대형 비율 > 200일선", "시장 폭(소형주 상대강도)", F(sm > sma(sm, 200)))

    # ---- 섞기·투표
    v5 = (sig["종가 > 200일선"] + sig["골든크로스 50/200"] + sig["Faber 10개월 이평"] + sig["절대 모멘텀 12개월"]
          + sig["20일 변동성 < 20%"])
    add_rule("투표 5개 중 3개 이상", "여러 신호 투표", F(v5 >= 3), fam="섞기")
    add_rule("투표 비례 비중(0~100%)", "여러 신호 투표", v5 / 5, fam="섞기")
    add_rule("골든크로스 AND 저변동성", "규칙 겹치기", sig["골든크로스 50/200"] * sig["20일 변동성 < 20%"], fam="섞기")
    add_rule("골든크로스 + RSI(2) 눌림 추가 매수", "추세 + 평균회귀",
             (0.5 * sig["골든크로스 50/200"] + 0.5 * sig["Connors RSI(2)<10"]).clip(upper=1), fam="섞기")
    add_rule("반반: 골든크로스 + 둘 다", "규칙 섞기", 0.5 * sig["골든크로스 50/200"] + 0.5 * sig["둘 다 켜질 때만"], fam="섞기")
    add_rule("반반: 골든크로스 + 목표변동성 20%", "규칙 섞기",
             0.5 * sig["골든크로스 50/200"] + 0.5 * sig["목표 변동성 20% (최대 1배)"], fam="섞기")

    # ---- 레버리지
    for base, Ls in (("골든크로스 50/200", (1.3, 1.5, 2, 3)), ("둘 다 켜질 때만", (1.3, 1.5, 2, 3)),
                     ("Faber 10개월 이평", (1.5, 2, 3)), ("종가 > 200일선", (1.5, 2, 3)),
                     ("200일선 ±3% 띠", (2, 3)), ("투표 5개 중 3개 이상", (1.5, 2)),
                     ("Connors RSI(2)<10", (2, 3))):
        w = sig[base] if base in sig else F(v5 >= 3)
        lagb = RULES[base][2] if base in RULES else 1
        for L in Ls:
            E, p = vsim(lev(rq, rf, L), w, rf, lagb)
            add(f"{base} × {L}배", "레버리지판(합성)", "레버리지", E, p, fam="레버리지")
    sp = C["SPY"]
    E, p = vsim(lev(rq, rf, 3), latch(sp > sma(sp, 200) * 1.04, sp < sma(sp, 200) * 0.97).reindex(rq.index).fillna(0), rf)
    add("SPY 200일선 +4%/-3% → TQQQ", "트레이딩뷰 등 TQQQ 규칙", "레버리지", E, p, fam="레버리지")
    E, p = vsim(lev(rq, rf, 3), (sig["골든크로스 50/200"] * sig["20일 변동성 < 25%"]), rf)
    add("골든크로스 AND 변동성<25% × 3배", "레버리지 + 변동성 차단", "레버리지", E, p, fam="레버리지")

    # ---- 여러 종목 (msim)
    R2 = R.copy()
    R2["QQQx3"] = lev(rq, rf, 3)
    R2["SPYx3"] = lev(R["SPY"], rf, 3)
    R2["VUSTXx3"] = lev(R["VUSTX"], rf, 3)
    R2["QQQx2"] = lev(rq, rf, 2)
    multi = {
        "듀얼 모멘텀 GEM": (lambda: gem(C, rf), "Antonacci(2014)"),
        "GEM 나스닥판": (lambda: gem(C, rf, risk="QQQ"), "GEM 변형"),
        "GEM 나스닥/장기채": (lambda: gem(C, rf, risk="QQQ", intl="SPY", bond="VUSTX"), "GEM 변형"),
        "가속 듀얼 모멘텀": (lambda: adm(C), "EngineeredPortfolio ADM"),
        "가속 듀얼 모멘텀 나스닥판": (lambda: adm(C, a="QQQ"), "ADM 변형"),
        "VAA-G4": (lambda: vaa(C), "Keller·Keuning(2017)"),
        "VAA 나스닥 공격형": (lambda: vaa(C, off=("QQQ", "VGTSX", "VEIEX", "VBMFX")), "VAA 변형(강환국 소개)"),
        "DAA-G12": (lambda: daa(C), "Keller·Keuning(2018)"),
        "HAA": (lambda: haa(C, rf), "Keller(2023)"),
        "LAA": (lambda: laa(C, un), "Keller(2020), 강환국 소개"),
        "Faber GTAA5": (lambda: gtaa5(C), "Faber(2007) Ivy 5"),
        "영구 포트폴리오": (lambda: fixed(C, {"SPY": .25, "VUSTX": .25, "GC=F": .25}, (12,)), "Harry Browne"),
        "올웨더(단순화)": (lambda: fixed(C, {"SPY": .3, "VUSTX": .4, "VFITX": .15, "GC=F": .075, "^SPGSCI": .075}), "Dalio All Weather"),
        "골든 버터플라이": (lambda: fixed(C, {"SPY": .2, "VISVX": .2, "VUSTX": .2, "VFISX": .2, "GC=F": .2}, (12,)), "Portfolio Charts"),
        "QQQ 60 / 장기채 40": (lambda: fixed(C, {"QQQ": .6, "VUSTX": .4}), "고정 비율"),
        "QQQ 50 / 금 25 / 장기채 25": (lambda: fixed(C, {"QQQ": .5, "GC=F": .25, "VUSTX": .25}), "고정 비율"),
        "HFEA 55/45": (lambda: fixed(C, {"SPYx3": .55, "VUSTXx3": .45}), "Bogleheads HFEA"),
        "HFEA 나스닥판": (lambda: fixed(C, {"QQQx3": .55, "VUSTXx3": .45}), "HFEA 변형"),
        "섹터 모멘텀 상위 3": (lambda: sector_rot(C), "Faber(2010) 섹터 상대강도"),
        "섹터 모멘텀 상위 3 + 추세": (lambda: sector_rot(C, trend=True), "Faber 섹터 + 200일선"),
        "나스닥100 종목 모멘텀 상위 10 + 추세 (생존편향)": (lambda: stock_rot(C, 10, True), "12-1 모멘텀, 현재 구성 종목"),
        "나스닥100 종목 모멘텀 상위 10 (생존편향)": (lambda: stock_rot(C, 10, False), "12-1 모멘텀, 현재 구성 종목"),
        "골든크로스 2배 / 장기채": (lambda: pd.DataFrame({"QQQx2": sig["골든크로스 50/200"],
                                                     "VUSTX": 1 - sig["골든크로스 50/200"]}), "추세 + 쉬는 날 장기채"),
        "둘 다 2배 / 중기채": (lambda: pd.DataFrame({"QQQx2": sig["둘 다 켜질 때만"],
                                                "VFITX": 1 - sig["둘 다 켜질 때만"]}), "추세 + 쉬는 날 중기채"),
    }
    for nm, (fn, src) in multi.items():
        try:
            W = fn()
            E, X, key = msim(R2, W, rf)
            fam = "생존편향" if "생존편향" in nm else "레버리지" if any(k in nm for k in ("HFEA", "2배")) else "자산배분"
            add(nm, src, "여러 종목", E, X, key, fam=fam)
        except Exception as ex:  # noqa: BLE001
            print(f"  {nm}: 건너뜀 ({type(ex).__name__}: {ex})")
    E, p = nine_sig(R2, rf, "QQQx3")
    add("9% 신호(9sig, 단순화)", "Jason Kelly", "레버리지", E, None, fam="레버리지")
    E, p = nine_sig(R2, rf, "QQQx2")
    add("9% 신호 2배판", "Jason Kelly 변형", "레버리지", E, None, fam="레버리지")
    E, p = infinite(R2["QQQx3"], rf)
    add("무한매수법 40분할(단순화)", "라오어 무한매수법 1.0", "레버리지", E, p, fam="레버리지")
    E, p = infinite(R2["QQQx3"], rf, n=20)
    add("무한매수법 20분할(단순화)", "라오어 변형", "레버리지", E, p, fam="레버리지")
    E, p = infinite(R2["QQQx2"], rf)
    add("무한매수법 QLD 40분할(단순화)", "라오어 변형", "레버리지", E, p, fam="레버리지")

    # ---- 표 만들기
    rows, curves = [], {}
    for nm, d in S.items():
        E = d["E"]
        out = {"전략": nm, "묶음": d["fam"], "출처": d["src"], "종류": d["kind"]}
        for lab, (a, b) in (("학습", (START, IS_END)), ("검증", (OOS_START, None)), ("전체", (START, None))):
            e = E.loc[a:b]
            pp = d["p"].loc[a:b] if d["p"] is not None else None
            kk = d["key"].loc[a:b] if d["key"] is not None else None
            s = seg_stats(e, pp, kk)
            for k, v in s.items():
                out[f"{lab} {k}"] = v
        curves[nm] = E / E.iloc[0]
        rows.append(out)
    T = pd.DataFrame(rows)
    qh = T[T["전략"] == "QQQ 계속 보유"].iloc[0]
    for lab in ("학습", "검증", "전체"):
        T[f"{lab} 둘다넘음"] = (T[f"{lab} CAGR"] > qh[f"{lab} CAGR"]) & (T[f"{lab} MDD"] > qh[f"{lab} MDD"])
        T[f"{lab} 칼마넘음"] = T[f"{lab} 칼마"] > qh[f"{lab} 칼마"]

    # ---- 시작 연도 바꿔 보기
    Qc = curves["QQQ 계속 보유"]
    yrs_list = list(range(2000, 2019))

    def win_years(E):
        n = 0
        for y in yrs_list:
            a, h = E.loc[f"{y}-01-01":], Qc.loc[f"{y}-01-01":]
            sa, sh = seg_stats(a), seg_stats(h)
            n += int(sa["CAGR"] > sh["CAGR"] and sa["MDD"] > sh["MDD"])
        return n

    T["시작연도 둘다넘음"] = [win_years(curves[n]) for n in T["전략"]]

    # ---- 다른 시장
    print("\n=== 다른 시장 견고성 (한 종목 규칙, 2000~ 전체 칼마가 그 시장 보유보다 높은지)")
    mk = [t for t in ["SPY", "IWM", "EWJ", "EWG"] if t in bars]
    rob = {}
    for nm, (f, src, lag, hl) in RULES.items():
        win, tot = 0, 0
        for t in mk + (["VEIEX"] if not hl else []):
            if t in bars:
                b = bars[t]
            else:
                b = Mkt()
                b.c = C[t]
            try:
                w = f(b).reindex(R.index).fillna(0.0)
            except Exception:  # noqa: BLE001
                continue
            E, _ = vsim(R[t], w, rf, lag)
            Eh, _ = vsim(R[t], pd.Series(1.0, R.index), rf)
            win += int(seg_stats(E)["칼마"] > seg_stats(Eh)["칼마"])
            tot += 1
        rob[nm] = f"{win}/{tot}"
    for nm in list(RULES):
        pass
    T["다른 시장"] = T["전략"].map(rob).fillna("-")

    # ---- 무작위 규칙 1000개
    print("\n=== 무작위 들락날락 규칙 1000개 (평균 보유 60일, 투자 비중 약 70%)")
    rng = np.random.default_rng(7)
    idx = rq.loc[START:].index
    n = len(idx)
    rv = rq.loc[START:].values
    rfv = rf.reindex(idx).fillna(0).values / 252
    res = []
    for _ in range(1000):
        st = np.empty(n)
        cur = rng.random() < 0.7
        i = 0
        while i < n:
            dur = int(rng.geometric(1 / (60 if cur else 26)))
            st[i:i + dur] = 1.0 if cur else 0.0
            i += dur
            cur = not cur
        p = st
        pp = np.r_[0.0, p[:-1]]
        ret = pp * rv + (1 - pp) * rfv - COST * np.abs(p - pp)
        E = pd.Series(np.cumprod(1 + ret), idx)
        a, b, c = seg_stats(E.loc[:IS_END]), seg_stats(E.loc[OOS_START:]), seg_stats(E)
        res.append((a["칼마"], b["칼마"], c["CAGR"], c["MDD"], b["CAGR"], b["MDD"]))
    Rn = pd.DataFrame(res, columns=["학습칼마", "검증칼마", "전체CAGR", "전체MDD", "검증CAGR", "검증MDD"])
    full_both = ((Rn["전체CAGR"] > qh["전체 CAGR"]) & (Rn["전체MDD"] > qh["전체 MDD"])).mean()
    oos_both = ((Rn["검증CAGR"] > qh["검증 CAGR"]) & (Rn["검증MDD"] > qh["검증 MDD"])).mean()
    p95_oos = Rn["검증칼마"].quantile(0.95)
    p95_is = Rn["학습칼마"].quantile(0.95)
    # 100개 중 최고값의 분포(가족 단위 기준): 1000개를 100개씩 10묶음
    mx = [Rn["검증칼마"].iloc[k * 100:(k + 1) * 100].max() for k in range(10)]
    print(f"  무작위 규칙이 2000~ 전체에서 QQQ를 수익·낙폭 둘 다 넘은 비율: {full_both*100:.0f}%")
    print(f"  무작위 규칙이 검증 구간에서 둘 다 넘은 비율: {oos_both*100:.1f}%")
    print(f"  무작위 학습 칼마 95% 선 {p95_is:.2f}, 검증 칼마 95% 선 {p95_oos:.2f}, 100개 중 최고값 평균 {np.mean(mx):.2f}")
    T["무작위 95% 넘음(학습·검증)"] = (T["학습 칼마"] > p95_is) & (T["검증 칼마"] > p95_oos)

    cand = T[~T["묶음"].isin(["기준"]) & ~T["전략"].str.contains("참고")]
    rho = cand["학습 칼마"].rank().corr(cand["검증 칼마"].rank())
    print(f"\n시험한 규칙 {len(cand)}개. 학습 칼마 순위와 검증 칼마 순위 상관 {rho:.2f}")
    top10 = cand.sort_values("학습 칼마", ascending=False).head(10)
    print("학습 칼마 상위 10의 검증 칼마 순위:",
          [(r["전략"], int(cand["검증 칼마"].rank(ascending=False)[cand["전략"] == r["전략"]].iloc[0])) for _, r in top10.iterrows()])

    print("\n=== 전략별 (학습 / 검증 / 전체, 승률·손익비는 검증)")
    for _, r in T.iterrows():
        print(f"[{r['묶음']}] {r['전략']}: 학습 {pc(r['학습 CAGR'])}/{pc(r['학습 MDD'])} | 검증 {pc(r['검증 CAGR'])}/"
              f"{pc(r['검증 MDD'])} 승률 {pc(r['검증 승률'])} 손익비 "
              f"{'-' if np.isnan(r['검증 손익비']) else format(r['검증 손익비'], '.2f')} 매매 {r['검증 매매수']} | "
              f"전체 {pc(r['전체 CAGR'])}/{pc(r['전체 MDD'])} | 시장 {r['다른 시장']} | 시작연도 {r['시작연도 둘다넘음']}/19")

    print("\n=== 판정")
    for lab in ("학습", "검증", "전체"):
        print(f"  {lab}에서 QQQ를 수익·낙폭 둘 다 넘은 것 ({int(cand[f'{lab} 둘다넘음'].sum())}개):",
              cand[cand[f"{lab} 둘다넘음"]]["전략"].tolist())
    both = cand[cand["학습 둘다넘음"] & cand["검증 둘다넘음"]]
    print("  학습·검증 둘 다에서 둘 다 넘은 것:", both["전략"].tolist())
    strict = cand[cand["학습 칼마넘음"] & cand["검증 칼마넘음"] & cand["무작위 95% 넘음(학습·검증)"]
                  & (cand["묶음"] != "생존편향")]
    print("  위험 대비로 두 구간 모두 QQQ보다 낫고 무작위 95%선도 넘은 것:",
          [(r["전략"], r["다른 시장"], r["시작연도 둘다넘음"]) for _, r in strict.iterrows()])

    T.to_csv(os.path.join(OUT, "library10.csv"), index=False, encoding="utf-8-sig")
    Rn.to_csv(os.path.join(OUT, "random.csv"), index=False)
    pd.DataFrame(curves).to_csv(os.path.join(OUT, "curves.csv"), encoding="utf-8-sig")
    print("저장:", OUT)


if __name__ == "__main__":
    main()
