"""soxlswing22: 'SOXL SWING v4' 검증 (연구용 백테스트, 증권사 연결 없음, 남는 돈은 현금 0%).

이미지 규칙 (일본어 그림 3장)
  매수: QQQ 주봉 RSI14 <= 45 그리고 RSI28 <= 50 -> 5주 나눠 사기 (신호 주가 1주째, RSI가 회복해도 5주 계속)
  추세: SOX 지수 주봉 종가가 40주선 +2% 위면 장기 상승, -2% 아래면 장기 하락, 그 사이는 앞 상태 유지
  비중: 상승 = 20% + 80% x 진행도, 하락 = 40% x 진행도 (진행도 0~1, 한 주에 0.2씩)
        -> 매수 상승 20/36/52/68/84/100, 하락 0/8/16/24/32/40; 매도는 반대로
  매도: QQQ 주봉 RSI14 >= 75 -> 5주 나눠 팔기 (RSI가 내려도 계속), 상승이면 20% 남김, 하락 전환 때 0%
  주봉 마감으로 판단 -> 다음 거래일 시가에 바꿈. 목표 비중이 바뀔 때만 다시 맞춤. 나눠 사고파는 중에도 추세 바뀌면 반영.

정해야 했던 모호한 점 (내가 고른 것)
  a. 매수 중 매도 신호(또는 반대)가 오면 진행 중인 것을 멈추고 새 방향으로 지금 진행도에서 0.2씩 움직임
  b. 이미 다 샀는데 매수 신호, 다 팔았는데 매도 신호는 무시. 같은 방향 진행 중 신호가 또 오면 그냥 계속(다시 5주 세지 않음)
  c. 처음 상태: 진행도 0(다 판 상태), 추세는 40주선 위/아래로 시작
  d. 2010.3 SOXL 상장 전은 SOX 지수 일간 3배 합성(보수 0.95%/년, 2배 차입 단기금리)
  e. 비용 편도 0.1% (바꾼 비중만큼), 남는 돈 이자 0%

네 기준
  1. 2000~2014 학습 숫자로만 값 고름 (격자). 이미지 값은 2026년까지 보고 정한 값이라 기준 1 해당 없음
  2. 2015~ CAGR > QQQ 보유, 최대낙폭도 더 얕음
  3. 다른 시장: SPY·IWM·EWJ·EWG 각자 주봉 RSI·40주선으로 각자 3배 합성 매매, 2002~ 칼마 > 1배 보유 (3/4 이상)
  4. 2015~ 칼마 > 매수·매도 신호 주를 무작위로 같은 수만큼 둔 300개의 95% 선
"""
import os
import sys
import numpy as np
import pandas as pd

FAKE = "--fake" in sys.argv
OUT = "results_soxlswing22"
os.makedirs(OUT, exist_ok=True)
COST = 0.001
IS0, IS1, OOS0 = "2000-01-01", "2014-12-31", "2015-01-01"


def dl(t, start="1993-01-01"):
    import yfinance as yf
    d = yf.download(t, start=start, auto_adjust=True, progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    return d[["Open", "Close"]].dropna()


def fetch():
    names = ["QQQ", "^SOX", "SOXX", "SOXL", "TQQQ", "SPY", "IWM", "EWJ", "EWG", "^NDX"]
    if FAKE:
        idx = pd.bdate_range("1994-01-01", "2026-12-17")
        rng = np.random.default_rng(3)
        D = {}
        for t in names:
            c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.02, len(idx)))), idx)
            D[t] = pd.DataFrame({"Open": c.shift(1).fillna(100), "Close": c})
        D["QQQ"] = D["QQQ"].loc["1999-03-10":]
        D["SOXL"] = D["SOXL"].loc["2010-03-11":]
        D["TQQQ"] = D["TQQQ"].loc["2010-02-11":]
        irx = pd.Series(0.02, idx)
        return D, irx
    D = {}
    for t in names:
        D[t] = dl(t)
        print(f"  {t} {D[t].index[0].date()}~{D[t].index[-1].date()} {len(D[t])}일")
    irx = dl("^IRX")["Close"] / 100
    return D, irx


def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def synth3(u, irx):
    c, o = u["Close"], u["Open"]
    rf = irx.reindex(c.index).ffill().fillna(0.0)
    r = 3 * c.pct_change() - (0.0095 + 2 * rf) / 252
    C3 = 100 * (1 + r.fillna(0)).cumprod()
    og = (o / c.shift(1) - 1).where(o != c, 0.0)  # 시가가 종가와 같게 찍힌 옛 자료는 시가=전날 종가로 봄
    O3 = C3.shift(1) * (1 + 3 * og)
    return pd.DataFrame({"Open": O3.fillna(C3), "Close": C3})


def splice(real, syn):
    t0 = real.index[0]
    s = syn.loc[:t0]
    k = real["Close"].iloc[0] / s["Close"].iloc[-1]
    s = s.iloc[:-1] * k
    return pd.concat([s, real])


class Prep:
    """sig: RSI 신호용 1배 종가(일간), trd: 추세용 지수 종가(일간), lev: 매매할 3배 Open/Close"""
    def __init__(self, sig, trd, lev, start="1999-01-01"):
        idx = lev.index[lev.index >= pd.Timestamp(start)]
        idx = idx.intersection(sig.index).intersection(trd.index)
        self.idx = idx
        self.O = lev["Open"].reindex(idx).values
        self.C = lev["Close"].reindex(idx).values
        s = sig.reindex(idx)
        tr = trd.reindex(idx)
        wk = pd.Series(idx, idx).groupby(idx.to_period("W-FRI")).last()  # 그 주 마지막 거래일
        self.wdays = wk.values
        self.wpos = np.searchsorted(idx.values, wk.values)  # 주 마지막 날 위치
        ws, wt = s.reindex(wk.values), tr.reindex(wk.values)
        self.ws, self.wt = ws.values, wt.values
        self.r14 = {n: rsi(ws, n).values for n in (14, 28)}
        self.wtser = wt
        self.ma = {m: wt.rolling(m).mean().values for m in (30, 40, 50)}
        self.wsser = ws

    def rs(self, n):
        if n not in self.r14:
            self.r14[n] = rsi(self.wsser, n).values
        return self.r14[n]


def weekly_targets(P, b14=45, b28=50, s14=75, steps=5, ma=40, band=0.02, up0=0.2, dmul=0.4, sigs=None):
    """주마다 목표 비중. 돌려줌: tgt(주 수), 상태 기록."""
    nW = len(P.wpos)
    r14, r28 = P.rs(14), P.rs(28)
    m = P.ma[ma]
    trend = None
    C = 0.0
    mode, left = None, 0  # 'buy' / 'sell'
    step = 1.0 / steps
    tgt = np.full(nW, np.nan)
    st = []
    for k in range(nW):
        if np.isnan(m[k]) or np.isnan(r28[k]) or k < 30:
            st.append((None, C, mode))
            continue
        x = P.wt[k]
        if trend is None:
            trend = x >= m[k]
        elif x > m[k] * (1 + band):
            trend = True
        elif x < m[k] * (1 - band):
            trend = False
        if sigs is None:
            bsig = r14[k] <= b14 and (b28 is None or r28[k] <= b28)
            ssig = r14[k] >= s14
        else:
            bsig, ssig = sigs[0][k], sigs[1][k]
        if bsig and C < 1 - 1e-9 and mode != "buy":
            mode, left = "buy", steps
        elif ssig and C > 1e-9 and mode != "sell":
            mode, left = "sell", steps
        if mode == "buy":
            C = min(1.0, C + step)
            left -= 1
            if left <= 0 or C >= 1 - 1e-9:
                mode = None
        elif mode == "sell":
            C = max(0.0, C - step)
            left -= 1
            if left <= 0 or C <= 1e-9:
                mode = None
        tgt[k] = (up0 + (1 - up0) * C) if trend else dmul * C
        st.append((trend, C, mode))
    return tgt, st


def simulate(P, tgt):
    """주 마지막 날 종가에 판단 -> 다음 거래일 시가에 목표로 맞춤. 목표가 바뀔 때만. 남는 돈 0%."""
    n = len(P.C)
    O, C = P.O, P.C
    reb = {}
    prev = None
    for k, pos in enumerate(P.wpos):
        t = tgt[k]
        if np.isnan(t):
            continue
        if prev is None or abs(t - prev) > 1e-9:
            if pos + 1 < n:
                reb[pos + 1] = t
            prev = t
    eq = np.ones(n)
    w_hold = 0.0  # 보유 비중(직전 맞춘 때)
    V0, base = 1.0, None  # 구간 시작 가치, 구간 시작 시가
    expo = np.zeros(n)
    keys = sorted(reb)
    # 구간별 벡터 계산
    starts = [0] + keys
    ends = keys + [n]
    V = 1.0
    w = 0.0
    px0 = C[0]
    for a, b in zip(starts, ends):
        if a in reb:
            # a일 시가: 이전 구간 끝 가치
            Vo = V * (w * O[a] / px0 + 1 - w) if a > 0 else V
            wdrift = (w * O[a] / px0) / (w * O[a] / px0 + 1 - w) if a > 0 and V > 0 else 0.0
            nw = reb[a]
            Vo -= Vo * abs(nw - wdrift) * COST
            V, w, px0 = Vo, nw, O[a]
            seg = V * (w * C[a:b] / px0 + 1 - w)
        else:
            seg = V * (w * C[a:b] / px0 + 1 - w)
        eq[a:b] = seg
        val = w * C[a:b] / px0
        expo[a:b] = val / (val + 1 - w) if w > 0 else 0.0
    return pd.Series(eq, P.idx), pd.Series(expo, P.idx), len(keys)


def stats_eq(eq, a=None, b=None):
    e = eq.loc[a:b]
    e = e / e.iloc[0]
    yrs = (e.index[-1] - e.index[0]).days / 365.25
    cagr = e.iloc[-1] ** (1 / yrs) - 1
    mdd = (e / e.cummax() - 1).min()
    return cagr, mdd, cagr / abs(mdd) if mdd < 0 else np.nan, e.iloc[-1]


def hold(c, a=None, b=None):
    return stats_eq(c, a, b)


def rand_p95(P, kw, a0, seed=11, n=300):
    tgt, st = weekly_targets(P, **kw)
    r14, r28 = P.rs(14), P.rs(28)
    k0 = int(np.searchsorted(P.wdays, np.datetime64(a0)))
    b28 = kw.get("b28", 50)
    bs = np.array([(r14[k] <= kw.get("b14", 45)) and (b28 is None or r28[k] <= b28) for k in range(len(r14))])
    ss = np.array([r14[k] >= kw.get("s14", 75) for k in range(len(r14))])
    nb, ns = bs[k0:].sum(), ss[k0:].sum()
    rng = np.random.default_rng(seed)
    out = []
    W = len(r14)
    kw2 = {k: v for k, v in kw.items() if k not in ("b14", "b28", "s14")}
    for _ in range(n):
        b2, s2 = bs.copy(), ss.copy()
        b2[k0:], s2[k0:] = False, False
        cand = np.arange(k0, W)
        pick = rng.choice(cand, nb + ns, replace=False)
        b2[pick[:nb]] = True
        s2[pick[nb:]] = True
        t2, _ = weekly_targets(P, sigs=(b2, s2), **kw2)
        e, _, _ = simulate(P, t2)
        out.append(stats_eq(e, a0)[2])
    return float(np.nanpercentile(out, 95)), int(nb), int(ns)


def main():
    print(__doc__)
    D, irx = fetch()
    sox_syn = synth3(D["^SOX"], irx)
    soxl = splice(D["SOXL"], sox_syn)
    q = D["QQQ"]["Close"]
    sox = D["^SOX"]["Close"]
    P = Prep(q, sox, soxl, start="1999-03-10")
    img = dict(b14=45, b28=50, s14=75, steps=5, ma=40, band=0.02, up0=0.2, dmul=0.4)

    print("=== 1. 이미지 규칙 그대로")
    qh_is, qh_oos = hold(q, IS0, IS1), hold(q, OOS0)
    print(f"  QQQ 보유: 학습 {qh_is[0]:.1%}/{qh_is[1]:.1%} 칼마 {qh_is[2]:.2f}, 검증 {qh_oos[0]:.1%}/{qh_oos[1]:.1%} 칼마 {qh_oos[2]:.2f}")
    tg, st = weekly_targets(P, **img)
    eq, ex, nreb = simulate(P, tg)
    rows = []
    for nm, a, b in [("2000~2014 학습(합성 SOXL)", IS0, IS1), ("2015~ 검증", OOS0, None), ("실제 SOXL 2010.4~", "2010-04-01", None), ("전체 2000~", IS0, None)]:
        s = stats_eq(eq, a, b)
        sh = hold(soxl["Close"], a, b)
        qq = hold(q, a, b)
        avg = ex.loc[a:b].mean()
        print(f"  {nm}: 연 {s[0]:.1%}, 낙폭 {s[1]:.1%}, 칼마 {s[2]:.2f}, {s[3]:.1f}배, 평균 SOXL 비중 {avg:.0%} | SOXL 보유 {sh[0]:.1%}/{sh[1]:.1%} | QQQ 보유 {qq[0]:.1%}/{qq[1]:.1%}")
        rows.append(dict(구간=nm, CAGR=s[0], MDD=s[1], 칼마=s[2], 배수=s[3], 평균비중=avg, SOXL보유CAGR=sh[0], SOXL보유MDD=sh[1], QQQ보유CAGR=qq[0], QQQ보유MDD=qq[1]))
    pd.DataFrame(rows).to_csv(f"{OUT}/image_rule.csv", index=False)
    yr = eq.groupby(eq.index.year).apply(lambda x: x.iloc[-1] / x.iloc[0] - 1)
    qy = q.groupby(q.index.year).apply(lambda x: x.iloc[-1] / x.iloc[0] - 1)
    print("  연도별(전략/QQQ):", ", ".join(f"{y} {v:+.0%}/{qy.get(y, np.nan):+.0%}" for y, v in yr.loc[2000:].items()))
    # 신호 기록
    r14, r28 = P.rs(14), P.rs(28)
    L = []
    for k in range(len(P.wdays)):
        b = r14[k] <= 45 and r28[k] <= 50
        s = r14[k] >= 75
        if b or s:
            L.append(dict(주=pd.Timestamp(P.wdays[k]).date(), 신호="매수" if b else "매도", RSI14=r14[k], RSI28=r28[k], 추세=st[k][0], 진행도=st[k][1]))
    sig = pd.DataFrame(L)
    sig.to_csv(f"{OUT}/signals.csv", index=False)
    print(f"  매수 신호 주 {int((sig.신호 == '매수').sum())}개, 매도 신호 주 {int((sig.신호 == '매도').sum())}개, 비중 바꾼 날 {nreb}번")
    for t in ["2000", "2008", "2018", "2020", "2022", "2025", "2026"]:
        x = sig[sig.주.astype(str).str.startswith(t)]
        if len(x):
            print(f"    {t}: " + ", ".join(f"{r.주} {r.신호} {r.RSI14:.0f}/{r.RSI28:.0f}" for r in x.itertuples())[:400])
    print(f"  최대 낙폭 구간: {(eq / eq.cummax() - 1).idxmin().date()}")
    for nm, a, b in [("2000~2002", "2000-01-01", "2002-12-31"), ("2008", "2007-10-01", "2009-03-31"), ("2022", "2021-12-01", "2022-12-31")]:
        s = stats_eq(eq, a, b)
        print(f"    {nm}: 전략 {s[3] - 1:+.0%} (낙폭 {s[1]:.0%}), QQQ {hold(q, a, b)[3] - 1:+.0%}, SOXL {hold(soxl['Close'], a, b)[3] - 1:+.0%}")

    print("=== 2. 같은 규칙, 다른 매매 대상 (실제 상장 뒤, 2010.4~)")
    tq = D["TQQQ"]
    for nm, trd, lev in [("TQQQ (추세도 QQQ 40주선)", q, tq), ("TQQQ (추세는 SOX)", sox, tq), ("SOXX 1배", sox, D["SOXX"]), ("QQQ 1배", q, D["QQQ"])]:
        Pp = Prep(q, trd, lev, start="2009-06-01")
        e2, x2, _ = simulate(Pp, weekly_targets(Pp, **img)[0])
        s = stats_eq(e2, "2010-04-01")
        s2 = stats_eq(e2, OOS0)
        print(f"  {nm}: 2010.4~ {s[0]:.1%}/{s[1]:.1%}, 2015~ {s2[0]:.1%}/{s2[1]:.1%} 칼마 {s2[2]:.2f}, 평균 비중 {x2.loc['2010-04-01':].mean():.0%}")

    print("=== 3. 값 하나씩 바꾸기 (전체 2000~ / 2015~)")
    one = dict(b14=[35, 40, 45, 50, 55], b28=[45, 50, 55, None], s14=[65, 70, 75, 80, 85], steps=[1, 3, 5, 8], ma=[30, 40, 50],
               band=[0.0, 0.02, 0.05], up0=[0.0, 0.2, 0.4], dmul=[0.0, 0.2, 0.4, 0.7, 1.0])
    sens = []
    for k, vals in one.items():
        line = []
        for v in vals:
            kw = dict(img, **{k: v})
            e, _, _ = simulate(P, weekly_targets(P, **kw)[0])
            a, b = stats_eq(e, IS0), stats_eq(e, OOS0)
            sens.append(dict(항목=k, 값=v, 전체CAGR=a[0], 전체MDD=a[1], 검증CAGR=b[0], 검증MDD=b[1]))
            line.append(f"{v}: {a[0]:.0%}/{a[1]:.0%} 검증 {b[0]:.0%}/{b[1]:.0%}")
        print(f"  {k}: " + " | ".join(line))
    pd.DataFrame(sens).to_csv(f"{OUT}/sensitivity.csv", index=False)

    print("=== 4. 네 기준")
    sl_oos = hold(soxl["Close"], OOS0)
    print(f"  SOXL 보유 검증 {sl_oos[0]:.1%}/{sl_oos[1]:.1%} 칼마 {sl_oos[2]:.2f}")
    grid = [dict(b14=a, b28=b, s14=c, steps=d, ma=e, band=f, up0=g, dmul=h)
            for a in (40, 45, 50) for b in (50, None) for c in (70, 75, 80) for d in (1, 5) for e in (30, 40, 50)
            for f in (0.0, 0.02) for g in (0.0, 0.2) for h in (0.0, 0.4, 1.0)]
    G = []
    for g in grid:
        e, x, nr = simulate(P, weekly_targets(P, **g)[0])
        a, b = stats_eq(e, IS0, IS1), stats_eq(e, OOS0)
        G.append(dict(**g, 학습CAGR=a[0], 학습MDD=a[1], 학습칼마=a[2], 검증CAGR=b[0], 검증MDD=b[1], 검증칼마=b[2], 바꾼날=nr))
    G = pd.DataFrame(G)
    G.to_csv(f"{OUT}/grid.csv", index=False)
    beat = (G.검증CAGR > qh_oos[0]) & (G.검증MDD > qh_oos[1])
    print(f"  격자 {len(G)}개. 검증에서 QQQ를 수익·낙폭 둘 다 넘음 {int(beat.sum())}개 (사후), 수익만 넘음 {int((G.검증CAGR > qh_oos[0]).sum())}개")
    print(f"  검증 낙폭 중앙값 {G.검증MDD.median():.1%}, 가장 얕은 {G.검증MDD.max():.1%}")
    print(f"  학습 칼마·검증 칼마 순위 상관 {G[['학습칼마', '검증칼마']].rank().corr().iloc[0, 1]:.2f}")
    if beat.any():
        print("  사후로 둘 다 넘은 것(위 5):")
        for r in G[beat].sort_values("검증칼마", ascending=False).head(5).itertuples():
            print(f"    {r.b14}/{r.b28}/{r.s14} {r.steps}주 {r.ma}주선 ±{r.band:.0%} 상승바닥{r.up0} 하락배수{r.dmul}: 학습 {r.학습CAGR:.1%}/{r.학습MDD:.1%} 검증 {r.검증CAGR:.1%}/{r.검증MDD:.1%}")
    cands = {}
    cands.setdefault(G.학습칼마.idxmax(), []).append("학습 칼마 1등")
    for lim in (-0.35, -0.50):
        s_ = G[G.학습MDD >= lim]
        if len(s_):
            cands.setdefault(s_.학습CAGR.idxmax(), []).append(f"학습 낙폭 {int(lim * 100)}% 안 CAGR 1등")
    im = G[(G.b14 == 45) & (G.b28 == 50) & (G.s14 == 75) & (G.steps == 5) & (G.ma == 40) & (G.band == 0.02) & (G.up0 == 0.2) & (G.dmul == 0.4)]
    if len(im):
        cands.setdefault(im.index[0], []).append("이미지 값")
        print(f"  이미지 값 학습 칼마 순위 {int(G.학습칼마.rank(ascending=False)[im.index[0]])}/{len(G)}")
    other = {}
    for t in ["SPY", "IWM", "EWJ", "EWG"]:
        lev = synth3(D[t], irx)
        Pt = Prep(D[t]["Close"], D[t]["Close"], lev, start="2000-06-01")
        other[t] = (Pt, hold(D[t]["Close"], "2002-06-01"))
    C = []
    for k, why in cands.items():
        g = {kk: G.loc[k, kk] for kk in ("b14", "b28", "s14", "steps", "ma", "band", "up0", "dmul")}
        g = {kk: (None if (isinstance(v, float) and np.isnan(v)) else v) for kk, v in g.items()}
        g["steps"], g["ma"] = int(g["steps"]), int(g["ma"])
        row = G.loc[k]
        ok, det = 0, []
        for t, (Pt, hs) in other.items():
            et, _, _ = simulate(Pt, weekly_targets(Pt, **g)[0])
            kc = stats_eq(et, "2002-06-01")[2]
            ok += kc > hs[2]
            det.append(f"{t} {kc:.2f}/{hs[2]:.2f}{'○' if kc > hs[2] else '×'}")
        p95, nb, ns = rand_p95(P, g, OOS0)
        c1 = why != ["이미지 값"]
        c2 = row.검증CAGR > qh_oos[0] and row.검증MDD > qh_oos[1]
        c3 = ok >= 3
        c4 = row.검증칼마 > p95
        npass = int(c1) + int(c2) + int(c3) + int(c4)
        nm = f"매수 RSI14≤{g['b14']} RSI28" + (f"≤{g['b28']}" if g['b28'] is not None else " 끔") + f" 매도≥{g['s14']} {g['steps']}주 {g['ma']}주선 ±{g['band']:.0%} 상승바닥{g['up0']:.0%} 하락{g['dmul']:.0%}"
        print(f"  [{npass}/4] {nm} ({' / '.join(why)})")
        print(f"      학습 {row.학습CAGR:.1%}/{row.학습MDD:.1%}  검증 {row.검증CAGR:.1%}/{row.검증MDD:.1%} 칼마 {row.검증칼마:.2f} (무작위 95%선 {p95:.2f}, 신호 매수 {nb}·매도 {ns}주)  다른시장 {ok}/4: {'; '.join(det)}")
        C.append(dict(설정=nm, 고른이유=" / ".join(why), 학습CAGR=row.학습CAGR, 학습MDD=row.학습MDD, 검증CAGR=row.검증CAGR, 검증MDD=row.검증MDD,
                      검증칼마=row.검증칼마, 무작위95=p95, 다른시장=f"{ok}/4", 통과수=npass, 상세="; ".join(det)))
    pd.DataFrame(C).to_csv(f"{OUT}/candidates.csv", index=False)

    print("=== 5. 지금 상태")
    for k in range(len(P.wdays) - 6, len(P.wdays)):
        tr, Cc, md = st[k]
        print(f"  주 마감 {pd.Timestamp(P.wdays[k]).date()}: QQQ {P.ws[k]:.2f} RSI14 {r14[k]:.1f} RSI28 {r28[k]:.1f} | SOX {P.wt[k]:.0f} 40주선 {P.ma[40][k]:.0f} ({P.wt[k] / P.ma[40][k] - 1:+.1%}) 추세 {'상승' if tr else '하락'} | 진행도 {Cc:.1f} {md or ''} 목표 SOXL {tg[k]:.0%}")
    last = pd.Timestamp(P.wdays[-1])
    print(f"  마지막 자료일 {P.idx[-1].date()} (마지막 줄은 {'아직 끝나지 않은 주' if last.dayofweek < 4 else '마감된 주'})")
    pd.DataFrame({"전략": eq, "SOXL비중": ex, "SOXL": soxl["Close"].reindex(P.idx), "QQQ": q.reindex(P.idx)}).to_csv(f"{OUT}/curve.csv")
    print("저장:", OUT)


if __name__ == "__main__":
    main()
