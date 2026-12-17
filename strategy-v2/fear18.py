"""fear18: X에 올라온 '피어 스나이퍼(Fear Sniper)' 전략 검증 (연구용 백테스트, 증권사 연결 없음).

이미지에 적힌 규칙
  매수: SOXX RSI(14) <= 40 그리고 VIX >= 25 그리고 NFCI <= 0 (종가 판단) -> 다음 날 시가에 SOXL
        비중 = 1.2 / SOXL 20일 변동성 (30~100%로 자름, 나머지 SGOV). 매수 때 정하고 그대로 둠
  매도: 매수 뒤 SOXX가 20일선 위로 한 번 올라선 뒤, 20일선 아래로 2거래일 연속 마감 -> 다음 날 시가 전량 매도
  손절: SOXL 종가 <= 매수가 x 0.7 -> 다음 날 시가 매도, 이후 10거래일 매수 신호 무시
  대기: SOXL이 없을 때 SOXX가 200일선 위면 SOXX, 아래면 SGOV (다음 날 시가에 바꿈)
  주장: 2011.1~2026.11 연 53.8%, 최대낙폭 -58.3%, 샤프 1.04, 33회 승률 70%, 941배, 비용 편도 0.1%

이번 판에서 볼 것
  1. 그대로 재현 (NFCI를 그 주 금요일 값으로 바로 씀 = 미래 자료 가능성)
  2. NFCI 발표 지연 반영: 금요일 날짜 값은 다음 주 수요일 오전에 나옴 -> 그 수요일 종가부터 씀
     (지금 FRED 값은 나중에 고쳐진 값이라 당시 값과 다를 수 있음. 이것은 반영 못 함)
  3. 값 바꿔 보기: RSI 30~50, VIX 20~30, 손절 20~40%/없음, 이평 10~50, 비중 목표 0.8~1.6, NFCI 조건 끔
  4. 같은 네 기준: SOXL 이전(2001~2010.3)은 SOXX 일간 3배 합성(보수 0.95%/년, 차입 rf)으로 채움
     기준 1 2002~2014 학습 숫자로만 값을 고름 / 기준 2 2015~ CAGR > QQQ 보유, MDD도 더 얕음
     기준 3 SPY·IWM·EWJ·EWG(각 3배 합성)에 같은 규칙, 2002~ 칼마 > 그 시장 1배 보유
     기준 4 2015~ 칼마 > 같은 보유 기간 길이를 무작위 날짜에 둔 300개의 95% 선
  5. 지금 신호 상태
  6. 대기·남는 돈을 SGOV 대신 현금(0%)으로, SOXX 대기도 빼고 현금만 쓰는 판
"""
import os
import sys
import io
import numpy as np
import pandas as pd

FAKE = "--fake" in sys.argv
OUT = "results_fear18"
os.makedirs(OUT, exist_ok=True)
COST = 0.001
IS0, IS1, OOS0 = "2002-06-01", "2014-12-31", "2015-01-01"


def dl(t, start="1995-01-01"):
    import yfinance as yf
    d = yf.download(t, start=start, auto_adjust=True, progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    return d[["Open", "Close"]].dropna()


def nfci_fetch():
    import urllib.request
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=NFCI"
    raw = urllib.request.urlopen(url, timeout=60).read().decode()
    s = pd.read_csv(io.StringIO(raw))
    s.columns = ["date", "NFCI"]
    s["date"] = pd.to_datetime(s["date"])
    s["NFCI"] = pd.to_numeric(s["NFCI"], errors="coerce")
    return s.dropna().set_index("date")["NFCI"]


def fetch():
    if FAKE:
        idx = pd.bdate_range("2000-01-01", "2026-12-15")
        rng = np.random.default_rng(2)
        D = {}
        for t in ["SOXX", "SOXL", "QQQ", "SPY", "IWM", "EWJ", "EWG", "SGOV"]:
            c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.02, len(idx)))), idx)
            D[t] = pd.DataFrame({"Open": c.shift(1).fillna(100) * (1 + rng.normal(0, 0.003, len(idx))), "Close": c})
        D["SOXL"] = D["SOXL"].loc["2010-03-11":]
        D["SGOV"] = D["SGOV"].loc["2020-06-01":]
        vix = pd.Series(np.abs(rng.normal(20, 8, len(idx))) + 9, idx)
        nf = pd.Series(rng.normal(-0.3, 0.4, len(idx[::5])), idx[::5] + pd.Timedelta(days=0))
        irx = pd.Series(0.02, idx)
        return D, vix, nf, irx
    D = {t: dl(t) for t in ["SOXX", "SOXL", "QQQ", "SPY", "IWM", "EWJ", "EWG", "SGOV"]}
    for t, d in D.items():
        print(f"  {t} {d.index[0].date()}~{d.index[-1].date()} {len(d)}일")
    vix = dl("^VIX")["Close"]
    irx = dl("^IRX")["Close"] / 100
    nf = nfci_fetch()
    print(f"  VIX {len(vix)}일, NFCI {len(nf)}주 ({nf.index[0].date()}~{nf.index[-1].date()})")
    return D, vix, nf, irx


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def synth3(u, irx):
    """u: 1배 Open/Close, 일간 3배 합성 (보수 0.95%/년, 2배만큼 차입 rf)."""
    c, o = u["Close"], u["Open"]
    rf = irx.reindex(c.index).ffill().fillna(0.0)
    r = 3 * c.pct_change() - (0.0095 + 2 * rf) / 252
    C3 = 100 * (1 + r.fillna(0)).cumprod()
    O3 = C3.shift(1) * (1 + 3 * (o / c.shift(1) - 1))
    return pd.DataFrame({"Open": O3.fillna(C3), "Close": C3})


def splice(real, syn):
    """real 시작 전은 합성으로 채우고 이어 붙임."""
    if real is None or len(real) == 0:
        return syn
    t0 = real.index[0]
    s = syn.loc[:t0]
    k = real["Close"].iloc[0] / s["Close"].iloc[-1]
    s = s.iloc[:-1] * k
    return pd.concat([s, real])


def prep(u, lev, vix, nf, irx, sgov, nf_lag=True):
    idx = u.index.intersection(lev.index)
    u, lev = u.reindex(idx), lev.reindex(idx)
    v = vix.reindex(idx).ffill()
    # NFCI: 금요일 날짜 값. 지연 반영이면 +5일(수요일)부터 사용, 아니면 그 금요일부터
    nfx = nf.copy()
    if nf_lag:
        nfx.index = nfx.index + pd.Timedelta(days=5)
    nfd = nfx.reindex(idx.union(nfx.index)).sort_index().ffill().reindex(idx)
    rf = irx.reindex(idx).ffill().fillna(0.0)
    # 대기 자산 SGOV: 있으면 실제, 없으면 단기금리로 하루 이자
    cash_r = rf / 252
    if sgov is not None and len(sgov):
        sr = sgov["Close"].reindex(idx).pct_change()
        cash_r = cash_r.where(sr.isna(), sr)
    c = u["Close"]
    r_lc = lev["Close"].pct_change()
    lr = np.log(lev["Close"]).diff()
    return dict(idx=idx, uc=c.values, uo=u["Open"].values, lc=lev["Close"].values, lo=lev["Open"].values,
                rsi=rsi(c).values, vix=v.values, nf=nfd.values, cash=cash_r.fillna(0).values,
                vol=(lr.rolling(20).std() * np.sqrt(252)).values, s200=c.rolling(200).mean().values, c=c)


def run(P, rsi_t=40, vix_t=25, nf_t=0.0, stop=0.3, ma=20, tgt=1.2, cool=10, wait="SOXX", idle="SGOV", log=False):
    """하루 단위 계산. 종가에 판단, 다음 날 시가에 실행.
    하루 수익 = 전 보유(전일 종가->시가) + 새 보유(시가->종가). 비용은 바뀐 비중 x 0.1%."""
    uc, uo, lc, lo = P["uc"], P["uo"], P["lc"], P["lo"]
    n = len(uc)
    sm = pd.Series(uc).rolling(ma).mean().values
    s200 = P["s200"]
    cash = P["cash"] if idle == "SGOV" else np.zeros(n)
    w = np.zeros(3)  # [레버, 1배, 대기돈]
    w[2] = 1.0
    hold, entry, wL, above, below, ignore_until = False, 0.0, 0.0, False, 0, -1
    ret = np.zeros(n)
    expo = np.zeros(n)
    trades = []
    tgt_w = w.copy()
    cur = None
    for t in range(1, n):
        # 1) 시가에 어제 정한 비중으로 바꿈
        g_lev_on = lo[t] / lc[t - 1] - 1
        g_u_on = uo[t] / uc[t - 1] - 1
        r_on = w[0] * g_lev_on + w[1] * g_u_on + w[2] * 0.0
        # 밤사이 움직임으로 비중이 변함
        val = np.array([w[0] * (1 + g_lev_on), w[1] * (1 + g_u_on), w[2]])
        tot = 1 + r_on
        cw = val / tot
        if tgt_w is None:
            cost, w = 0.0, cw
        else:
            cost = np.abs(tgt_w - cw)[:2].sum() * COST  # 레버·1배 사고판 만큼 편도 비용
            w = tgt_w.copy()
        if cur is not None and cur.get("pending_entry"):
            cur["매수가"] = lo[t]
            cur["매수일"] = P["idx"][t]
            cur["pending_entry"] = False
            entry = lo[t]
        if cur is not None and cur.get("pending_exit"):
            cur["매도가"] = lo[t]
            cur["매도일"] = P["idx"][t]
            cur["수익"] = lo[t] / cur["매수가"] - 1
            trades.append(cur)
            cur = None
        g_lev_d = lc[t] / lo[t] - 1
        g_u_d = uc[t] / uo[t] - 1
        r_d = w[0] * g_lev_d + w[1] * g_u_d + w[2] * cash[t]
        ret[t] = (1 + r_on) * (1 + r_d) - 1 - cost
        val = np.array([w[0] * (1 + g_lev_d), w[1] * (1 + g_u_d), w[2] * (1 + cash[t])])
        w = val / val.sum()
        expo[t] = w[0]
        # 2) 종가 판단
        new = w.copy()
        if hold:
            if uc[t] > sm[t]:
                above, below = True, 0
            elif above:
                below += 1
            stop_hit = stop is not None and lc[t] <= entry * (1 - stop)
            if stop_hit or (above and below >= 2):
                hold = False
                if stop_hit:
                    ignore_until = t + cool
                if cur is not None:
                    cur["이유"] = "손절" if stop_hit else "20일선 아래 2일"
                    cur["pending_exit"] = True
        if not hold and t > ignore_until:
            ok = P["rsi"][t] <= rsi_t and P["vix"][t] >= vix_t and (nf_t is None or (P["nf"][t] <= nf_t))
            if ok and not np.isnan(P["vol"][t]):
                hold, above, below = True, False, 0
                wL = float(np.clip(tgt / P["vol"][t], 0.3, 1.0))
                cur = dict(판단일=P["idx"][t], 비중=wL, RSI=P["rsi"][t], VIX=P["vix"][t], NFCI=P["nf"][t], pending_entry=True)
        if hold:
            new = np.array([wL, 0.0, 1 - wL]) if w[0] == 0 else None  # 들고 있는 동안은 비중을 다시 맞추지 않음
        else:
            if wait == "SOXX" and not np.isnan(s200[t]) and uc[t] > s200[t]:
                new = np.array([0.0, 1.0, 0.0])
            else:
                new = np.array([0.0, 0.0, 1.0])
            if np.allclose(new, np.round(w, 6)) or (new[0] == 0 and w[0] == 0 and np.argmax(new) == np.argmax(w) and w.max() > 0.999):
                new = None
        tgt_w = new
    if cur is not None and not cur.get("pending_entry"):
        cur["매도가"], cur["매도일"], cur["수익"], cur["이유"] = lc[-1], P["idx"][-1], lc[-1] / cur["매수가"] - 1, "보유 중"
        trades.append(cur)
    r = pd.Series(ret, P["idx"])
    return r, pd.Series(expo, P["idx"]), trades


def stats(ret, a=None, b=None):
    x = ret.loc[a:b]
    x = x.iloc[1:] if a is None else x
    e = (1 + x).cumprod()
    yrs = len(x) / 252
    cagr = e.iloc[-1] ** (1 / yrs) - 1
    mdd = (e / e.cummax() - 1).min()
    sh = x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else np.nan
    return cagr, mdd, cagr / abs(mdd) if mdd < 0 else np.nan, sh, e.iloc[-1]


def hold_stats(c, a=None, b=None):
    return stats(c.pct_change().fillna(0), a, b)


def tstat(tr, a=None, b=None):
    x = [t for t in tr if (a is None or t["매수일"] >= pd.Timestamp(a)) and (b is None or t["매수일"] <= pd.Timestamp(b))]
    if not x:
        return 0, np.nan, np.nan
    rr = np.array([t["수익"] for t in x])
    return len(x), (rr > 0).mean(), rr.mean()


def rand_entries(P, tr, oos0, seed, n=300, **kw):
    """같은 보유 기간 길이들을 무작위 날짜에 둠 (같은 비중·대기 규칙). 2015~ 칼마 95% 선."""
    rng = np.random.default_rng(seed)
    idx = P["idx"]
    k0 = int(np.searchsorted(idx, pd.Timestamp(oos0)))
    L = [int(np.searchsorted(idx, t["매도일"]) - np.searchsorted(idx, t["매수일"])) for t in tr if t["매수일"] >= pd.Timestamp(oos0)]
    W = [t["비중"] for t in tr if t["매수일"] >= pd.Timestamp(oos0)]
    if not L:
        return np.nan
    lc, uc, cash, s200 = P["lc"], P["uc"], P["cash"], P["s200"]
    n_ = len(lc)
    rl = np.r_[0, lc[1:] / lc[:-1] - 1]
    ru = np.r_[0, uc[1:] / uc[:-1] - 1]
    wait = np.where(np.r_[False, (uc > s200)[:-1]], ru, cash)
    out = []
    for _ in range(n):
        free = n_ - k0 - sum(L)
        if free <= 0:
            break
        cuts = np.sort(rng.integers(0, free, len(L)))
        order = rng.permutation(len(L))
        r = wait.copy()
        pos = k0
        prev = 0
        for j, oi in enumerate(order):
            pos += cuts[j] - prev
            prev = cuts[j]
            a, b = pos, pos + L[oi]
            r[a:b] = W[oi] * rl[a:b] + (1 - W[oi]) * cash[a:b]
            r[a] -= COST * 2 * W[oi]
            pos = b
        out.append(stats(pd.Series(r, idx), oos0)[2])
    return float(np.nanpercentile(out, 95))


def main():
    print(__doc__)
    D, vix, nf, irx = fetch()
    soxl_syn = synth3(D["SOXX"], irx)
    soxl = splice(D["SOXL"], soxl_syn)
    rows = []
    out = []

    def line(name, r, tr, a="2011-01-03", b="2026-11-30"):
        s = stats(r, a, b)
        k, wr, av = tstat(tr, a, b)
        print(f"  {name}: 연 {s[0]:.1%}, 낙폭 {s[1]:.1%}, 샤프 {s[3]:.2f}, {s[4]:.0f}배, 매매 {k}번 승률 {wr:.0%} 평균 {av:.1%}")
        return dict(판=name, CAGR=s[0], MDD=s[1], 샤프=s[3], 배수=s[4], 매매=k, 승률=wr, 평균=av)

    # 1·2. 재현 (실제 SOXL 기간 2011.1~2026.11)
    print("=== 1. 그대로 재현 (2011.1~2026.11, 실제 SOXL·SGOV, SGOV 전은 단기금리)")
    P0 = prep(D["SOXX"], D["SOXL"], vix, nf, irx, D["SGOV"], nf_lag=False)
    P1 = prep(D["SOXX"], D["SOXL"], vix, nf, irx, D["SGOV"], nf_lag=True)
    for nm, Pp, kw in [("이미지 규칙, NFCI 지연 없음", P0, {}), ("NFCI 발표 지연 반영", P1, {}),
                       ("지연 반영 + 남는 돈·대기 현금 0%", P1, dict(idle="현금")),
                       ("지연 반영 + 대기 현금만 (SOXX 대기·SGOV 없음)", P1, dict(idle="현금", wait="현금")),
                       ("지연 반영 + NFCI 조건 끔", P1, dict(nf_t=None))]:
        r, ex, tr = run(Pp, **kw)
        out.append(line(nm, r, tr))
        if nm.startswith("NFCI 발표"):
            TR1 = tr
    for t in ["SOXL", "SOXX", "QQQ"]:
        s = hold_stats(D[t]["Close"], "2011-01-03", "2026-11-30")
        print(f"  {t} 보유: 연 {s[0]:.1%}, 낙폭 {s[1]:.1%}, 샤프 {s[3]:.2f}, {s[4]:.0f}배")
        out.append(dict(판=f"{t} 보유", CAGR=s[0], MDD=s[1], 샤프=s[3], 배수=s[4]))
    pd.DataFrame(out).to_csv(f"{OUT}/replicate.csv", index=False)
    r0, _, tr0 = run(P0)
    a_, b_ = set(t["매수일"] for t in tr0), set(t["매수일"] for t in TR1)
    print(f"  NFCI 지연 없음 매매 {len(tr0)}번, 지연 반영 {len(TR1)}번, 같은 날 산 매매 {len(a_ & b_)}번")
    # 매매 기록
    L = []
    for nm, tr in (("지연 없음", tr0), ("지연 반영", TR1)):
        for t in tr:
            L.append(dict(판=nm, **{k: v for k, v in t.items() if not k.startswith("pending")}))
    pd.DataFrame(L).to_csv(f"{OUT}/trades.csv", index=False)
    rr = pd.Series([t["수익"] for t in TR1])
    print(f"  지연 반영 매매 수익 분포: 최대 {rr.max():.1%}, 상위 3번 합 비중 {rr.nlargest(3).sum() / rr[rr > 0].sum():.0%}(이익 중), 손절 {sum(t['이유'] == '손절' for t in TR1)}번")
    # 연도별
    yr = run(P1)[0].groupby(P1["idx"].year).apply(lambda x: (1 + x).prod() - 1)
    print("  연도별(지연 반영):", ", ".join(f"{y} {v:+.0%}" for y, v in yr.loc[2011:].items()))
    yr.to_csv(f"{OUT}/yearly.csv")

    # 3. 민감도 (지연 반영, 2011~2026)
    print("=== 3. 값 하나씩 바꾸기 (나머지는 이미지 값, NFCI 지연 반영, 2011.1~2026.11)")
    one = dict(rsi_t=[30, 35, 38, 40, 42, 45, 50], vix_t=[20, 22, 25, 28, 30, 35], stop=[0.2, 0.25, 0.3, 0.35, 0.4, None],
               ma=[10, 15, 20, 25, 30, 50], tgt=[0.8, 1.0, 1.2, 1.4, 1.6], nf_t=[-0.5, -0.25, 0.0, 0.25, None])
    sens = []
    for k, vals in one.items():
        for v in vals:
            r, _, tr = run(P1, **{k: v})
            s = stats(r, "2011-01-03", "2026-11-30")
            n_, wr, _ = tstat(tr, "2011-01-03", "2026-11-30")
            sens.append(dict(항목=k, 값=v, CAGR=s[0], MDD=s[1], 매매=n_, 승률=wr))
        x = [s_ for s_ in sens if s_["항목"] == k]
        print(f"  {k}: " + " | ".join(f"{s_['값']}: {s_['CAGR']:.0%}/{s_['MDD']:.0%} {s_['매매']}번" for s_ in x))
    pd.DataFrame(sens).to_csv(f"{OUT}/sensitivity.csv", index=False)

    # 4. 네 기준 (2002~, 2010.3 전 SOXL 합성)
    print("=== 4. 네 기준 (2002.6~, SOXL 상장 전은 SOXX 3배 합성, NFCI 지연 반영)")
    PL = prep(D["SOXX"], soxl, vix, nf, irx, D["SGOV"], nf_lag=True)
    q = D["QQQ"]["Close"]
    qh_oos = hold_stats(q, OOS0)
    qh_is = hold_stats(q, IS0, IS1)
    print(f"  QQQ 보유: 학습 {qh_is[0]:.1%}/{qh_is[1]:.1%}  검증 {qh_oos[0]:.1%}/{qh_oos[1]:.1%} 칼마 {qh_oos[2]:.2f}")
    for t in ["SOXX"]:
        s = hold_stats(D[t]["Close"], OOS0)
        print(f"  SOXX 보유 검증 {s[0]:.1%}/{s[1]:.1%} 칼마 {s[2]:.2f}")
    s = hold_stats(soxl["Close"], OOS0)
    print(f"  SOXL 보유 검증 {s[0]:.1%}/{s[1]:.1%} 칼마 {s[2]:.2f}")
    grid = [dict(rsi_t=a, vix_t=b, stop=c, ma=d, tgt=e, nf_t=f) for a in (30, 35, 40, 45) for b in (20, 25, 30)
            for c in (0.2, 0.3, 0.4, None) for d in (10, 20, 50) for e in (0.8, 1.2, 1.6) for f in (0.0, None)]
    G = []
    for g in grid:
        r, ex, tr = run(PL, **g)
        a, b_ = stats(r, IS0, IS1), stats(r, OOS0)
        G.append(dict(**g, 학습CAGR=a[0], 학습MDD=a[1], 학습칼마=a[2], 검증CAGR=b_[0], 검증MDD=b_[1], 검증칼마=b_[2],
                      학습매매=tstat(tr, IS0, IS1)[0], 검증매매=tstat(tr, OOS0)[0]))
    G = pd.DataFrame(G)
    G.to_csv(f"{OUT}/grid.csv", index=False)
    print(f"  격자 {len(G)}개. 검증 QQQ를 수익·낙폭 둘 다 넘음 {int(((G['검증CAGR'] > qh_oos[0]) & (G['검증MDD'] > qh_oos[1])).sum())}개")
    img = G[(G.rsi_t == 40) & (G.vix_t == 25) & (G.stop == 0.3) & (G.ma == 20) & (G.tgt == 1.2) & (G.nf_t == 0.0)].iloc[0]
    rk = int(G["학습칼마"].rank(ascending=False)[img.name])
    print(f"  이미지 값: 학습 {img['학습CAGR']:.1%}/{img['학습MDD']:.1%} (학습 칼마 순위 {rk}/{len(G)})  검증 {img['검증CAGR']:.1%}/{img['검증MDD']:.1%}")
    print(f"  학습 칼마·검증 칼마 순위 상관 {G[['학습칼마', '검증칼마']].rank().corr().iloc[0, 1]:.2f}")
    cands = {}
    for lim in (-0.35, -0.45, -0.60):
        s_ = G[G["학습MDD"] >= lim]
        if len(s_):
            cands.setdefault(s_["학습CAGR"].idxmax(), []).append(f"학습 낙폭 {int(lim * 100)}% 안 CAGR 1등")
    cands.setdefault(G["학습칼마"].idxmax(), []).append("학습 칼마 1등")
    cands.setdefault(img.name, []).append("이미지 값")
    # 다른 시장
    other = {}
    for t in ["SPY", "IWM", "EWJ", "EWG"]:
        lev = synth3(D[t], irx)
        other[t] = (prep(D[t], lev, vix, nf, irx, D["SGOV"], nf_lag=True), hold_stats(D[t]["Close"], "2002-06-01"))
    C = []
    for k, why in cands.items():
        g = {kk: G.loc[k, kk] for kk in ("rsi_t", "vix_t", "stop", "ma", "tgt", "nf_t")}
        g = {kk: (None if (isinstance(v, float) and np.isnan(v)) else v) for kk, v in g.items()}
        g["ma"] = int(g["ma"])
        r, ex, tr = run(PL, **g)
        ok, det = 0, []
        for t, (Pt, hs) in other.items():
            rt, _, _ = run(Pt, **g)
            kc = stats(rt, "2002-06-01")[2]
            ok += kc > hs[2]
            det.append(f"{t} {kc:.2f}/{hs[2]:.2f}{'○' if kc > hs[2] else '×'}")
        p95 = rand_entries(PL, tr, OOS0, 7)
        row = G.loc[k]
        c2 = row["검증CAGR"] > qh_oos[0] and row["검증MDD"] > qh_oos[1]
        c4 = row["검증칼마"] > p95
        c1 = "이미지 값" not in why or len(why) > 1
        npass = int(c1) + int(c2) + int(ok >= 3) + int(c4)
        nm = (f"RSI≤{g['rsi_t']:.0f} VIX≥{g['vix_t']:.0f} NFCI" + ("≤0" if g['nf_t'] is not None else " 끔") + " 손절" + ("없음" if g['stop'] is None else "%.0f%%" % (g['stop'] * 100)) + f" {g['ma']}일선 목표{g['tgt']}")
        print(f"  [{npass}/4] {nm} ({' / '.join(why)})")
        print(f"      학습 {row['학습CAGR']:.1%}/{row['학습MDD']:.1%}  검증 {row['검증CAGR']:.1%}/{row['검증MDD']:.1%} 칼마 {row['검증칼마']:.2f} (무작위 95%선 {p95:.2f})  "
              f"검증 매매 {int(row['검증매매'])}번  다른시장 {ok}/4: {'; '.join(det)}")
        C.append(dict(설정=nm, 고른이유=" / ".join(why), 학습CAGR=row["학습CAGR"], 학습MDD=row["학습MDD"], 검증CAGR=row["검증CAGR"],
                      검증MDD=row["검증MDD"], 검증칼마=row["검증칼마"], 무작위95=p95, 다른시장=f"{ok}/4", 통과수=npass, 상세="; ".join(det),
                      검증매매=int(row["검증매매"])))
    pd.DataFrame(C).to_csv(f"{OUT}/candidates.csv", index=False)
    print("  (이미지 값은 2026년까지 보고 정한 값이라 기준 1은 따로 셈하지 않음: 학습 숫자로 골랐을 때 나오는지는 위 순위로 봄)")
    # 표본 크기
    n_, wr, _ = tstat(TR1, "2011-01-03")
    se = np.sqrt(wr * (1 - wr) / max(n_, 1))
    print(f"  표본: 2011~ 매매 {n_}번, 승률 {wr:.0%} (95% 범위 약 {max(0, wr - 1.96 * se):.0%}~{min(1, wr + 1.96 * se):.0%})")

    # 5. 지금 신호
    print("=== 5. 지금 신호 상태")
    c = D["SOXX"]["Close"]
    rs = rsi(c)
    print(f"  마지막 자료 {c.index[-1].date()}: SOXX {c.iloc[-1]:.2f}, RSI14 {rs.iloc[-1]:.1f} (≤40?), 20일선 {c.rolling(20).mean().iloc[-1]:.2f}, 200일선 {c.rolling(200).mean().iloc[-1]:.2f}")
    print(f"  VIX {vix.iloc[-1]:.2f} ({vix.index[-1].date()}) (≥25?)")
    print(f"  NFCI 최근: " + ", ".join(f"{d.date()} {v:.3f}" for d, v in nf.iloc[-4:].items()) + " (≤0?)")
    print("  최근 10일 RSI·VIX:")
    for d in rs.index[-10:]:
        print(f"    {d.date()} RSI {rs.loc[d]:.1f} VIX {vix.reindex([d]).iloc[0]:.1f}")
    lr = np.log(D["SOXL"]["Close"]).diff()
    vol = lr.rolling(20).std().iloc[-1] * np.sqrt(252)
    print(f"  SOXL 20일 변동성 {vol:.0%} -> 신호가 오면 비중 {np.clip(1.2 / vol, 0.3, 1.0):.0%}")
    # 지난 신호
    x = pd.DataFrame(dict(RSI=rs, VIX=vix.reindex(rs.index).ffill()))
    nfd = nf.copy()
    nfd.index = nfd.index + pd.Timedelta(days=5)
    x["NFCI"] = nfd.reindex(x.index.union(nfd.index)).sort_index().ffill().reindex(x.index)
    x["신호"] = (x.RSI <= 40) & (x.VIX >= 25) & (x.NFCI <= 0)
    last = x[x["신호"]].index
    print(f"  마지막으로 세 조건이 다 켜진 날: {last[-1].date() if len(last) else '없음'}")
    x.tail(30).to_csv(f"{OUT}/now.csv")
    # 곡선 저장
    r0, _, _ = run(P0)
    r1, e1, _ = run(P1)
    rc, _, _ = run(P1, idle="현금", wait="현금")
    pd.DataFrame({"재현": (1 + r0).cumprod(), "지연반영": (1 + r1).cumprod(), "현금만": (1 + rc).cumprod(), "SOXL비중": e1,
                  "SOXL": D["SOXL"]["Close"].reindex(P1["idx"]), "SOXX": D["SOXX"]["Close"].reindex(P1["idx"])}).to_csv(f"{OUT}/curves.csv")
    print("저장:", OUT)


if __name__ == "__main__":
    main()
