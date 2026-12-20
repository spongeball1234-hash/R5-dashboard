"""ind7_26: X @JasonL_Capital '가장 좋은 매매 지표 7가지' 검증 (연구용 백테스트, 증권사 연결·실거래 없음).

A. 글의 숫자 재현 (SPY 일봉 1993~, Yahoo, 수정 안 한 종가와 거래량; '한 달 뒤' = 21거래일 뒤 종가)
B. 글의 '200일선 위에서만 눌림 매수' 생각을 규칙으로 만들어 같은 네 기준으로 판정 (QQQ, 1·2·3배 합성, 쉬는 날 현금)
   신호 5: 21EMA 눌림(10일 연속 위 뒤 첫 아래 마감) / 21EMA 눌림(5일) / RSI14 30 아래로 / RSI14 40 아래로 / 볼린저 하단 아래 마감
   필터 3: 없음 / 200일선 위 / 오르는 200일선 위(200일선이 20일 전보다 높음)
   매도 5: 21일 보유 / 42일 보유 / RSI14 70 도달 / 200일선 -2% 아래 마감 / 21EMA 위 마감
   배수 3: 1배 / 2배 / 3배  -> 225개
   네 기준: ① 2000~2014 숫자로만 고름 ② 2015~ 수익·낙폭 모두 QQQ 보유보다 나음 ③ SPY·IWM·EWJ·EWG 4곳 중 3곳 이상 칼마 > 보유 ④ 무작위 보유 300개 95% 선보다 칼마 높음
C. 12월 18일 마감 기준 각 지표 상태
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trend16 as T  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_ind7_26")
os.makedirs(OUT, exist_ok=True)
T.FAKE = FAKE = "--fake" in sys.argv
IS0, IS1, OOS0 = T.IS0, T.IS1, T.OOS0
H = 21


def spy_raw():
    if FAKE:
        idx = pd.bdate_range("1993-01-29", "2026-12-18")
        rng = np.random.default_rng(9)
        c = 44 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, len(idx))))
        h, l = c * (1 + abs(rng.normal(0, 0.005, len(idx)))), c * (1 - abs(rng.normal(0, 0.005, len(idx))))
        return pd.DataFrame({"High": h, "Low": l, "Close": c, "Volume": np.exp(rng.normal(17, 0.4, len(idx)))}, idx)
    import yfinance as yf
    d = yf.download("SPY", start="1993-01-01", auto_adjust=False, progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    return d[["High", "Low", "Close", "Volume"]].dropna()


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def ind(c):
    e21 = c.ewm(span=21, adjust=False).mean()
    s200 = c.rolling(200).mean()
    r = rsi(c)
    m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig = m.ewm(span=9, adjust=False).mean()
    mid, sd = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    return dict(e21=e21, s200=s200, rsi=r, macd=m, sig=sig, up=mid + 2 * sd, lo=mid - 2 * sd, rising=s200 > s200.shift(20))


def dip(c, e21, k):
    above = c > e21
    run = above.astype(int).groupby((~above).cumsum()).cumsum()
    return (~above) & (run.shift(1) >= k)


def part_a(d):
    c = d["Close"]
    I = ind(c)
    fwd = c.shift(-H) / c - 1
    up = fwd > 0
    ok = fwd.notna() & I["s200"].notna()
    rows = []

    def add(item, claim, mine, n=""):
        rows.append(dict(항목=item, 주장=claim, 재현=mine, 횟수=n))

    below = (c < I["s200"])[I["s200"].notna()]
    add("200일선 아래 있던 날 비율", "23%", f"{below.mean():.0%}")
    dr = c.pct_change()
    w = dr[I["s200"].notna()]
    worst = w[w <= w.quantile(0.01)]
    add("최악 1% 날 중 200일선 아래(전날 기준)", "72%", f"{(c.shift(1) < I['s200'].shift(1))[worst.index].mean():.0%}", len(worst))
    a, b = fwd[ok & (c >= I["s200"])], fwd[ok & (c < I["s200"])]
    add("한 달 뒤 평균 움직임(절댓값) 위/아래", "3.0% / 5.3%", f"{a.abs().mean():.1%} / {b.abs().mean():.1%}")
    cr = ((c > I["s200"]) != (c.shift(1) > I["s200"].shift(1))) & I["s200"].shift(1).notna()
    add("2025년 3월 200일선 교차 횟수", "3번", f"{int(cr.loc['2025-03'].sum())}번")
    for k in (10,):
        ev = dip(c, I["e21"], k) & ok
        e_up = ev & (c > I["s200"]) & I["rising"]
        e_dn = ev & (c < I["s200"])
        add("21EMA 눌림 뒤 한 달 상승: 오르는 200일선 위", "71%", f"{up[e_up].mean():.0%}", int(e_up.sum()))
        add("21EMA 눌림 뒤 한 달 상승: 200일선 아래", "40% (20번)", f"{up[e_dn].mean():.0%}", int(e_dn.sum()))
        add("21EMA 눌림 전체 횟수", "142번", f"{int(ev.sum())}번")
    add("아무 날 한 달 상승", "65%", f"{up[ok].mean():.0%}", int(ok.sum()))
    r = I["rsi"]
    ob = (r > 70) & (r.shift(1) <= 70) & ok
    os_ = (r < 30) & (r.shift(1) >= 30) & ok
    os2 = os_ & (c > I["s200"])
    add("RSI 70 상향 돌파 뒤 한 달 상승", "69% (197번)", f"{up[ob].mean():.0%}", int(ob.sum()))
    add("RSI 30 하향 돌파 뒤 한 달 상승", "68% (62번)", f"{up[os_].mean():.0%}", int(os_.sum()))
    add("RSI 30 아래 + 200일선 위", "76% (17번)", f"{up[os2].mean():.0%}", int(os2.sum()))
    bx = (I["macd"] > I["sig"]) & (I["macd"].shift(1) <= I["sig"].shift(1)) & ok
    sx = (I["macd"] < I["sig"]) & (I["macd"].shift(1) >= I["sig"].shift(1)) & ok
    add("MACD 골든크로스 뒤 한 달 상승", "64% (346번)", f"{up[bx].mean():.0%}", int(bx.sum()))
    add("MACD 데드크로스 뒤 한 달 상승", "63% (346번)", f"{up[sx].mean():.0%}", int(sx.sum()))
    bu = (c > I["up"]) & (c.shift(1) <= I["up"].shift(1)) & ok
    bl = (c < I["lo"]) & (c.shift(1) >= I["lo"].shift(1)) & ok
    add("볼린저 상단 위 마감(처음) 뒤 한 달 상승", "64% (258번)", f"{up[bu].mean():.0%}", int(bu.sum()))
    add("볼린저 하단 아래 마감(처음) 뒤 한 달 상승", "70% (250번)", f"{up[bl].mean():.0%}", int(bl.sum()))
    bud, bld = (c > I["up"]) & ok, (c < I["lo"]) & ok
    add("  (참고) 상단 위 모든 날 / 하단 아래 모든 날", "", f"{up[bud].mean():.0%} / {up[bld].mean():.0%}", f"{int(bud.sum())} / {int(bld.sum())}")
    # 피보나치
    try:
        lo_d, hi_d = pd.Timestamp("2026-03-30"), pd.Timestamp("2026-10-06")
        lo, hi = d["Low"].loc[lo_d], d["High"].loc[hi_d]
        lo_c = d["Low"].loc["2026-02-01":"2026-05-01"]
        hi_c = d["High"].loc["2026-08-01":"2026-11-01"]
        f618 = hi - (hi - lo) * 0.618
        n20 = d["Low"].loc["2026-11-20"] if pd.Timestamp("2026-11-20") in d.index else np.nan
        add("3월 30일 저점 / 10월 6일 고점", "629.28 / 781.62", f"{lo:.2f} / {hi:.2f} (구간 최저 {lo_c.min():.2f} {lo_c.idxmin().date()}, 최고 {hi_c.max():.2f} {hi_c.idxmax().date()})")
        add("61.8% 되돌림 값 / 11월 20일 저점", "687.47 / 686.75", f"{f618:.2f} / {n20:.2f}")
        tp = (d["High"] + d["Low"] + d["Close"]) / 3
        av = {}
        for nm, a0 in (("10월 6일 고점", hi_d), ("3월 30일 저점", lo_d)):
            x = d.loc[a0:"2026-12-18"]
            t_ = tp.loc[a0:"2026-12-18"]
            av[nm] = float((t_ * x["Volume"]).sum() / x["Volume"].sum())
        add("앵커드 VWAP 10/6 고점 / 3/30 저점", "737.71 / 736.43", f"{av['10월 6일 고점']:.2f} / {av['3월 30일 저점']:.2f}")
        add("12월 18일 SPY 종가", "727.39", f"{c.loc['2026-12-18']:.2f}" if pd.Timestamp("2026-12-18") in c.index else "자료 없음")
    except Exception as e:  # noqa: BLE001
        add("피보나치·VWAP", "", f"계산 못 함: {e}")
    A = pd.DataFrame(rows)
    A.to_csv(f"{OUT}/claims.csv", index=False)
    print("=== A. 글의 숫자 재현 (SPY, 한 달 = 21거래일)")
    for _, r_ in A.iterrows():
        print(f"  {r_['항목']}: 주장 {r_['주장']} | 재현 {r_['재현']} {('(' + str(r_['횟수']) + ')') if r_['횟수'] != '' else ''}")
    # C. 지금 상태
    dt = pd.Timestamp("2026-12-18") if pd.Timestamp("2026-12-18") in c.index else c.index[-1]
    i = c.index.get_loc(dt)
    print(f"=== C. 지금 상태 ({dt.date()} 마감, SPY {c.iloc[i]:.2f})")
    print(f"  200일선 {I['s200'].iloc[i]:.2f} ({c.iloc[i] / I['s200'].iloc[i] - 1:+.1%}), 200일선 20일 전보다 {'오름' if I['rising'].iloc[i] else '내림'}")
    ab = (c > I["e21"]).iloc[:i + 1]
    print(f"  21EMA {I['e21'].iloc[i]:.2f} ({c.iloc[i] / I['e21'].iloc[i] - 1:+.1%}), 위 연속 {int(ab[::-1].cumprod().sum())}일")
    print(f"  RSI14 {I['rsi'].iloc[i]:.1f}")
    print(f"  MACD {I['macd'].iloc[i]:.2f} 신호선 {I['sig'].iloc[i]:.2f} (히스토그램 {I['macd'].iloc[i] - I['sig'].iloc[i]:+.2f}, 마지막 교차 {cr_last(I, i, c)})")
    print(f"  볼린저 상단 {I['up'].iloc[i]:.2f} 하단 {I['lo'].iloc[i]:.2f}")
    print(f"  마지막 자료일 {c.index[-1].date()} 종가 {c.iloc[-1]:.2f}")


def cr_last(I, i, c):
    x = (I["macd"] > I["sig"]).iloc[:i + 1]
    ch = x != x.shift(1)
    j = ch[ch].index[-1]
    return f"{j.date()} {'골든' if x.loc[j] else '데드'}"


SIGS = ["21EMA 눌림10", "21EMA 눌림5", "RSI 30 아래로", "RSI 40 아래로", "볼린저 하단 아래"]
FILT = ["없음", "200일선 위", "오르는 200일선 위"]
EXITS = ["21일 보유", "42일 보유", "RSI 70 도달", "200일선 -2% 이탈", "21EMA 위 마감"]


def run(c, sg, fl, ex, log=False):
    I = ind(c)
    r = I["rsi"]
    if sg == "21EMA 눌림10":
        s = dip(c, I["e21"], 10)
    elif sg == "21EMA 눌림5":
        s = dip(c, I["e21"], 5)
    elif sg == "RSI 30 아래로":
        s = (r < 30) & (r.shift(1) >= 30)
    elif sg == "RSI 40 아래로":
        s = (r < 40) & (r.shift(1) >= 40)
    else:
        s = (c < I["lo"]) & (c.shift(1) >= I["lo"].shift(1))
    if fl == "200일선 위":
        s &= c > I["s200"]
    elif fl == "오르는 200일선 위":
        s &= (c > I["s200"]) & I["rising"]
    s, v = s.values, c.values
    rv, ev, sv = r.values, I["e21"].values, I["s200"].values
    pos = np.zeros(len(v))
    on, tr = False, []
    for i in range(len(v)):
        if on:
            dd = i - i0
            out = ((ex == "21일 보유" and dd >= 21) or (ex == "42일 보유" and dd >= 42) or (ex == "RSI 70 도달" and rv[i] >= 70)
                   or (ex == "200일선 -2% 이탈" and not np.isnan(sv[i]) and v[i] < sv[i] * 0.98) or (ex == "21EMA 위 마감" and v[i] > ev[i])
                   or dd >= 252)
            if out:
                on = False
                tr.append((i0, i))
        elif s[i]:
            on, i0 = True, i
        pos[i] = 1.0 if on else 0.0
    if on:
        tr.append((i0, None))
    return pos, tr


def part_b():
    C, rf = T.fetch()
    C = C.loc["1999-01-01":]
    rf = rf.reindex(C.index).ffill().fillna(0.0)
    R = C.pct_change(fill_method=None)
    q = C["QQQ"].dropna()
    rq, rfq = R["QQQ"].reindex(q.index), rf.reindex(q.index)
    hold = {t: T.stats(R[t].dropna(), "2000-01-03") for t in T.TICK}
    qi, qo = T.stats(rq, IS0, IS1), T.stats(rq, OOS0)
    print(f"=== B. 규칙 판정. QQQ 보유: 학습 {qi[0]:.1%}/{qi[1]:.1%}  검증 {qo[0]:.1%}/{qo[1]:.1%} 칼마 {qo[2]:.2f}")
    rows = []
    for sg in SIGS:
        for fl in FILT:
            for ex in EXITS:
                pos, tr = run(q, sg, fl, ex)
                for L in (1.0, 2.0, 3.0):
                    ret = T.sim(rq, rfq, pos, L)
                    a, b = T.stats(ret, IS0, IS1), T.stats(ret, OOS0)
                    rows.append(dict(설정=f"{sg} | {fl} | {ex} | ×{L:.0f}", sg=sg, fl=fl, ex=ex, L=L, **{
                        "학습 CAGR": a[0], "학습 MDD": a[1], "학습 칼마": a[2], "검증 CAGR": b[0], "검증 MDD": b[1], "검증 칼마": b[2],
                        "보유 비중": pos[q.index >= OOS0].mean(), "매매": len(tr)}))
    A = pd.DataFrame(rows)
    A["둘다"] = (A["검증 CAGR"] > qo[0]) & (A["검증 MDD"] > qo[1])
    print(f"  {len(A)}개. 검증 CAGR 중앙값 {A['검증 CAGR'].median():.1%}, 최고 {A['검증 CAGR'].max():.1%}, 보유 비중 중앙값 {A['보유 비중'].median():.0%}")
    print(f"  사후로 QQQ 둘 다 넘음 {int(A['둘다'].sum())}개, 수익만 넘음 {int((A['검증 CAGR'] > qo[0]).sum())}개, 학습·검증 칼마 순위 상관 {A[['학습 칼마', '검증 칼마']].rank().corr().iloc[0, 1]:.2f}")
    for col in ("sg", "fl", "ex", "L"):
        g = A.groupby(col).agg(c=("검증 CAGR", "median"), d=("검증 MDD", "median"), e=("보유 비중", "median"), s=("둘다", "sum"))
        print(f"  {col}: " + " | ".join(f"{k}: {r.c:.1%}/{r.d:.1%} 보유 {r.e:.0%} 둘다 {int(r.s)}" for k, r in g.iterrows()))
    if A["둘다"].any():
        for _, r in A[A["둘다"]].sort_values("검증 칼마", ascending=False).head(5).iterrows():
            print(f"    사후: {r['설정']}: 학습 {r['학습 CAGR']:.1%}/{r['학습 MDD']:.1%} 검증 {r['검증 CAGR']:.1%}/{r['검증 MDD']:.1%}")
    cands = {}
    for lim in (-0.25, -0.30, -0.35):
        s = A[(A["학습 MDD"] >= lim) & (A["매매"] >= 15)]
        if len(s):
            cands.setdefault(s["학습 CAGR"].idxmax(), []).append(f"학습 낙폭 {int(lim*100)}% 안 CAGR 1등")
    cands.setdefault(A[A["매매"] >= 15]["학습 칼마"].idxmax(), []).append("학습 칼마 1등")
    out = []
    for k, why in cands.items():
        r = A.loc[k]
        ok, det = 0, []
        for t in ["SPY", "IWM", "EWJ", "EWG"]:
            c = C[t].dropna()
            p_, _ = run(c, r["sg"], r["fl"], r["ex"])
            kk = T.stats(T.sim(R[t].reindex(c.index), rf.reindex(c.index), p_, r["L"]), "2000-01-03")[2]
            ok += kk > hold[t][2]
            det.append(f"{t} {kk:.2f}/{hold[t][2]:.2f}{'○' if kk > hold[t][2] else '×'}")
        pos, tr = run(q, r["sg"], r["fl"], r["ex"])
        hs = [b - a for a, b in tr if b is not None]
        p95 = T.rand_hold(rq, rfq, max(r["보유 비중"], 0.01), float(np.mean(hs)) if hs else 20, 7)
        c2, c3, c4 = bool(r["둘다"]), ok >= 3, r["검증 칼마"] > p95
        npass = 1 + c2 + c3 + c4
        to = [(a, b) for a, b in tr if q.index[a] >= pd.Timestamp(OOS0) and b is not None]
        wr = np.mean([q.values[b] > q.values[a] for a, b in to]) if to else np.nan
        print(f"  [{npass}/4] {r['설정']} ({' / '.join(why)}) 기준 ○{'○' if c2 else '×'}{'○' if c3 else '×'}{'○' if c4 else '×'}")
        print(f"      학습 {r['학습 CAGR']:.1%}/{r['학습 MDD']:.1%}  검증 {r['검증 CAGR']:.1%}/{r['검증 MDD']:.1%} 칼마 {r['검증 칼마']:.2f} (무작위 95%선 {p95:.2f}) 보유 {r['보유 비중']:.0%} 검증 매매 {len(to)}번 승률 {wr:.0%}  다른시장 {ok}/4: {'; '.join(det)}")
        last = tr[-1] if tr else None
        if last:
            print(f"      지금: {'보유 중' if last[1] is None else '쉬는 중'} (마지막 매수 {q.index[last[0]].date()}" + (f", 매도 {q.index[last[1]].date()})" if last[1] is not None else ")"))
        out.append(dict(설정=r["설정"], 고른이유=" / ".join(why), 통과수=npass, **{x: r[x] for x in ["학습 CAGR", "학습 MDD", "검증 CAGR", "검증 MDD", "검증 칼마", "보유 비중"]}, 무작위95=p95, 다른시장=f"{ok}/4"))
        pd.DataFrame({"전략": (1 + T.sim(rq, rfq, pos, r["L"])).cumprod(), "보유": pos, "QQQ": q}).to_csv(f"{OUT}/curve_{len(out)}.csv")
    pd.DataFrame(out).to_csv(f"{OUT}/candidates.csv", index=False)
    A.to_csv(f"{OUT}/all.csv", index=False)
    print(">>> 통과 있음." if any(o["통과수"] == 4 for o in out) else ">>> 통과 없음.")


def main():
    print(__doc__)
    d = spy_raw()
    print(f"  SPY {d.index[0].date()} ~ {d.index[-1].date()}, {len(d)}일")
    part_a(d)
    part_b()


if __name__ == "__main__":
    main()
