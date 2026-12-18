"""soxlswing22b: SOXL SWING v4 규칙을 1배(SOXX)·QQQ·TQQQ에 걸었을 때 같은 네 기준 (연구용, 증권사 연결 없음, 남는 돈 현금 0%).
첫 판에서 SOXX 1배 판이 2015~ 수익·낙폭 둘 다 QQQ를 넘어서 따로 확인. 매매 대상만 바꾸고 신호(QQQ 주봉 RSI)·추세(SOX 40주선)는 그대로.
SOXX 상장(2001.7) 전은 SOX 지수, TQQQ 상장(2010.2) 전은 QQQ 일간 3배 합성으로 채움.
"""
import sys
import numpy as np
import pandas as pd
import soxlswing22 as S

OUT = S.OUT


def four(name, P, other_fn, qh_oos, D, irx):
    grid = [dict(b14=a, b28=b, s14=c, steps=d, ma=e, band=f, up0=g, dmul=h)
            for a in (40, 45, 50) for b in (50, None) for c in (70, 75, 80) for d in (1, 5) for e in (30, 40, 50)
            for f in (0.0, 0.02) for g in (0.0, 0.2) for h in (0.0, 0.4, 1.0)]
    G = []
    for g in grid:
        e, _, nr = S.simulate(P, S.weekly_targets(P, **g)[0])
        a, b = S.stats_eq(e, S.IS0, S.IS1), S.stats_eq(e, S.OOS0)
        G.append(dict(**g, 학습CAGR=a[0], 학습MDD=a[1], 학습칼마=a[2], 검증CAGR=b[0], 검증MDD=b[1], 검증칼마=b[2]))
    G = pd.DataFrame(G)
    G.to_csv(f"{OUT}/grid_{name}.csv", index=False)
    beat = (G.검증CAGR > qh_oos[0]) & (G.검증MDD > qh_oos[1])
    print(f"  [{name}] 격자 {len(G)}개, 검증 QQQ 둘 다 넘음(사후) {int(beat.sum())}개 ({beat.mean():.0%}), 순위 상관 {G[['학습칼마', '검증칼마']].rank().corr().iloc[0, 1]:.2f}")
    print(f"      검증 CAGR 중앙값 {G.검증CAGR.median():.1%}, 낙폭 중앙값 {G.검증MDD.median():.1%}")
    cands = {}
    cands.setdefault(G.학습칼마.idxmax(), []).append("학습 칼마 1등")
    s_ = G[G.학습MDD >= -0.35]
    if len(s_):
        cands.setdefault(s_.학습CAGR.idxmax(), []).append("학습 낙폭 -35% 안 CAGR 1등")
    im = G[(G.b14 == 45) & (G.b28 == 50) & (G.s14 == 75) & (G.steps == 5) & (G.ma == 40) & (G.band == 0.02) & (G.up0 == 0.2) & (G.dmul == 0.4)]
    cands.setdefault(im.index[0], []).append("이미지 값")
    print(f"      이미지 값 학습 칼마 순위 {int(G.학습칼마.rank(ascending=False)[im.index[0]])}/{len(G)}")
    rows = []
    for k, why in cands.items():
        g = {kk: G.loc[k, kk] for kk in ("b14", "b28", "s14", "steps", "ma", "band", "up0", "dmul")}
        g = {kk: (None if (isinstance(v, float) and np.isnan(v)) else v) for kk, v in g.items()}
        g["steps"], g["ma"] = int(g["steps"]), int(g["ma"])
        row = G.loc[k]
        ok, det = 0, []
        for t, (Pt, hs) in other_fn().items():
            et, _, _ = S.simulate(Pt, S.weekly_targets(Pt, **g)[0])
            kc = S.stats_eq(et, "2002-06-01")[2]
            ok += kc > hs[2]
            det.append(f"{t} {kc:.2f}/{hs[2]:.2f}{'○' if kc > hs[2] else '×'}")
        p95, nb, ns = S.rand_p95(P, g, S.OOS0)
        c1 = why != ["이미지 값"]
        c2 = row.검증CAGR > qh_oos[0] and row.검증MDD > qh_oos[1]
        c3, c4 = ok >= 3, row.검증칼마 > p95
        npass = int(c1) + int(c2) + int(c3) + int(c4)
        nm = f"RSI14≤{g['b14']} RSI28" + (f"≤{g['b28']:.0f}" if g['b28'] is not None else " 끔") + f" 매도≥{g['s14']} {g['steps']}주 {g['ma']}주선 ±{g['band']:.0%} 상승바닥{g['up0']:.0%} 하락{g['dmul']:.0%}"
        print(f"    [{npass}/4] {nm} ({' / '.join(why)})  기준 {'○' if c1 else '×'}{'○' if c2 else '×'}{'○' if c3 else '×'}{'○' if c4 else '×'}")
        print(f"        학습 {row.학습CAGR:.1%}/{row.학습MDD:.1%}  검증 {row.검증CAGR:.1%}/{row.검증MDD:.1%} 칼마 {row.검증칼마:.2f} (무작위 95%선 {p95:.2f})  다른시장 {ok}/4: {'; '.join(det)}")
        rows.append(dict(판=name, 설정=nm, 고른이유=" / ".join(why), 학습CAGR=row.학습CAGR, 학습MDD=row.학습MDD, 검증CAGR=row.검증CAGR,
                         검증MDD=row.검증MDD, 검증칼마=row.검증칼마, 무작위95=p95, 다른시장=f"{ok}/4", 통과수=npass))
    return rows


def main():
    print(__doc__)
    D, irx = S.fetch()
    q, sox = D["QQQ"]["Close"], D["^SOX"]["Close"]
    qh_is, qh_oos = S.hold(q, S.IS0, S.IS1), S.hold(q, S.OOS0)
    print(f"  QQQ 보유: 학습 {qh_is[0]:.1%}/{qh_is[1]:.1%}, 검증 {qh_oos[0]:.1%}/{qh_oos[1]:.1%} 칼마 {qh_oos[2]:.2f}")
    soxx = S.splice(D["SOXX"], D["^SOX"])
    tqqq = S.splice(D["TQQQ"], S.synth3(D["QQQ"], irx))
    img = dict(b14=45, b28=50, s14=75, steps=5, ma=40, band=0.02, up0=0.2, dmul=0.4)
    curves = {}
    rows = []
    print("=== 이미지 값 그대로, 매매 대상만 바꿈")
    for name, trd, lev in [("SOXX 1배", sox, soxx), ("QQQ 1배", sox, D["QQQ"]), ("TQQQ", sox, tqqq), ("TQQQ 추세 QQQ", q, tqqq)]:
        P = S.Prep(q, trd, lev, start="1999-03-10")
        e, x, _ = S.simulate(P, S.weekly_targets(P, **img)[0])
        curves[name] = e
        a, b, c = S.stats_eq(e, S.IS0, S.IS1), S.stats_eq(e, S.OOS0), S.stats_eq(e, "2000-01-01")
        h = S.hold(lev["Close"], S.OOS0)
        hi = S.hold(lev["Close"], S.IS0, S.IS1)
        print(f"  {name}: 학습 {a[0]:.1%}/{a[1]:.1%}, 검증 {b[0]:.1%}/{b[1]:.1%} 칼마 {b[2]:.2f}, 전체 {c[0]:.1%}/{c[1]:.1%}, 평균 비중 {x.mean():.0%} | 그 대상 보유 학습 {hi[0]:.1%}/{hi[1]:.1%} 검증 {h[0]:.1%}/{h[1]:.1%}")
        for nm, a_, b_ in [("2000~2002", "2000-01-01", "2002-12-31"), ("2008", "2007-10-01", "2009-03-31"), ("2022", "2021-12-01", "2022-12-31")]:
            s = S.stats_eq(e, a_, b_)
            print(f"      {nm}: {s[3] - 1:+.0%} (낙폭 {s[1]:.0%})")
    pd.DataFrame(curves).to_csv(f"{OUT}/curve_variants.csv")

    print("=== 네 기준 (같은 격자 1,296개)")

    def oth1():
        o = {}
        for t in ["SPY", "IWM", "EWJ", "EWG"]:
            o[t] = (S.Prep(D[t]["Close"], D[t]["Close"], D[t], start="2000-06-01"), S.hold(D[t]["Close"], "2002-06-01"))
        return o

    def oth3():
        o = {}
        for t in ["SPY", "IWM", "EWJ", "EWG"]:
            o[t] = (S.Prep(D[t]["Close"], D[t]["Close"], S.synth3(D[t], irx), start="2000-06-01"), S.hold(D[t]["Close"], "2002-06-01"))
        return o
    for name, trd, lev, of in [("SOXX 1배", sox, soxx, oth1), ("TQQQ", sox, tqqq, oth3)]:
        P = S.Prep(q, trd, lev, start="1999-03-10")
        rows += four(name, P, of, qh_oos, D, irx)
    pd.DataFrame(rows).to_csv(f"{OUT}/candidates_variants.csv", index=False)
    print("저장:", OUT)


if __name__ == "__main__":
    main()
