"""notop23: 추세선 겹침 매수는 그대로, '추세선 상단 매도'만 빼고 다른 방식으로 파는 라운드 (연구용 백테스트, 증권사 연결·실거래 없음).

사용자 선택(12-18): '상단 매도 빼고 시험'. trend16·17에서 손해가 상단선에서 판 뒤 긴 상승을 놓친 데서 나왔음.
사용자 조건: 주식만(QQQ, 2배는 QQQ 2배 합성), 쉬는 날은 현금(3개월 국채 금리). 채권·금 쓰지 않음.

매수(trend16과 같음): 지지 추세선, 50·100·200일선, 피보나치 38.2·50·61.8% 중 m개 이상이 종가 ±tol 안, 종가가 지지선×(1-tol) 위 (골든 필터 켜면 50일선>200일선일 때만).
매도(상단 도달 매도 없음). 아래 중 하나로 팜:
  하단선: 그날까지 확인된 꼭지점으로 다시 그은 지지 추세선×0.97 아래로 마감 (새 저점이 생기면 선이 따라 올라감)
  50일선: 50일선×0.98 아래 마감 / 200일선: 200일선×0.98 아래 마감
  고점 대비 -10% / -15% / -20% (매수 뒤 최고 종가 기준)
더하는 선택: 매수가 -8% 손절 켬/끔, 60일 지나면 정리 켬/끔, 판 뒤 다시 사기(겹침만 / 겹침 또는 50일선 위로 다시 올라섬 + 200일선 위)
기본 설정 96개(trend16과 같음) × 매도 6 × 손절 2 × 60일 2 × 다시 사기 2 = 4,608개

통과 기준(hunt12~trend17과 같음, 돌리기 전에 고정)
  1. 학습(2000~2014)만으로 고름: 학습 MDD -25/-30/-35% 안 학습 CAGR 1등, 학습 칼마 1등
  2. 검증(2015~) CAGR > QQQ 보유, MDD도 더 얕음
  3. SPY·IWM·EWJ·EWG 중 3곳 이상에서 2000~ 칼마 > 그 시장 보유
  4. 검증 칼마 > 같은 평균 비중·평균 보유 기간의 무작위 보유 300개의 95% 선
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trend16 as T  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_notop23")
os.makedirs(OUT, exist_ok=True)
T.FAKE = "--fake" in sys.argv
IS0, IS1, OOS0 = T.IS0, T.IS1, T.OOS0
EXITS = ["하단선", "50일선", "200일선", "고점-10%", "고점-15%", "고점-20%"]


def run3(c, tol, m, N, w, filt, ex, stop8, cap60, re50, log=False):
    T.W_NOW = w
    v = c.values.astype(float)
    n = len(v)
    sup = T.tl_lines(c, w)[0]
    cnt = T.conf_count(c, tol, N)
    m50, m200 = T.sma(c, 50).values, T.sma(c, 200).values
    gold = (m50 > m200) if filt else np.ones(n, bool)
    pos = np.zeros(n)
    on = False
    tr = []
    for i in range(n):
        if np.isnan(v[i]):
            continue
        if on:
            days += 1
            pk = max(pk, v[i])
            reason = None
            if stop8 and v[i] < ent * 0.92:
                reason = "매수가 -8%"
            elif ex == "하단선":
                if not np.isnan(sup[i]) and v[i] < sup[i] * 0.97:
                    reason = ex
            elif ex == "50일선":
                if not np.isnan(m50[i]) and v[i] < m50[i] * 0.98:
                    reason = ex
            elif ex == "200일선":
                if not np.isnan(m200[i]) and v[i] < m200[i] * 0.98:
                    reason = ex
            else:
                k = float(ex[3:-1]) / 100
                if v[i] < pk * (1 - k):
                    reason = ex
            if reason is None and cap60 and days >= 60:
                reason = "60일"
            if reason:
                on = False
                if log:
                    tr.append((i0, i, reason, how))
        else:
            ok_sup = np.isnan(sup[i]) or v[i] >= sup[i] * (1 - tol)
            buy = cnt[i] >= m and ok_sup and gold[i]
            how = "겹침"
            if not buy and re50 and i > 0 and not np.isnan(m200[i]) and v[i - 1] <= m50[i - 1] and v[i] > m50[i] and v[i] > m200[i] and gold[i]:
                buy, how = True, "50일선 재돌파"
            if buy:
                on, ent, pk, days, i0 = True, v[i], v[i], 0, i
        pos[i] = 1.0 if on else 0.0
    if on and log:
        tr.append((i0, None, "보유 중", how))
    return pos, tr


def name(cfg, ex, stop8, cap60, re50):
    tol, m, N, w, filt, L = cfg
    return (f"합류 ±{tol:.0%} {m}선 피보{N} 꼭지점{w}{' 골든필터' if filt else ''} ×{L:.1f} | 매도 {ex}"
            f"{' +손절8%' if stop8 else ''}{' +60일' if cap60 else ''}{' | 50일선 재돌파도 매수' if re50 else ''}")


def main():
    print(__doc__)
    C, rf = T.fetch()
    C = C.loc["1999-01-01":]
    rf = rf.reindex(C.index).ffill().fillna(0.0)
    R = C.pct_change(fill_method=None)
    q = C["QQQ"].dropna()
    q.name = "QQQ"
    rq, rfq = R["QQQ"].reindex(q.index), rf.reindex(q.index)
    hold = {t: T.stats(R[t].dropna(), "2000-01-03") for t in T.TICK}
    qh_is, qh_oos = T.stats(rq, IS0, IS1), T.stats(rq, OOS0)
    print(f"QQQ 보유: 학습 {qh_is[0]:.1%}/{qh_is[1]:.1%}  검증 {qh_oos[0]:.1%}/{qh_oos[1]:.1%} (칼마 {qh_oos[2]:.2f})")
    base = [(tol, m, N, w, filt, L) for tol in (0.01, 0.02) for m in (2, 3) for N in (63, 126, 252)
            for w in (5, 10) for filt in (False, True) for L in (1.0, 2.0)]
    # 비교: 상단 매도 있는 trend16 기본
    old = []
    for cfg in base:
        pos, _ = T.run(q, *cfg[:5], None)
        ret = T.sim(rq, rfq, pos, cfg[5])
        old.append(T.stats(ret, OOS0)[0])
    print(f"비교(상단 매도 있는 trend16 기본 96개): 검증 CAGR 중앙값 {np.median(old):.1%}, 최고 {np.max(old):.1%}")
    rows = []
    for cfg in base:
        for ex in EXITS:
            for stop8 in (True, False):
                for cap60 in (True, False):
                    for re50 in (False, True):
                        pos, _ = run3(q, *cfg[:5], ex, stop8, cap60, re50)
                        ret = T.sim(rq, rfq, pos, cfg[5])
                        a, b = T.stats(ret, IS0, IS1), T.stats(ret, OOS0)
                        rows.append(dict(설정=name(cfg, ex, stop8, cap60, re50), cfg=cfg, ex=ex, stop8=stop8, cap60=cap60, re50=re50,
                                         **{"학습 CAGR": a[0], "학습 MDD": a[1], "학습 칼마": a[2], "검증 CAGR": b[0], "검증 MDD": b[1],
                                            "검증 칼마": b[2], "보유 비중": pos[q.index >= OOS0].mean()}))
    A = pd.DataFrame(rows)
    A["검증 둘다넘음"] = (A["검증 CAGR"] > qh_oos[0]) & (A["검증 MDD"] > qh_oos[1])
    print(f"시험 설정 {len(A)}개. 검증 CAGR 중앙값 {A['검증 CAGR'].median():.1%}, 최고 {A['검증 CAGR'].max():.1%}, 보유 비중 중앙값 {A['보유 비중'].median():.0%}")
    print(f"  사후로 검증 QQQ 둘 다 넘음 {int(A['검증 둘다넘음'].sum())}개, 수익만 넘음 {int((A['검증 CAGR'] > qh_oos[0]).sum())}개")
    print(f"  학습 칼마·검증 칼마 순위 상관 {A[['학습 칼마', '검증 칼마']].rank().corr().iloc[0, 1]:.2f}")
    for col in ("ex", "stop8", "cap60", "re50"):
        g = A.groupby(col).agg(검증중앙=("검증 CAGR", "median"), 낙폭중앙=("검증 MDD", "median"), 비중=("보유 비중", "median"), 둘다=("검증 둘다넘음", "sum"))
        print(f"  {col}: " + " | ".join(f"{k}: {r.검증중앙:.1%}/{r.낙폭중앙:.1%} 보유 {r.비중:.0%} 둘다 {int(r.둘다)}" for k, r in g.iterrows()))
    g = A.groupby(A["cfg"].map(lambda x: x[5])).agg(검증중앙=("검증 CAGR", "median"), 낙폭중앙=("검증 MDD", "median"))
    print("  배수: " + " | ".join(f"×{k}: {r.검증중앙:.1%}/{r.낙폭중앙:.1%}" for k, r in g.iterrows()))
    if A["검증 둘다넘음"].any():
        print("  사후로 둘 다 넘은 것(검증 칼마 위 5):")
        for _, r in A[A["검증 둘다넘음"]].sort_values("검증 칼마", ascending=False).head(5).iterrows():
            print(f"    {r['설정']}: 학습 {r['학습 CAGR']:.1%}/{r['학습 MDD']:.1%} 검증 {r['검증 CAGR']:.1%}/{r['검증 MDD']:.1%}")

    def other(r):
        ok, det = 0, []
        for t in ["SPY", "IWM", "EWJ", "EWG"]:
            c = C[t].dropna()
            c.name = t
            pos, _ = run3(c, *r["cfg"][:5], r["ex"], r["stop8"], r["cap60"], r["re50"])
            k = T.stats(T.sim(R[t].reindex(c.index), rf.reindex(c.index), pos, r["cfg"][5]), "2000-01-03")[2]
            ok += k > hold[t][2]
            det.append(f"{t} {k:.2f}/{hold[t][2]:.2f}{'○' if k > hold[t][2] else '×'}")
        return ok, "; ".join(det)

    cands = {}
    for lim in (-0.25, -0.30, -0.35):
        s = A[A["학습 MDD"] >= lim]
        if len(s):
            cands.setdefault(s["학습 CAGR"].idxmax(), []).append(f"학습 낙폭 {int(lim*100)}% 안 CAGR 1등")
    cands.setdefault(A["학습 칼마"].idxmax(), []).append("학습 칼마 1등")
    out = []
    print("=== 후보 판정 (학습 숫자로만 고름)")
    for k, why in cands.items():
        r = A.loc[k]
        o, det = other(r)
        pos, tr = run3(q, *r["cfg"][:5], r["ex"], r["stop8"], r["cap60"], r["re50"], log=True)
        hs = [b - a for a, b, _, _ in tr if b is not None]
        p95 = T.rand_hold(rq, rfq, r["보유 비중"], float(np.mean(hs)) if hs else 20, 7)
        c2, c3, c4 = bool(r["검증 둘다넘음"]), o >= 3, r["검증 칼마"] > p95
        npass = 1 + int(c2) + int(c3) + int(c4)
        to = [x for x in tr if q.index[x[0]] >= pd.Timestamp(OOS0)]
        rets = [q.values[min(b + 1, len(q) - 1)] / q.values[min(a + 1, len(q) - 1)] - 1 for a, b, _, _ in to if b is not None]
        print(f"  [{npass}/4] {r['설정']} ({' / '.join(why)})  기준 ○{'○' if c2 else '×'}{'○' if c3 else '×'}{'○' if c4 else '×'}")
        print(f"      학습 {r['학습 CAGR']:.1%}/{r['학습 MDD']:.1%}  검증 {r['검증 CAGR']:.1%}/{r['검증 MDD']:.1%} 칼마 {r['검증 칼마']:.2f} (무작위 95%선 {p95:.2f})  "
              f"보유 {r['보유 비중']:.0%}  검증 매매 {len(to)}번 승률 {np.mean([x > 0 for x in rets]) if rets else np.nan:.0%} 평균 보유 {np.mean(hs) if hs else 0:.0f}일  다른시장 {o}/4: {det}")
        last = tr[-1] if tr else None
        if last:
            print(f"      지금: {'보유 중' if last[1] is None else '쉬는 중'} (마지막 매수 판단 {q.index[last[0]].date()}, {last[3]}"
                  + (f", 마지막 매도 판단 {q.index[last[1]].date()} {last[2]})" if last[1] is not None else ")"))
        out.append(dict(설정=r["설정"], 고른이유=" / ".join(why), **{c_: r[c_] for c_ in ["학습 CAGR", "학습 MDD", "검증 CAGR", "검증 MDD", "검증 칼마", "보유 비중"]},
                        무작위95=p95, 다른시장=f"{o}/4", 통과수=npass, 상세=det, 검증매매=len(to)))
        pd.DataFrame({"전략": (1 + T.sim(rq, rfq, pos, r["cfg"][5])).cumprod(), "보유": pos, "QQQ": q}).to_csv(f"{OUT}/curve_{len(out)}.csv")
    pd.DataFrame(out).to_csv(f"{OUT}/candidates.csv", index=False)
    A.drop(columns=["cfg"]).to_csv(f"{OUT}/all.csv", index=False)
    print(">>> 통과 있음." if any(o_["통과수"] == 4 for o_ in out) else ">>> 통과 없음.")
    print(f"마지막 자료일 {q.index[-1].date()}")
    print("저장:", OUT)


if __name__ == "__main__":
    main()
