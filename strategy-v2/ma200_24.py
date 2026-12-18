"""ma200_24: 추세선 겹침 매수 + 200일선 이탈 매도판 다듬기 (연구용 백테스트, 증권사 연결·실거래 없음).

사용자 선택(12-18): '200일선판 다듬기'. 23장에서 200일선 이탈 매도가 수익·낙폭 균형이 가장 좋았음(중앙값 13.9%/-32.0%).
사용자 조건: 주식만(QQQ, 2배는 QQQ 2배 합성), 쉬는 날은 현금(3개월 국채 금리). 채권·금 쓰지 않음.

매수: trend16 겹침 매수(그대로) 또는 아래 재매수 규칙 중 하나(쉬는 동안 언제든)
  없음 / 200일선 위로 다시 올라섬(종가 > 200일선) / 50일선 재돌파(200일선 위) / 20일선 재돌파(200일선 위)
  / 60일 신고가(200일선 위) / 골든크로스(50일선이 200일선 위로)
매도: 종가 < 200일선 × 폭(1.00 / 0.98 / 0.95)이 확인일(1일 / 3일 연속) 이어지면. 상단 매도 없음, 손절 없음.
더하는 선택: 60일 지나면 정리 켬/끔 (켜면 다시 사는 규칙이 더 중요해짐)
기본 설정 96개(trend16과 같음) × 폭 3 × 확인일 2 × 재매수 6 × 60일 2 = 6,912개

통과 기준(앞 장들과 같음, 돌리기 전에 고정)
  1. 학습(2000~2014)만으로 고름: 학습 MDD -25/-30/-35% 안 학습 CAGR 1등, 학습 칼마 1등
  2. 검증(2015~) CAGR > QQQ 보유, MDD도 더 얕음
  3. SPY·IWM·EWJ·EWG 중 3곳 이상에서 2000~ 칼마 > 그 시장 보유
  4. 검증 칼마 > 같은 평균 비중·평균 보유 기간의 무작위 보유 300개의 95% 선
참고: 겹침 매수 없이 '200일선 위면 보유'만 하는 판도 같이 찍어 둠(비교용, 판정 대상 아님).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trend16 as T  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_ma200_24")
os.makedirs(OUT, exist_ok=True)
T.FAKE = "--fake" in sys.argv
IS0, IS1, OOS0 = T.IS0, T.IS1, T.OOS0
REB = ["없음", "200일선 재돌파", "50일선 재돌파", "20일선 재돌파", "60일 신고가", "골든크로스"]


def run4(c, tol, m, N, w, filt, band, conf, reb, cap60, log=False):
    T.W_NOW = w
    v = c.values.astype(float)
    n = len(v)
    sup = T.tl_lines(c, w)[0]
    cnt = T.conf_count(c, tol, N)
    m20, m50, m200 = T.sma(c, 20).values, T.sma(c, 50).values, T.sma(c, 200).values
    hi60 = c.rolling(60).max().shift(1).values
    gold = (m50 > m200) if filt else np.ones(n, bool)
    pos = np.zeros(n)
    on = False
    below = 0
    tr = []
    for i in range(n):
        if np.isnan(v[i]):
            continue
        if not np.isnan(m200[i]) and v[i] < m200[i] * band:
            below += 1
        else:
            below = 0
        if on:
            days += 1
            reason = None
            if below >= conf:
                reason = "200일선 이탈"
            elif cap60 and days >= 60:
                reason = "60일"
            if reason:
                on = False
                if log:
                    tr.append((i0, i, reason, how))
        else:
            ok_sup = np.isnan(sup[i]) or v[i] >= sup[i] * (1 - tol)
            how = None
            if cnt[i] >= m and ok_sup and gold[i]:
                how = "겹침"
            elif reb != "없음" and i > 0 and not np.isnan(m200[i]) and gold[i]:
                up = v[i] > m200[i]
                if reb == "200일선 재돌파" and v[i - 1] <= m200[i - 1] and up:
                    how = reb
                elif reb == "50일선 재돌파" and up and v[i - 1] <= m50[i - 1] and v[i] > m50[i]:
                    how = reb
                elif reb == "20일선 재돌파" and up and v[i - 1] <= m20[i - 1] and v[i] > m20[i]:
                    how = reb
                elif reb == "60일 신고가" and up and not np.isnan(hi60[i]) and v[i] > hi60[i]:
                    how = reb
                elif reb == "골든크로스" and m50[i - 1] <= m200[i - 1] and m50[i] > m200[i]:
                    how = reb
            # 막 판 날 바로 다시 사지 않도록, 200일선 아래 확인 중이면 매수 안 함
            if how and below == 0:
                on, ent, days, i0 = True, v[i], 0, i
        pos[i] = 1.0 if on else 0.0
    if on and log:
        tr.append((i0, None, "보유 중", how))
    return pos, tr


def name(cfg, band, conf, reb, cap60):
    tol, m, N, w, filt, L = cfg
    return (f"합류 ±{tol:.0%} {m}선 피보{N} 꼭지점{w}{' 골든필터' if filt else ''} ×{L:.1f} | 200일선×{band:.2f} {conf}일 확인"
            f"{' +60일' if cap60 else ''} | 재매수 {reb}")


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
    m200 = T.sma(q, 200)
    for L in (1.0, 2.0):
        p = (q > m200).astype(float).values
        b = T.stats(T.sim(rq, rfq, p, L), IS0, IS1)
        a = T.stats(T.sim(rq, rfq, p, L), OOS0)
        print(f"참고: 겹침 없이 200일선 위면 보유 ×{L:.0f}: 학습 {b[0]:.1%}/{b[1]:.1%}  검증 {a[0]:.1%}/{a[1]:.1%} 칼마 {a[2]:.2f}")
    base = [(tol, m, N, w, filt, L) for tol in (0.01, 0.02) for m in (2, 3) for N in (63, 126, 252)
            for w in (5, 10) for filt in (False, True) for L in (1.0, 2.0)]
    rows = []
    for cfg in base:
        for band in (1.00, 0.98, 0.95):
            for conf in (1, 3):
                for reb in REB:
                    for cap60 in (False, True):
                        pos, _ = run4(q, *cfg[:5], band, conf, reb, cap60)
                        ret = T.sim(rq, rfq, pos, cfg[5])
                        a, b = T.stats(ret, IS0, IS1), T.stats(ret, OOS0)
                        rows.append(dict(설정=name(cfg, band, conf, reb, cap60), cfg=cfg, band=band, conf=conf, reb=reb, cap60=cap60,
                                         **{"학습 CAGR": a[0], "학습 MDD": a[1], "학습 칼마": a[2], "검증 CAGR": b[0], "검증 MDD": b[1],
                                            "검증 칼마": b[2], "보유 비중": pos[q.index >= OOS0].mean()}))
    A = pd.DataFrame(rows)
    A["L"] = A["cfg"].map(lambda x: x[5])
    A["검증 둘다넘음"] = (A["검증 CAGR"] > qh_oos[0]) & (A["검증 MDD"] > qh_oos[1])
    print(f"시험 설정 {len(A)}개. 검증 CAGR 중앙값 {A['검증 CAGR'].median():.1%}, 최고 {A['검증 CAGR'].max():.1%}, 보유 비중 중앙값 {A['보유 비중'].median():.0%}")
    print(f"  사후로 검증 QQQ 둘 다 넘음 {int(A['검증 둘다넘음'].sum())}개(1배 {int(A[A.L == 1]['검증 둘다넘음'].sum())}), 수익만 넘음 {int((A['검증 CAGR'] > qh_oos[0]).sum())}개")
    print(f"  학습 칼마·검증 칼마 순위 상관 {A[['학습 칼마', '검증 칼마']].rank().corr().iloc[0, 1]:.2f}")
    for col in ("reb", "band", "conf", "cap60", "L"):
        for L in (1.0, 2.0):
            g = A[A.L == L].groupby(col).agg(검증중앙=("검증 CAGR", "median"), 낙폭중앙=("검증 MDD", "median"), 비중=("보유 비중", "median"), 둘다=("검증 둘다넘음", "sum"))
            if col == "L":
                if L == 1.0:
                    g = A.groupby("L").agg(검증중앙=("검증 CAGR", "median"), 낙폭중앙=("검증 MDD", "median"), 비중=("보유 비중", "median"), 둘다=("검증 둘다넘음", "sum"))
                    print("  배수: " + " | ".join(f"×{k}: {r.검증중앙:.1%}/{r.낙폭중앙:.1%} 보유 {r.비중:.0%} 둘다 {int(r.둘다)}" for k, r in g.iterrows()))
                continue
            print(f"  {col} ×{L:.0f}: " + " | ".join(f"{k}: {r.검증중앙:.1%}/{r.낙폭중앙:.1%} 보유 {r.비중:.0%} 둘다 {int(r.둘다)}" for k, r in g.iterrows()))
    if A["검증 둘다넘음"].any():
        print("  사후로 둘 다 넘은 것(검증 칼마 위 6):")
        for _, r in A[A["검증 둘다넘음"]].sort_values("검증 칼마", ascending=False).head(6).iterrows():
            print(f"    {r['설정']}: 학습 {r['학습 CAGR']:.1%}/{r['학습 MDD']:.1%} 검증 {r['검증 CAGR']:.1%}/{r['검증 MDD']:.1%}")

    def other(r):
        ok, det = 0, []
        for t in ["SPY", "IWM", "EWJ", "EWG"]:
            c = C[t].dropna()
            c.name = t
            pos, _ = run4(c, *r["cfg"][:5], r["band"], r["conf"], r["reb"], r["cap60"])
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
        pos, tr = run4(q, *r["cfg"][:5], r["band"], r["conf"], r["reb"], r["cap60"], log=True)
        hs = [b - a for a, b, _, _ in tr if b is not None]
        p95 = T.rand_hold(rq, rfq, r["보유 비중"], float(np.mean(hs)) if hs else 20, 7)
        c2, c3, c4 = bool(r["검증 둘다넘음"]), o >= 3, r["검증 칼마"] > p95
        npass = 1 + int(c2) + int(c3) + int(c4)
        to = [x for x in tr if q.index[x[0]] >= pd.Timestamp(OOS0)]
        rets = [q.values[min(b + 1, len(q) - 1)] / q.values[min(a + 1, len(q) - 1)] - 1 for a, b, _, _ in to if b is not None]
        hw = pd.Series([x[3] for x in to]).value_counts().to_dict()
        print(f"  [{npass}/4] {r['설정']} ({' / '.join(why)})  기준 ○{'○' if c2 else '×'}{'○' if c3 else '×'}{'○' if c4 else '×'}")
        print(f"      학습 {r['학습 CAGR']:.1%}/{r['학습 MDD']:.1%}  검증 {r['검증 CAGR']:.1%}/{r['검증 MDD']:.1%} 칼마 {r['검증 칼마']:.2f} (무작위 95%선 {p95:.2f})  "
              f"보유 {r['보유 비중']:.0%}  검증 매매 {len(to)}번 승률 {np.mean([x > 0 for x in rets]) if rets else np.nan:.0%} 평균 보유 {np.mean(hs) if hs else 0:.0f}일 매수 계기 {hw}  다른시장 {o}/4: {det}")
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
    print(f"QQQ 종가 {q.iloc[-1]:.2f}, 200일선 {m200.iloc[-1]:.2f} ({q.iloc[-1] / m200.iloc[-1] - 1:+.1%}), 마지막 자료일 {q.index[-1].date()}")
    print("저장:", OUT)


if __name__ == "__main__":
    main()
