"""진화 4단계: 남는 돈 방식 대신 고정 비율로 나눠 담기. 연구용, 실거래·증권사 연결 없음.
눌림목(3단계에서 고른 판: 절반 뒤 21EMA 따라가기, 과열 매도 없음, 한 번 위험 0.5%)과
QQQ 200일선 타이밍(이틀 전 종가 신호, 아래면 단기금리)을 정해진 비율로 나눠 담고 매월 첫 거래일에 비율을 맞춤.
후보 비율(눌림목:QQQ타이밍): 100:0, 70:30, 50:50, 30:70, 0:100. 고르기는 학습 구간(2005~2014) 칼마(연수익/최대낙폭)로만.
비율 맞출 때 비용: 옮긴 금액의 0.1%.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evolve3 as E  # noqa: E402
import ftd_test as F  # noqa: E402
import review_improve as RI  # noqa: E402
import v2_backtest as V  # noqa: E402


def mix(ra, rb, w, cost=RI.COST):
    va, vb = w, 1 - w
    out = []
    prev_m = None
    for d, a, b in zip(ra.index, ra.to_numpy(), rb.to_numpy()):
        if prev_m is not None and d.month != prev_m:
            tot = va + vb
            moved = abs(va - tot * w)
            tot -= moved * cost
            va, vb = tot * w, tot * (1 - w)
        prev_m = d.month
        va *= 1 + a
        vb *= 1 + b
        out.append(va + vb)
    return pd.Series(out, index=ra.index)


def main():
    out = os.path.join(HERE, "results_evolve")
    os.makedirs(out, exist_ok=True)
    raw = V.fetch(False)
    D = V.build(raw)
    D, ftds, w_ftd, Mk = RI.market(D, RI.load_ix())
    P = F.load_stocks(F.universe())
    A = RI.luk_prep(P)
    qret = D["qc"].pct_change()
    eq, t, ex = E.bt(A, D["rf"], Mk, qret, "2005-01-01", None, trail="e21", trim=False)
    on = Mk["up200"].reindex(D.index).fillna(False).shift(2).fillna(False)
    sw = on.astype(int).diff().abs().fillna(0)
    rq = pd.Series(np.where(on, qret.fillna(0), D["rf"].fillna(0) / 252) - sw * RI.COST, index=D.index)
    ra = eq.pct_change().fillna(0)
    rb = rq.reindex(ra.index).fillna(0)
    rows = []
    res = {}
    print("상관(일간 수익, 2005~):", round(float(ra.corr(rb)), 2))
    for w in (1.0, 0.7, 0.5, 0.3, 0.0):
        nm = f"눌림목 {int(w*100)} : QQQ타이밍 {int((1-w)*100)}"
        cv = mix(ra, rb, w)
        res[nm] = {}
        for seg, (a, b) in (("학습 2005~2014", RI.S_IS), ("검증 2015~", RI.S_OOS)):
            s = RI.seg_stats(cv, a, b)
            res[nm][seg] = s
            print(f"  {nm} {seg}: CAGR {RI.pc(s['CAGR'])} MDD {RI.pc(s['MDD'])} 칼마 {s['CAGR']/abs(s['MDD']):.2f}")
            rows.append({"판": nm, "구간": seg, **s})
        yrs = cv.groupby(cv.index.year).last() / cv.groupby(cv.index.year).first() - 1
        print("     연도별:", " ".join(f"{y}:{v*100:.0f}%" for y, v in yrs.items()))
    IS = "학습 2005~2014"
    pick = max(res, key=lambda n: res[n][IS]["CAGR"] / abs(res[n][IS]["MDD"]))
    print("→ 학습 구간 칼마로 고른 비율:", pick)
    q = D["qc"]
    for seg, (a, b) in (("학습 2005~2014", RI.S_IS), ("검증 2015~", RI.S_OOS)):
        s = RI.seg_stats(q, a, b)
        print(f"  QQQ 계속 보유 {seg}: CAGR {RI.pc(s['CAGR'])} MDD {RI.pc(s['MDD'])}")
        rows.append({"판": "QQQ 계속 보유", "구간": seg, **s})
    pd.DataFrame(rows).to_csv(os.path.join(out, "evolve4.csv"), index=False)


if __name__ == "__main__":
    main()
