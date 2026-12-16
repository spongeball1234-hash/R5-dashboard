"""복기 2차: 1차 복기(학습 구간)에서 눈에 띈 약점 두 개만 더 고쳐 봄. 연구용, 실거래 연결 없음.
- 눌림목: 학습 구간 거래를 5등분했을 때 3개월 수익 순위가 낮은 묶음이 평균 -0.53R로 가장 나빴음
  (3개월 순위가 전체 종목 중 81% 아래였던 거래) → 3개월 수익이 전체 상위 20% 안인 종목만. 그리고 한 번 위험 0.5%와 1%(크기만 바꿈) 비교.
- SOXL: 학습 구간에서 장 첫 시간 신호로 들어간 매매(43건)가 평균 -0.46%로 가장 나빴음 → 첫 시간 신호는 무시.
고르기는 학습 구간 연수익으로만, 검증 구간은 그 뒤에 계산.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ftd_test as F  # noqa: E402
import review_improve as RI  # noqa: E402
import v2_backtest as V  # noqa: E402


def main():
    os.makedirs(RI.OUT, exist_ok=True)
    rows = []
    import soxl_rsi_scalp as SX
    print("=== SOXL 2차")
    df = SX.fix_splits(SX.fetch("1h", "730d"), "1시간봉")
    cut = df.index[len(df) // 2]
    base = dict(loss=0.02, step=0.015, overnight=False, cost=0.0005)
    no_first = np.where(df.index.hour == 9, 0, 2)
    for nm, kw in (("고치기 전", base), ("첫 시간 신호 무시", {**base, "allow": no_first})):
        cv, tr, _ = SX.backtest(df, **kw)
        tr["date"] = pd.to_datetime(tr["start"])
        for seg, (a, b) in (("학습", (df.index[0], cut)), ("검증", (cut, None))):
            s = RI.line(f"{nm} {seg}", cv, tr, a, b)
            rows.append({"전략": "SOXL RSI", "판": nm, "구간": seg, **s})

    raw = V.fetch(False)
    D = V.build(raw)
    D, ftds, w_ftd, Mk = RI.market(D, RI.load_ix())
    P = F.load_stocks(F.universe())
    rf = D["rf"]
    A = RI.luk_prep(P)
    print("=== 눌림목 2차 (1차 고친 판: 200일선 위, ATR 손절, 종가 확인)")
    cfg = dict(regime="up200", stop_mode="atr", entry="close")
    G = []
    for nm, kw in (("1차 고친 판", {}), ("+3개월 수익 상위 20% 종목만", {"min_r3k": 0.8}),
                   ("1차 고친 판, 위험 1%", {"risk": 0.01}), ("+3개월 수익 상위 20% 종목만, 위험 1%", {"min_r3k": 0.8, "risk": 0.01})):
        eq, t = RI.luk_bt(A, rf, Mk, RI.S_IS[0], None, **cfg, **kw)
        for seg, (a, b) in (("학습 2005~2014", RI.S_IS), ("검증 2015~", RI.S_OOS)):
            s = RI.line(f"{nm} {seg}", eq, t, a, b)
            rows.append({"전략": "눌림목", "판": nm, "구간": seg, **s})
        yrs = eq.groupby(eq.index.year).last() / eq.groupby(eq.index.year).first() - 1
        print("   연도별:", " ".join(f"{y}:{v*100:.0f}%" for y, v in yrs.items()))
    q = D["qc"]
    for seg, (a, b) in (("학습 2005~2014", RI.S_IS), ("검증 2015~", RI.S_OOS)):
        s = RI.seg_stats(q, a, b)
        print(f"QQQ 보유 {seg}: CAGR {RI.pc(s['CAGR'])} MDD {RI.pc(s['MDD'])}")
    pd.DataFrame(rows).to_csv(os.path.join(RI.OUT, "round2.csv"), index=False)


if __name__ == "__main__":
    main()
