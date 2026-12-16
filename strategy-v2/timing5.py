"""QQQ 200일선 타이밍 진화. 연구용 백테스트, 실거래·증권사 연결 없음.
체결: 종가 t 신호 → t+1 시가 (v2_backtest.run 그대로). 비용 편도 0.1%. 쉬는 돈은 단기국채 금리.
학습 2000~2014 (닷컴 하락, 2008 포함), 검증 2015~. 후보는 미리 정한 것만, 고르기는 학습 구간 숫자로만.
1단계 신호(잦은 들락날락 줄이기): a 종가>200일선  b ±1% 띠  c ±3% 띠  d 이틀 연속 확인  → 학습 CAGR 1등
2단계 변동성 맞춤 비중: a 늘 100%  b 목표 변동성 20%  c 25% (20일 변동성, 비중 0.1 넘게 바뀔 때만 조정) → 학습 칼마 1등
3단계 담는 상품: a QQQ  b 2배(QLD형 합성)  c 3배(TQQQ, 2010 전 합성) → 학습 칼마 1등
"""
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v2_backtest as V  # noqa: E402

IS = ("2000-01-01", "2014-12-31")
OOS = ("2015-01-01", None)
OUT = os.path.join(HERE, "results_timing")


def pc(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x*100:.1f}%"


def as_qqq(D):
    X = D.copy()
    X["to"], X["tc"] = D["qo"], D["qc"]
    return X


def as_lev(D, L):
    X = D.copy()
    pr = D["qpc"].pct_change().fillna(0.0)
    drag = (V.TQQQ_FEE + (L - 1) * (D["rf"] + V.SWAP_SPREAD)) / 252
    sc = (1 + (L * pr - drag)).clip(lower=1e-6).cumprod()
    so = sc.shift(1) * (1 + L * (D["qpo"] / D["qpc"].shift(1) - 1))
    so.iloc[0] = sc.iloc[0]
    X["to"], X["tc"] = so, sc
    return X


def seg(X, w, band, a, b):
    eq = V.run(X, w, V.COST, band, a, b)
    s = V.stats(eq)
    tw = eq.attrs["win"]
    payoff = abs(tw["avg_win"] / tw["avg_loss"]) if tw.get("avg_loss") and tw["avg_loss"] < 0 else np.nan
    return {"CAGR": s["CAGR"], "MDD": s["MDD"], "칼마": s["Calmar"], "승률": tw["win"], "매매수": tw["n"],
            "평균이익": tw["avg_win"], "평균손실": tw["avg_loss"], "손익비": payoff,
            "투자비중": eq.attrs["exposure"]}, eq


def show(step, nm, X, w, band, rows):
    out = {}
    for sg, (a, b) in (("학습 2000~2014", IS), ("검증 2015~", OOS)):
        s, eq = seg(X, w, band, a, b)
        out[sg] = s
        rows.append({"단계": step, "판": nm, "구간": sg, **s})
        print(f"  [{step}] {nm} {sg}: CAGR {pc(s['CAGR'])} MDD {pc(s['MDD'])} 칼마 {s['칼마']:.2f} "
              f"승률 {pc(s['승률'])} 손익비 {s['손익비']:.2f} 매매 {s['매매수']} 평균이익 {pc(s['평균이익'])} "
              f"평균손실 {pc(s['평균손실'])} 투자비중 {pc(s['투자비중'])}")
    eq = V.run(X, w, V.COST, band, IS[0], None)
    yrs = eq.groupby(eq.index.year).last() / eq.groupby(eq.index.year).first() - 1
    print("      연도별:", " ".join(f"{y}:{v*100:.0f}%" for y, v in yrs.items()))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    D = V.build(V.fetch(False))
    Q = as_qqq(D)
    c = D["qc"]
    s200 = c.rolling(200).mean()
    rows = []
    ISK = "학습 2000~2014"

    print("=== 비교: QQQ 계속 보유")
    show("비교", "QQQ 계속 보유", Q, pd.Series(1.0, D.index), 0.0, rows)

    print("=== 1단계: 신호")
    r = c / s200 - 1
    sig = {
        "a 종가>200일선": (r > 0),
        "b ±1% 띠": V.hysteresis(r > 0.01, r < -0.01),
        "c ±3% 띠": V.hysteresis(r > 0.03, r < -0.03),
        "d 이틀 연속 확인": V.hysteresis((r > 0) & (r.shift() > 0), (r < 0) & (r.shift() < 0)),
    }
    sig = {k: v.astype(float).where(s200.notna(), 0.0) for k, v in sig.items()}
    res1 = {k: show("1단계", k, Q, w, 0.0, rows) for k, w in sig.items()}
    p1 = max(res1, key=lambda k: res1[k][ISK]["CAGR"])
    print("  → 학습 구간으로 고른 판:", p1)
    base = sig[p1]

    print("=== 2단계: 변동성 맞춤 비중")
    vol = c.pct_change().rolling(20).std() * math.sqrt(252)
    w2 = {"a 늘 100%": (base, 0.0),
          "b 목표 변동성 20%": (base * (0.20 / vol).clip(upper=1.0).fillna(0), 0.1),
          "c 목표 변동성 25%": (base * (0.25 / vol).clip(upper=1.0).fillna(0), 0.1)}
    res2 = {k: show("2단계", k, Q, w, bd, rows) for k, (w, bd) in w2.items()}
    p2 = max(res2, key=lambda k: res2[k][ISK]["칼마"])
    print("  → 학습 구간 칼마로 고른 판:", p2)
    w_best, bd_best = w2[p2]

    print("=== 3단계: 담는 상품")
    inst = {"a QQQ": Q, "b 2배 QQQ(QLD형 합성)": as_lev(D, 2), "c 3배 QQQ(TQQQ)": D}
    res3 = {k: show("3단계", k, X, w_best, bd_best, rows) for k, X in inst.items()}
    p3 = max(res3, key=lambda k: res3[k][ISK]["칼마"])
    print("  → 학습 구간 칼마로 고른 판:", p3)
    print("  참고: 같은 상품을 그냥 계속 보유")
    for k, X in inst.items():
        show("참고", k + " 계속 보유", X, pd.Series(1.0, D.index), 0.0, rows)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "timing5.csv"), index=False)
    print("고른 판:", p1, "|", p2, "|", p3)


if __name__ == "__main__":
    main()
