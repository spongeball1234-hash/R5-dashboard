"""'둘 다 켜질 때만'(52주 고점 -15% 안 + 20일 변동성 20% 미만) 판 다듬기. 연구용, 실거래·증권사 연결 없음.
학습 2000~2014, 검증 2015~. 단계마다 미리 정한 후보만, 학습 칼마로 고름.
1단계 쉬는 돈: a 단기금리  b 중기국채 펀드(VFITX)  c 장기국채 펀드(VUSTX). 채권을 쓰면 갈아탈 때 비용을 편도 0.2%로(두 번 매매).
2단계 판단 주기: a 매일  b 매주 금요일 종가만  c 월말 종가만
3단계 기준값 민감도(고르지 않고 확인만): 변동성 18/20/22/25% × 고점 거리 10/15/20%
4단계 상품 배수: 1배 / 1.5배 / 2배 (합성, 보수 0.95%와 차입이자 반영)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import concepts as K  # noqa: E402
import timing5 as T  # noqa: E402
import v2_backtest as V  # noqa: E402

ISK, OSK = "학습 2000~2014", "검증 2015~"


def bond_ret(tk, idx):
    import yfinance as yf
    b = yf.download(tk, start="1998-01-01", auto_adjust=False, progress=False)
    if isinstance(b.columns, pd.MultiIndex):
        b.columns = b.columns.get_level_values(0)
    return b["Adj Close"].reindex(idx).ffill().pct_change().fillna(0.0)


def with_cash(X, r):
    Y = X.copy()
    Y["rf"] = r * 252
    return Y


def sample(w, how):
    if how == "d":
        return w
    s = w.index.to_series()
    if how == "w":
        nxt = s.shift(-1)
        last = nxt.isna() | (nxt.dt.weekday <= s.dt.weekday) | ((nxt - s).dt.days > 6)
    else:
        last = s.dt.month != s.shift(-1).dt.month
    return w.where(last).ffill().fillna(0.0)


def run_set(step, cands, rows, key="칼마"):
    res = {nm: T.show(step, nm, X, w, 0.0, rows) if cost is None else show_cost(step, nm, X, w, cost, rows)
           for nm, (X, w, cost) in cands.items()}
    pick = max(res, key=lambda k: res[k][ISK][key])
    print(f"  → 학습 {key}로 고른 판: {pick}")
    return pick, res


def show_cost(step, nm, X, w, cost, rows):
    old = V.COST
    V.COST = cost
    try:
        return T.show(step, nm, X, w, 0.0, rows)
    finally:
        V.COST = old


def main():
    out = os.path.join(HERE, "results_evolve7")
    os.makedirs(out, exist_ok=True)
    D = V.build(V.fetch(False))
    Q = T.as_qqq(D)
    c = D["qc"]
    rows = []
    base = K.low_vol(c, 0.20) * K.near_high(c, 0.15)

    print("=== 비교: QQQ 계속 보유")
    T.show("비교", "QQQ 계속 보유", Q, pd.Series(1.0, D.index), 0.0, rows)

    print("=== 1단계: 쉬는 돈")
    rif = bond_ret("VFITX", D.index)
    rus = bond_ret("VUSTX", D.index)
    c1 = {"a 단기금리": (Q, base, None), "b 중기국채 펀드": (with_cash(Q, rif), base, 0.002),
          "c 장기국채 펀드": (with_cash(Q, rus), base, 0.002)}
    p1, _ = run_set("1단계", c1, rows)
    X1, _, cost1 = c1[p1]

    print("=== 2단계: 판단 주기")
    c2 = {k: (X1, sample(base, h), cost1) for k, h in (("a 매일", "d"), ("b 매주 금요일", "w"), ("c 월말", "m"))}
    p2, _ = run_set("2단계", c2, rows)
    _, w2, _ = c2[p2]
    how = {"a 매일": "d", "b 매주 금요일": "w", "c 월말": "m"}[p2]

    print("=== 3단계: 기준값 민감도 (확인만)")
    grid = []
    for vt in (0.18, 0.20, 0.22, 0.25):
        for nh in (0.10, 0.15, 0.20):
            w = sample(K.low_vol(c, vt) * K.near_high(c, nh), how)
            old = V.COST
            if cost1:
                V.COST = cost1
            try:
                a = T.seg(X1, w, 0.0, *T.IS)[0]
                b = T.seg(X1, w, 0.0, *T.OOS)[0]
            finally:
                V.COST = old
            grid.append({"변동성": vt, "고점거리": nh, "학습CAGR": a["CAGR"], "학습MDD": a["MDD"], "학습칼마": a["칼마"],
                         "검증CAGR": b["CAGR"], "검증MDD": b["MDD"], "검증칼마": b["칼마"]})
            print(f"   변동성 {vt:.0%} 고점 -{nh:.0%}: 학습 {T.pc(a['CAGR'])}/{T.pc(a['MDD'])} 칼마 {a['칼마']:.2f} | "
                  f"검증 {T.pc(b['CAGR'])}/{T.pc(b['MDD'])} 칼마 {b['칼마']:.2f}")
    pd.DataFrame(grid).to_csv(os.path.join(out, "grid.csv"), index=False)

    print("=== 4단계: 상품 배수")
    def lev(L):
        X = T.as_qqq(D) if L == 1 else T.as_lev(D, L)
        return with_cash(X, X1["rf"] / 252) if p1 != "a 단기금리" else X
    c4 = {f"{L}배": (lev(L), w2, cost1) for L in (1, 1.5, 2)}
    p4, _ = run_set("4단계", c4, rows)
    curves = {}
    for nm, (X, w, cost) in c4.items():
        old = V.COST
        if cost:
            V.COST = cost
        try:
            curves[nm] = V.run(X, w, V.COST, 0.0, T.IS[0], None)
        finally:
            V.COST = old
    curves["QQQ 계속 보유"] = V.run(Q, pd.Series(1.0, D.index), V.COST, 0.0, T.IS[0], None)
    pd.DataFrame(curves).to_csv(os.path.join(out, "curves.csv"))
    pd.DataFrame(rows).to_csv(os.path.join(out, "evolve7.csv"), index=False)
    print("고른 판:", p1, "|", p2, "|", p4)


if __name__ == "__main__":
    main()
