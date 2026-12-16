"""콘셉트 1·2등(낮은 변동성, 52주 고점 근처) 묶기. 연구용, 실거래 연결 없음.
후보(미리 정함): 반반 평균 비중 / 둘 다 켜질 때만 / 하나라도 켜지면. 학습(2000~2014) 칼마로 고르고 검증(2015~) 확인.
고른 판은 2배 QQQ(QLD형 합성)에도 붙여 봄.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import concepts as K  # noqa: E402
import timing5 as T  # noqa: E402
import v2_backtest as V  # noqa: E402


def main():
    D = V.build(V.fetch(False))
    Q, L2 = T.as_qqq(D), T.as_lev(D, 2)
    c = D["qc"]
    lv, nh = K.low_vol(c, 0.20), K.near_high(c, 0.15)
    cands = {"반반 평균": (lv + nh) / 2, "둘 다 켜질 때만": lv * nh, "하나라도 켜지면": ((lv + nh) > 0).astype(float)}
    rows, res = [], {}
    for nm, w in cands.items():
        res[nm] = T.show("묶기", nm, Q, w, 0.0, rows)
    pick = max(res, key=lambda k: res[k][K.ISK]["칼마"])
    print("→ 학습 칼마로 고른 판:", pick)
    T.show("묶기 2배", pick + " | 2배", L2, cands[pick], 0.0, rows)
    out = os.path.join(HERE, "results_concepts")
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "combo6.csv"), index=False)
    cv = pd.read_csv(os.path.join(out, "curves.csv"), index_col=0, parse_dates=True) if os.path.exists(os.path.join(out, "curves.csv")) else pd.DataFrame()
    cv["묶음: " + pick] = V.run(Q, cands[pick], V.COST, 0.0, T.IS[0], None)
    cv["묶음: " + pick + " (2배)"] = V.run(L2, cands[pick], V.COST, 0.0, T.IS[0], None)
    cv.to_csv(os.path.join(out, "curves.csv"))


if __name__ == "__main__":
    main()
