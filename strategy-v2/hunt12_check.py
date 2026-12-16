"""hunt12_check: 결과를 보고 눈에 띈 설정(기준1 미통과)이 나머지 기준 2~4는 넘는지만 참고로 확인. 연구용, 증권사 연결 없음."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hunt12 as H  # noqa: E402
from hunt12 import L, sim, st, segs, build, configs, signals, rand_single, MKTS, START, OOS_START  # noqa: E402

NAMES = ["변동성<25% ×1.2 쉴때 현금", "변동성<25% ×1.3 쉴때 현금", "변동성<25% ×1.5 쉴때 현금",
         "변동성<25%+골든+IBS ×1.5 쉴때 현금", "변동성<25%+골든+IBS ×2.0 쉴때 현금", "둘다+변동성<25% ×2.0 쉴때 현금"]


def main():
    C, R, rf, bars, _, _ = L.prep()
    idx = C.loc[START:].index
    rfv = rf.reindex(idx).fillna(0.0).values
    sigcache = {mk: signals(bars[mk]) for mk in ["QQQ"] + MKTS if mk in bars}
    hold = {}
    for mk in ["QQQ"] + MKTS:
        E, _ = sim(pd.DataFrame({mk: pd.Series(1.0, idx)}), R, rfv, idx)
        hold[mk] = segs(E)
    qh = hold["QQQ"]
    cfs = {c["name"]: c for c in configs(list(sigcache["QQQ"].keys()))}
    rng = np.random.default_rng(12)
    rows = []
    for nm in NAMES:
        cfg = cfs[nm]
        W = build(cfg, "QQQ", C, bars, sigcache)
        E, P = sim(W, R, rfv, idx)
        s = segs(E)
        c2 = s["검증 CAGR"] > qh["검증 CAGR"] and s["검증 MDD"] > qh["검증 MDD"]
        ok, txt = 0, []
        for mk in MKTS:
            Em, _ = sim(build(cfg, mk, C, bars, sigcache), R, rfv, idx)
            k = st(Em)[2]
            w = k > hold[mk]["전체 칼마"]
            ok += int(w)
            txt.append(f"{mk} {k:.2f}/{hold[mk]['전체 칼마']:.2f}{'○' if w else '×'}")
        rc = rand_single(rng, idx, R, rfv, P[:, 0].mean(), cfg["idle"])
        p95 = np.nanquantile(rc, 0.95)
        c4 = s["검증 칼마"] > p95
        print(f"{nm}: 학습 {s['학습 CAGR']*100:.1f}%/{s['학습 MDD']*100:.1f}% 검증 {s['검증 CAGR']*100:.1f}%/{s['검증 MDD']*100:.1f}% "
              f"칼마 {s['검증 칼마']:.2f} | 기준2 {'○' if c2 else '×'} | 다른시장 {ok}/4 ({'; '.join(txt)}) | "
              f"무작위95% {p95:.2f} {'○' if c4 else '×'}")
        rows.append({"설정": nm, **s, "기준2": c2, "다른시장": f"{ok}/4", "다른시장 상세": "; ".join(txt), "무작위 95%선": p95,
                     "기준4": c4})
    pd.DataFrame(rows).to_csv(os.path.join(H.OUT, "hindsight_check.csv"), index=False)


if __name__ == "__main__":
    main()
