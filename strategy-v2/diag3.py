"""진단: 2단계 '남는 돈 QQQ'가 왜 나빴는지 확인. 연구용."""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ftd_test as F, review_improve as RI, v2_backtest as V, evolve3 as E
raw = V.fetch(False); D = V.build(raw)
D, ftds, w_ftd, Mk = RI.market(D, RI.load_ix())
P = F.load_stocks(F.universe()); A = RI.luk_prep(P)
idx = A["idx"]
print("stock idx", idx[:3].tolist(), idx.dtype, len(idx), idx.is_unique)
print("D idx", D.index[:3].tolist(), D.index.dtype, len(D.index))
qret = D["qc"].pct_change()
qr = qret.reindex(idx)
print("qr NaN after reindex:", int(qr.isna().sum()), "of", len(qr), "max", qr.max(), "min", qr.min())
print("prod qret IS (D idx):", (1 + qret.loc["2005":"2014"]).prod(), " (stock idx):", (1 + qr.fillna(0).loc["2005":"2014"]).prod())
miss = idx.difference(D.index); print("stock dates not in D:", len(miss), miss[:10].tolist())
for nm, kw in (("주식 거의 없이 QQQ만", dict(risk=1e-6, idle="qqq")), ("주식 거의 없이 현금", dict(risk=1e-6))):
    eq, t, ex = E.bt(A, D["rf"], Mk, qret, "2005-01-01", None, **kw)
    for a, b in (RI.S_IS, RI.S_OOS):
        s = RI.seg_stats(eq, a, b); print(nm, a, "CAGR", RI.pc(s["CAGR"]), "MDD", RI.pc(s["MDD"]))
