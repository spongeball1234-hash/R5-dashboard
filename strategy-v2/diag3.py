"""진단 2: 눌림목 + 남는 돈 QQQ에서 해마다 손익이 어디서 났는지 나눠 봄. 연구용."""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ftd_test as F, review_improve as RI, v2_backtest as V, evolve3 as E
raw = V.fetch(False); D = V.build(raw)
D, ftds, w_ftd, Mk = RI.market(D, RI.load_ix())
P = F.load_stocks(F.universe()); A = RI.luk_prep(P)
qret = D["qc"].pct_change()
kw = dict(trail="e21", trim=False)
for idle in ("rf", "qqq"):
    dbg = []
    eq, t, ex = E.bt(A, D["rf"], Mk, qret, "2005-01-01", None, idle=idle, dbg=dbg, **kw)
    g = pd.DataFrame(dbg, columns=["d", "cash_pre", "cash_gain", "val", "inv", "npos"]).set_index("d")
    g["val_prev"] = g["val"].shift()
    g["sleeve"] = g["cash_gain"] / g["val_prev"]
    g["total"] = g["val"] / g["val_prev"] - 1
    g["cash_w"] = g["cash_pre"] / g["val_prev"]
    y = g.groupby(g.index.year).agg(sleeve=("sleeve", "sum"), total=("total", "sum"), cash_w=("cash_w", "mean"),
                                     npos=("npos", "mean"), minc=("cash_w", "min"))
    print("idle", idle)
    print((y * [100, 100, 100, 1, 100]).round(1).to_string())
