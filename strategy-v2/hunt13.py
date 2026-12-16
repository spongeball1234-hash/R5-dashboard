"""hunt13: 시장마다 자기 변동성에 맞춘 규칙 (연구용 백테스트, 증권사 연결·실거래 없음).

[밝혀 둘 점] 이 라운드는 hunt12 결과를 '본 뒤' 고친 것이다. hunt12에서 '변동성 25% 아래' 계열이 QQQ 검증은 넘었지만
다른 시장에서 막혀서, 고정 25% 대신 그 시장의 과거 변동성에 견준 기준으로 바꿨다. 그래서 통과해도 학습/검증 분리가
hunt12보다 덜 깨끗하다(검증 구간을 한 번 보고 방향을 정함).

[통과 기준] hunt12와 똑같은 네 가지, 돌리기 전에 고정.
  1. 학습(2000~2014)만으로 고른 후보. 고르는 규칙도 hunt12와 같음:
     전체 중 학습 MDD -25/-30/-35% 안 학습 CAGR 1등, 묶음별 학습 MDD -30% 안 학습 CAGR 1등, 전체 학습 칼마 1등.
  2. 검증(2015~) CAGR > QQQ 보유, MDD도 더 얕음.
  3. SPY·IWM·EWJ·EWG 중 3곳 이상에서 2000~ 전체 칼마 > 그 시장 보유.
  4. 검증 칼마 > 같은 모양 무작위 규칙 300개의 95% 선.

[상대 변동성] 그날까지의 자료만 씀(미래 정보 없음).
  v = 20일 변동성(연율), med = 지난 5년(최소 1년) v 중앙값, q분위 = 지난 5년 v의 q분위.
  - 상대변동성 k: v < k × med  (k = 1.0, 1.2, 1.4)
  - 변동성분위 q: v < 지난 5년 q분위 (q = 0.5, 0.7, 0.8)
  - 상대둘다 k: v < k × med 이고 52주 고점 -15% 안 (k = 1.0, 1.2, 1.4)
[묶음]
  G 상대 신호 9개 × 배수 1.0~2.0 × 쉬는 자산(현금/중기채)               144
  H 상대 신호 1개 + {골든크로스, 골든+IBS, 52주고점-15%안} 중 1~2개 나눠 담기 × 배수 1.3/1.5/2.0 × 쉬는 자산   324
  I 상대 목표 변동성: 목표 = c × med (c = 0.6~1.2) × 상한 × 골든 필터 × 월/주 × 쉬는 자산                96
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hunt12 as H  # noqa: E402
from hunt12 import L, sim, st, segs, signals, rand_single, MKTS, START, OOS_START, IS_END  # noqa: E402
from library10 import vol, at_me, F  # noqa: E402

OUT = os.path.join(H.HERE, "results_hunt13")
KS = (1.0, 1.2, 1.4)
QS = (0.5, 0.7, 0.8)
PARTNERS = ["골든크로스", "골든+IBS", "52주고점-15%안"]


def rel_signals(b):
    c = b.c
    v = vol(c)
    med = v.rolling(1260, min_periods=252).median()
    hi = c >= c.rolling(252).max() * 0.85
    s = {}
    for k in KS:
        s[f"상대변동성 {k}"] = F(v < k * med).shift(1)
        s[f"상대둘다 {k}"] = F((v < k * med) & hi).shift(1)
    for q in QS:
        s[f"변동성분위 {q}"] = F(v < v.rolling(1260, min_periods=252).quantile(q)).shift(1)
    return {k: x.fillna(0.0) for k, x in s.items()}, v, med


def configs13(rel_names):
    cf = []
    for s in rel_names:
        for Lx in H.LS_A:
            for idle in (False, True):
                cf.append(dict(fam="G 상대 신호×배수", name=f"{s} ×{Lx} 쉴때 {'중기채' if idle else '현금'}",
                               kind="single", sig=(s,), L=Lx, idle=idle))
    for s in rel_names:
        parts = [(p,) for p in PARTNERS] + [(a, b) for i, a in enumerate(PARTNERS) for b in PARTNERS[i + 1:]]
        for pp in parts:
            combo = (s,) + pp
            for Lx in H.LS_F:
                for idle in (False, True):
                    cf.append(dict(fam="H 상대 신호 나눠 담기", name=f"{'+'.join(combo)} ×{Lx} 쉴때 {'중기채' if idle else '현금'}",
                                   kind="single", sig=combo, L=Lx, idle=idle))
    for cc in (0.6, 0.8, 1.0, 1.2):
        for cap in (1.5, 2.0, 2.5):
            for trend in (False, True):
                for reb in ("월", "주"):
                    for idle in (False, True):
                        cf.append(dict(fam="I 상대 목표 변동성", name=f"상대목표변동성 {cc}×중앙값 상한{cap} {'골든필터 ' if trend else ''}{reb} "
                                       f"쉴때 {'중기채' if idle else '현금'}", kind="vtr", c=cc, cap=cap, trend=trend, reb=reb,
                                       idle=idle))
    return cf


def build13(cfg, mk, cache):
    sg, v, med, b = cache[mk]
    if cfg["kind"] == "single":
        pos = sum(sg[s] for s in cfg["sig"]) / len(cfg["sig"])
        return H.W_single(mk, pos, cfg["L"], cfg["idle"])
    w = (cfg["c"] * med / v).clip(upper=cfg["cap"])
    w = at_me(w) if cfg["reb"] == "월" else w.where(b.c.index.weekday == 4).ffill()
    w = w.shift(1).fillna(0.0)
    if cfg["trend"]:
        w = w * sg["골든크로스"]
    d = {mk: w}
    if cfg["idle"]:
        d["VFITX"] = (1 - w).clip(lower=0)
    return pd.DataFrame(d)


def main():
    os.makedirs(OUT, exist_ok=True)
    print(__doc__)
    C, R, rf, bars, _, _ = L.prep()
    idx = C.loc[START:].index
    rfv = rf.reindex(idx).fillna(0.0).values
    cache = {}
    for mk in ["QQQ"] + MKTS:
        if mk in bars:
            base = signals(bars[mk])
            rs, v, med = rel_signals(bars[mk])
            base.update(rs)
            cache[mk] = (base, v, med, bars[mk])
    for mk in ["QQQ"] + MKTS:
        v = cache[mk][1]
        print(f"  {mk} 20일 변동성 중앙값(2000~): {v.loc[START:].median()*100:.1f}%")
    hold = {}
    for mk in ["QQQ"] + MKTS:
        E, _ = sim(pd.DataFrame({mk: pd.Series(1.0, idx)}), R, rfv, idx)
        hold[mk] = (E, segs(E))
    qh = hold["QQQ"][1]
    print(f"QQQ 보유: 학습 {qh['학습 CAGR']*100:.1f}%/{qh['학습 MDD']*100:.1f}%, 검증 {qh['검증 CAGR']*100:.1f}%/"
          f"{qh['검증 MDD']*100:.1f}% (칼마 {qh['검증 칼마']:.2f})")
    rel_names = [f"상대변동성 {k}" for k in KS] + [f"상대둘다 {k}" for k in KS] + [f"변동성분위 {q}" for q in QS]
    cfs = configs13(rel_names)
    print(f"\n시험할 설정 {len(cfs)}개")
    rows, curves, Ws = [], {}, {}
    for cfg in cfs:
        W = build13(cfg, "QQQ", cache)
        E, P = sim(W, R, rfv, idx)
        s = segs(E)
        s["평균 QQQ 비중"] = P[:, list(W.columns).index("QQQ")].mean()
        rows.append({"묶음": cfg["fam"], "설정": cfg["name"], **s})
        curves[cfg["name"]] = E
        Ws[cfg["name"]] = cfg
    T = pd.DataFrame(rows)
    T["검증 둘다넘음"] = (T["검증 CAGR"] > qh["검증 CAGR"]) & (T["검증 MDD"] > qh["검증 MDD"])
    T["학습 순위(CAGR)"] = T["학습 CAGR"].rank(ascending=False).astype(int)
    # 다른 시장 칼마 (모든 설정, 참고용 집계)
    mk_win = []
    for cfg in cfs:
        n = 0
        for mk in MKTS:
            Em, _ = sim(build13(cfg, mk, cache), R, rfv, idx)
            n += int(st(Em)[2] > hold[mk][1]["전체 칼마"])
        mk_win.append(n)
    T["다른시장 넘은 수"] = mk_win
    T.to_csv(os.path.join(OUT, "all.csv"), index=False)

    picks = []

    def best(sub, why):
        sub = sub.dropna(subset=["학습 CAGR"])
        if len(sub):
            picks.append((sub.sort_values("학습 CAGR", ascending=False).iloc[0]["설정"], why))

    for th in (-0.25, -0.30, -0.35):
        best(T[T["학습 MDD"] >= th], f"전체·학습낙폭 {int(th*100)}% 안 CAGR 1등")
    for fam in T["묶음"].unique():
        best(T[(T["묶음"] == fam) & (T["학습 MDD"] >= -0.30)], f"{fam[:1]}묶음·학습낙폭 -30% 안 CAGR 1등")
    picks.append((T.sort_values("학습 칼마", ascending=False).iloc[0]["설정"], "전체·학습 칼마 1등"))
    cand = {}
    for nm, why in picks:
        cand.setdefault(nm, []).append(why)
    print(f"\n미리 정한 규칙으로 고른 후보 {len(cand)}개")

    rng = np.random.default_rng(13)
    res = []
    for nm, whys in cand.items():
        cfg = Ws[nm]
        r = T[T["설정"] == nm].iloc[0]
        c2 = bool(r["검증 둘다넘음"])
        ok, txt = 0, []
        for mk in MKTS:
            Em, _ = sim(build13(cfg, mk, cache), R, rfv, idx)
            k = st(Em)[2]
            w = k > hold[mk][1]["전체 칼마"]
            ok += int(w)
            txt.append(f"{mk} {k:.2f}/{hold[mk][1]['전체 칼마']:.2f}{'○' if w else '×'}")
        rc = rand_single(rng, idx, R, rfv, r["평균 QQQ 비중"], cfg["idle"])
        p95 = np.nanquantile(rc, 0.95)
        c3, c4 = ok >= 3, r["검증 칼마"] > p95
        n_ok = 1 + int(c2) + int(c3) + int(c4)
        res.append({"설정": nm, "묶음": cfg["fam"], "고른 이유": " / ".join(whys),
                    "학습 CAGR": r["학습 CAGR"], "학습 MDD": r["학습 MDD"], "검증 CAGR": r["검증 CAGR"],
                    "검증 MDD": r["검증 MDD"], "검증 칼마": r["검증 칼마"], "전체 CAGR": r["전체 CAGR"], "전체 MDD": r["전체 MDD"],
                    "기준2 검증 둘다": c2, "기준3 다른시장": f"{ok}/4", "기준3": c3, "무작위 95%선": p95, "기준4": c4,
                    "통과 기준 수": n_ok, "통과": n_ok == 4, "다른시장 상세": "; ".join(txt)})
    Rz = pd.DataFrame(res)
    Rz.to_csv(os.path.join(OUT, "candidates.csv"), index=False)
    print("\n=== 후보 판정")
    for _, x in Rz.iterrows():
        print(f"  [{'통과' if x['통과'] else str(x['통과 기준 수']) + '/4'}] {x['설정']}  ({x['고른 이유']})")
        print(f"      학습 {x['학습 CAGR']*100:.1f}%/{x['학습 MDD']*100:.1f}%  검증 {x['검증 CAGR']*100:.1f}%/"
              f"{x['검증 MDD']*100:.1f}% 칼마 {x['검증 칼마']:.2f} (무작위 95%선 {x['무작위 95%선']:.2f})  "
              f"다른시장 {x['기준3 다른시장']}: {x['다른시장 상세']}")

    both = T[T["검증 둘다넘음"]]
    b3 = both[both["다른시장 넘은 수"] >= 3]
    print(f"\n=== 참고(결과 보고): 검증 둘 다 넘음 {len(both)}/{len(T)}, 그중 다른 시장 3곳 이상도 넘음 {len(b3)}")
    for fam, g in T.groupby("묶음"):
        print(f"  {fam}: 검증 둘다 {int(g['검증 둘다넘음'].sum())}/{len(g)}, 다른시장 3곳+ {int((g['다른시장 넘은 수'] >= 3).sum())}")
    for _, x in b3.sort_values("검증 칼마", ascending=False).head(12).iterrows():
        print(f"  {x['설정']}: 검증 {x['검증 CAGR']*100:.1f}%/{x['검증 MDD']*100:.1f}%  학습 {x['학습 CAGR']*100:.1f}%/"
              f"{x['학습 MDD']*100:.1f}%  학습순위 {x['학습 순위(CAGR)']}  다른시장 {x['다른시장 넘은 수']}/4")
    print(f"학습 칼마·검증 칼마 순위 상관 {T['학습 칼마'].rank().corr(T['검증 칼마'].rank()):.2f}")
    print(f"다른 시장 3곳 이상 넘은 설정: {int((T['다른시장 넘은 수'] >= 3).sum())}/{len(T)}")

    passed = Rz[Rz["통과"]]
    if len(passed):
        print("\n>>> 통과(본 뒤 고친 라운드):", passed["설정"].tolist())
    else:
        bc = Rz.sort_values(["통과 기준 수", "검증 칼마"], ascending=False).iloc[0]
        print(f"\n>>> 통과 없음. 가장 가까운 후보: {bc['설정']} ({bc['통과 기준 수']}/4)")
    cv = {"QQQ 계속 보유": hold["QQQ"][0]}
    for nm in Rz["설정"]:
        cv[nm] = curves[nm]
    for nm in b3.sort_values("검증 칼마", ascending=False)["설정"].head(2):
        cv["[결과보고 고름] " + nm] = curves[nm]
    pd.DataFrame({k: v / v.iloc[0] for k, v in cv.items()}).to_csv(os.path.join(OUT, "curves.csv"))
    print("\n저장:", OUT)


if __name__ == "__main__":
    main()
