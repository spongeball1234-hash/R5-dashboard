"""hunt15: 주식만으로 찾기 (연구용 백테스트, 증권사 연결·실거래 없음).

[사용자 조건] 채권·금은 쓰지 않음. 주식(QQQ·주식 ETF·섹터 ETF·나라 ETF, 레버리지 포함)만, 쉬는 날은 현금(3개월 국채 금리).
앞 라운드(hunt12, hunt13)에서 현금 쉼 판(폭락 회피 신호 × 배수 등)은 이미 시험했으니 이번엔 새 방향만 넣음.

[통과 기준] hunt12와 같은 네 가지, 돌리기 전에 고정:
  1. 학습(2000~2014)만으로 고른 후보 (전체 학습 MDD -25/-30/-35% 안 학습 CAGR 1등, 묶음별 -30% 안 1등, 학습 칼마 1등)
  2. 검증(2015~) CAGR > QQQ 보유, MDD도 더 얕음
  3. 다른 시장에서도 통할 것
     - 한 종목 규칙: SPY·IWM·EWJ·EWG 중 3곳 이상에서 2000~ 칼마 > 그 시장 보유
     - 여러 종목 로테이션: 4곳에 같은 규칙을 걸 수 없어서, 미리 정한 대체 기준 = 같은 규칙을 '나라 ETF 묶음'
       (SPY·EWJ·EWG·EWU·EWC·EWA·EWH·EWS·EWQ·EWL·EWP·EWI·EWD·EWN)에 걸었을 때 2000~ 칼마가 그 묶음 균등 보유보다 높을 것.
       (기준이 4곳 중 3곳보다 약하다는 점을 밝혀 둠)
  4. 검증 칼마 > 같은 모양 무작위 규칙 300개의 95% 선(쉬는 자산 현금)

[묶음]
  K 기본 보유 + 눌림 추가 매수: 기본 신호(골든크로스, 둘다, 변동성<25%, 200일선 위, 상대변동성 1.2) × 기본 배수 1.0/1.3/1.5
    × 눌림 신호(IBS<0.2, RSI(2)<10, 더블 7s) × 눌림 때 추가 0.5/1.0배   = 90
  M 섹터 로테이션: 모멘텀 기간(1·3·6·12개월, 3·6·12 평균) × 상위 1~4개 × 필터(없음 / 묶음 균등지수 200일선 / 종목 절대 모멘텀+200일선)
    × 배수 1.0/1.5/2.0   = 180
  N 지수 로테이션(QQQ·SPY·IWM): 모멘텀 기간 5 × 상위 1·2 × 필터 3 × 배수 3   = 90
  P 여러 선 합류 구간 매수, 추세선 상단 매도(사용자 아이디어): 지지 추세선(최근 확인된 저점 두 개), 50·100·200일선,
    피보나치 38.2·50·61.8% 되돌림(최근 N일 고점·저점) 중 m개 이상이 종가 ±tol 안에 겹치고 지지선 위면 매수.
    최근 고점 두 개를 이은 저항 추세선에 닿으면 매도. 손절: 지지선 3% 아래 또는 매수가 -8%, 60일 지나면 정리.
    × 겹침 폭 1·2% × 선 개수 2·3 × 피보 기간 63·126·252 × 꼭지점 확인 5·10일 × 골든크로스 필터 유무 × 배수 1·2   = 96
    꼭지점은 종가로, 확인에 w일이 걸리는 만큼 늦게 씀(미래 정보 없음). 개별 종목 적용은 지금 나스닥100 종목이라 참고만.
  참고(판정 제외): 지금 나스닥100 종목 중 12-1개월 모멘텀 상위 10개(QQQ 200일선 위일 때만). 지금 남은 종목만이라 생존 편향이 커서 판정에서 뺌.
판단은 그날 종가, 체결은 다음 날 종가(IBS·RSI2·더블7s 눌림은 출처처럼 그날 종가). 비용 편도 0.1%, 1배 넘는 부분 연 0.95% 보수와 차입 이자.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import library10 as _L0  # noqa: E402
NDX0 = list(_L0.NDX)   # hunt12가 목록을 비우기 전에 잡아 둠
import hunt12 as H  # noqa: E402
import hunt13 as H3  # noqa: E402
from hunt12 import L, sim, st, segs, signals, rand_single, rand_multi, MKTS, START  # noqa: E402
from library10 import sma, rsi, latch, month_end, F  # noqa: E402

OUT = os.path.join(H.HERE, "results_hunt15")
COUNTRY = ["SPY", "EWJ", "EWG", "EWU", "EWC", "EWA", "EWH", "EWS", "EWQ", "EWL", "EWP", "EWI", "EWD", "EWN"]
SECT = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"]
INDEX3 = ["QQQ", "SPY", "IWM"]
L.FUNDS = ["EWU", "EWC", "EWA", "EWH", "EWS", "EWQ", "EWL", "EWP", "EWI", "EWD", "EWN"]
L.IDX = ["^NDX", "^RUT", "^GSPC", "^IRX", "^TNX", "^VIX", "^VIX3M"]
L.SECT = SECT
FAKE = "--fake" in sys.argv
L.NDX = NDX0[:15] if FAKE else NDX0
NDX_ALL = list(L.NDX)


# ---------------------------------------------------------------- K 묶음
def dips(b):
    c = b.c
    ibs = (c - b.l) / (b.h - b.l).replace(0, np.nan)
    return {"IBS<0.2": latch(ibs < 0.2, ibs > 0.8),
            "RSI2<10": latch(rsi(c, 2) < 10, c > sma(c, 5)),
            "더블7s": latch(c <= c.rolling(7).min(), c >= c.rolling(7).max())}   # 그날 종가 체결 → 밀지 않음


def W_k(sg, dp, mk, base, L0, dip, add):
    on = sg[base]
    pos = on * L0 + on * dp[dip].fillna(0.0) * add
    return pd.DataFrame({mk: pos.fillna(0.0)})


# ---------------------------------------------------------------- P 묶음: 여러 선 합류
_LC = {}


def tl_lines(c, w):
    key = (id(c), w)
    if key in _LC:
        return _LC[key]
    v = c.values.astype(float)
    n = len(v)
    sup = np.full(n, np.nan)
    res = np.full(n, np.nan)
    lows, highs = [], []
    for i in range(n):
        j = i - w
        if j >= w:
            win = v[j - w:j + w + 1]
            if not np.isnan(win).any():
                if v[j] == win.min():
                    lows.append(j)
                if v[j] == win.max():
                    highs.append(j)
        if len(lows) >= 2:
            a, b = lows[-2], lows[-1]
            sup[i] = v[a] + (v[b] - v[a]) / (b - a) * (i - a)
        if len(highs) >= 2:
            a, b = highs[-2], highs[-1]
            res[i] = v[a] + (v[b] - v[a]) / (b - a) * (i - a)
    _LC[key] = (sup, res)
    return sup, res


def conf_pos(c, tol, m, N, w, filt, Lx):
    v = c.values.astype(float)
    sup, res = tl_lines(c, w)
    hi, lo = c.rolling(N).max().values, c.rolling(N).min().values
    lines = [sup, sma(c, 50).values, sma(c, 100).values, sma(c, 200).values]
    for r in (0.382, 0.5, 0.618):
        lines.append(np.where(hi > lo, hi - r * (hi - lo), np.nan))
    with np.errstate(invalid="ignore"):
        cnt = sum(np.nan_to_num(np.abs(x - v) / v <= tol).astype(int) for x in lines)
    gold = (sma(c, 50) > sma(c, 200)).values if filt else np.ones(len(v), bool)
    pos = np.zeros(len(v))
    on, ent, days = False, 0.0, 0
    for i in range(len(v)):
        if np.isnan(v[i]):
            continue
        if on:
            days += 1
            hit_top = not np.isnan(res[i]) and res[i] > ent and v[i] >= res[i] * 0.995
            broke = (not np.isnan(sup[i]) and v[i] < sup[i] * 0.97) or v[i] < ent * 0.92
            if hit_top or broke or days >= 60:
                on = False
        else:
            ok_sup = np.isnan(sup[i]) or v[i] >= sup[i] * (1 - tol)
            if cnt[i] >= m and ok_sup and gold[i]:
                on, ent, days = True, v[i], 0
        pos[i] = Lx if on else 0.0
    return pd.Series(pos, c.index).shift(1).fillna(0.0)


# ---------------------------------------------------------------- 로테이션 (주식만, 쉬면 현금)
def score(Cu, kind):
    if kind == "avg":
        return sum(Cu / Cu.shift(n) - 1 for n in (63, 126, 252)) / 3
    return Cu / Cu.shift(int(kind)) - 1


def ew_index(C, uni):
    r = C[uni].pct_change(fill_method=None)
    return (1 + r.mean(axis=1, skipna=True).fillna(0.0)).cumprod()


def W_rot(C, uni, kind, k, filt, Lx):
    uni = [t for t in uni if t in C]
    sc = score(C[uni], kind)
    ma = C[uni].rolling(200).mean()
    ew = ew_index(C, uni)
    ew_ok = ew > ew.rolling(200).mean()
    me = month_end(C.index)
    W = pd.DataFrame(np.nan, C.index, uni)
    for d in C.index[me]:
        row = pd.Series(0.0, uni)
        x = sc.loc[d].dropna()
        if filt == "묶음200" and not bool(ew_ok.at[d]):
            W.loc[d] = row.values
            continue
        if filt == "절대":
            x = x[(x > 0) & (C.loc[d, x.index] > ma.loc[d, x.index])]
        for t in x.sort_values(ascending=False).index[:k]:
            row[t] = Lx / k
        W.loc[d] = row.values
    return W.ffill().shift(1).fillna(0.0)


def W_ew(C, uni):
    uni = [t for t in uni if t in C]
    me = month_end(C.index)
    av = C[uni].notna()
    W = pd.DataFrame(np.nan, C.index, uni)
    for d in C.index[me]:
        ok = av.loc[d]
        W.loc[d] = (ok / max(ok.sum(), 1)).values
    return W.ffill().shift(1).fillna(0.0)


def W_stock(C):
    cols = [t for t in NDX_ALL if t in C]
    sc = C[cols].shift(21) / C[cols].shift(252) - 1
    q_ok = C["QQQ"] > C["QQQ"].rolling(200).mean()
    me = month_end(C.index)
    W = pd.DataFrame(np.nan, C.index, cols)
    for d in C.index[me]:
        row = pd.Series(0.0, cols)
        x = sc.loc[d].dropna()
        if bool(q_ok.at[d]) and len(x) >= 10:
            for t in x.sort_values(ascending=False).index[:10]:
                row[t] = 0.1
        W.loc[d] = row.values
    return W.ffill().shift(1).fillna(0.0)


def configs15():
    cf = []
    for base in ("골든크로스", "둘다", "변동성<25%", "200일선", "상대변동성 1.2"):
        for L0 in (1.0, 1.3, 1.5):
            for dip in ("IBS<0.2", "RSI2<10", "더블7s"):
                for add in (0.5, 1.0):
                    cf.append(dict(fam="K 기본 보유+눌림 추가", name=f"{base} ×{L0} + {dip} 때 +{add}", kind="k", base=base,
                                   L0=L0, dip=dip, add=add))
    for tol in (0.01, 0.02):
        for m in (2, 3):
            for N in (63, 126, 252):
                for w in (5, 10):
                    for filt in (False, True):
                        for Lx in (1.0, 2.0):
                            cf.append(dict(fam="P 여러 선 합류 매수", kind="conf", tol=tol, m=m, N=N, w=w, filt=filt, L=Lx,
                                           name=f"합류 ±{int(tol*100)}% {m}선 피보{N} 꼭지점{w} {'골든필터 ' if filt else ''}×{Lx}"))
    for fam, uni in (("M 섹터 로테이션", SECT), ("N 지수 로테이션", INDEX3)):
        for kind in ("21", "63", "126", "252", "avg"):
            for k in ((1, 2, 3, 4) if fam.startswith("M") else (1, 2)):
                for filt in ("없음", "묶음200", "절대"):
                    for Lx in (1.0, 1.5, 2.0):
                        lab = {"avg": "3·6·12평균", "21": "1개월", "63": "3개월", "126": "6개월", "252": "12개월"}[kind]
                        cf.append(dict(fam=fam, name=f"{fam[2:]} {lab} 상위{k} 필터{filt} ×{Lx}", kind="rot", uni=uni,
                                       mk=kind, k=k, filt=filt, L=Lx))
    return cf


def main():
    os.makedirs(OUT, exist_ok=True)
    print(__doc__)
    C, R, rf, bars, _, _ = L.prep()
    idx = C.loc[START:].index
    rfv = rf.reindex(idx).fillna(0.0).values
    miss = [t for t in COUNTRY + SECT + INDEX3 if t not in C]
    print("빠진 종목:", miss or "없음")
    cache = {}
    for mk in ["QQQ"] + MKTS:
        s = signals(bars[mk])
        rs, _, _ = H3.rel_signals(bars[mk])
        s.update(rs)
        s["200일선"] = F(bars[mk].c > sma(bars[mk].c, 200)).shift(1).fillna(0.0)
        cache[mk] = (s, dips(bars[mk]))

    def build(cfg, mk="QQQ", uni=None):
        if cfg["kind"] == "k":
            sg, dp = cache[mk]
            return W_k(sg, dp, mk, cfg["base"], cfg["L0"], cfg["dip"], cfg["add"])
        if cfg["kind"] == "conf":
            return pd.DataFrame({mk: conf_pos(bars[mk].c, cfg["tol"], cfg["m"], cfg["N"], cfg["w"], cfg["filt"], cfg["L"])})
        return W_rot(C, uni or cfg["uni"], cfg["mk"], cfg["k"], cfg["filt"], cfg["L"])

    hold = {}
    for mk in ["QQQ"] + MKTS:
        E, _ = sim(pd.DataFrame({mk: pd.Series(1.0, idx)}), R, rfv, idx)
        hold[mk] = (E, segs(E))
    Ecty, _ = sim(W_ew(C, COUNTRY), R, rfv, idx)
    cty_k = st(Ecty)[2]
    qh = hold["QQQ"][1]
    print(f"QQQ 보유: 학습 {qh['학습 CAGR']*100:.1f}%/{qh['학습 MDD']*100:.1f}%, 검증 {qh['검증 CAGR']*100:.1f}%/"
          f"{qh['검증 MDD']*100:.1f}% (칼마 {qh['검증 칼마']:.2f}). 나라 ETF 균등 보유 전체 칼마 {cty_k:.2f}")
    for nm, uni in (("섹터 9개 균등", SECT), ("QQQ·SPY·IWM 균등", INDEX3)):
        E, _ = sim(W_ew(C, uni), R, rfv, idx)
        s = segs(E)
        print(f"  {nm} 보유: 검증 {s['검증 CAGR']*100:.1f}%/{s['검증 MDD']*100:.1f}%")

    cfs = configs15()
    print(f"\n시험할 설정 {len(cfs)}개")
    rows, curves, Ws = [], {}, {}
    for cfg in cfs:
        W = build(cfg)
        E, P = sim(W, R, rfv, idx)
        s = segs(E)
        s["평균 총비중"] = P.sum(1).mean()
        rows.append({"묶음": cfg["fam"], "설정": cfg["name"], **s})
        curves[cfg["name"]] = E
        Ws[cfg["name"]] = cfg
    T = pd.DataFrame(rows)
    T["검증 둘다넘음"] = (T["검증 CAGR"] > qh["검증 CAGR"]) & (T["검증 MDD"] > qh["검증 MDD"])
    T["학습 순위(CAGR)"] = T["학습 CAGR"].rank(ascending=False).astype(int)

    def market_check(cfg):
        if cfg["kind"] in ("k", "conf"):
            ok, txt = 0, []
            for mk in MKTS:
                Em, _ = sim(build(cfg, mk), R, rfv, idx)
                k = st(Em)[2]
                w = k > hold[mk][1]["전체 칼마"]
                ok += int(w)
                txt.append(f"{mk} {k:.2f}/{hold[mk][1]['전체 칼마']:.2f}{'○' if w else '×'}")
            return ok >= 3, f"{ok}/4", "; ".join(txt)
        Em, _ = sim(build(cfg, uni=COUNTRY), R, rfv, idx)
        k = st(Em)[2]
        return k > cty_k, ("나라○" if k > cty_k else "나라×"), f"나라 ETF {k:.2f}/{cty_k:.2f}"

    T["다른시장 통과"] = [market_check(Ws[n])[0] for n in T["설정"]]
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

    rng = np.random.default_rng(15)
    res = []
    for nm, whys in cand.items():
        cfg = Ws[nm]
        r = T[T["설정"] == nm].iloc[0]
        c2 = bool(r["검증 둘다넘음"])
        c3, lab3, txt = market_check(cfg)
        if cfg["kind"] in ("k", "conf"):
            W = build(cfg)
            _, P = sim(W, R, rfv, idx)
            rc = rand_single(rng, idx, R, rfv, P[:, 0].mean(), False)
        else:
            rc = rand_multi(rng, idx, C, R, rfv, [t for t in cfg["uni"] if t in C], cfg["k"], cfg["L"])
        p95 = np.nanquantile(rc, 0.95)
        c4 = r["검증 칼마"] > p95
        n_ok = 1 + int(c2) + int(c3) + int(c4)
        res.append({"설정": nm, "묶음": cfg["fam"], "고른 이유": " / ".join(whys),
                    "학습 CAGR": r["학습 CAGR"], "학습 MDD": r["학습 MDD"], "검증 CAGR": r["검증 CAGR"],
                    "검증 MDD": r["검증 MDD"], "검증 칼마": r["검증 칼마"], "전체 CAGR": r["전체 CAGR"], "전체 MDD": r["전체 MDD"],
                    "기준2 검증 둘다": c2, "기준3 다른시장": lab3, "기준3": c3, "무작위 95%선": p95, "기준4": c4,
                    "통과 기준 수": n_ok, "통과": n_ok == 4, "다른시장 상세": txt})
    Rz = pd.DataFrame(res)
    Rz.to_csv(os.path.join(OUT, "candidates.csv"), index=False)
    print("\n=== 후보 판정")
    for _, x in Rz.iterrows():
        print(f"  [{'통과' if x['통과'] else str(x['통과 기준 수']) + '/4'}] {x['설정']}  ({x['고른 이유']})")
        print(f"      학습 {x['학습 CAGR']*100:.1f}%/{x['학습 MDD']*100:.1f}%  검증 {x['검증 CAGR']*100:.1f}%/"
              f"{x['검증 MDD']*100:.1f}% 칼마 {x['검증 칼마']:.2f} (무작위 95%선 {x['무작위 95%선']:.2f})  "
              f"다른시장 {x['기준3 다른시장']}: {x['다른시장 상세']}")

    both = T[T["검증 둘다넘음"]]
    b3 = both[both["다른시장 통과"]]
    print(f"\n=== 참고(결과 보고): 검증 둘 다 넘음 {len(both)}/{len(T)}, 그중 다른 시장 기준도 통과 {len(b3)}")
    for fam, g in T.groupby("묶음"):
        print(f"  {fam}: {len(g)}개, 검증 둘다 {int(g['검증 둘다넘음'].sum())}, 다른 시장 통과 {int(g['다른시장 통과'].sum())}")
    for _, x in b3.sort_values("검증 칼마", ascending=False).head(10).iterrows():
        print(f"  {x['설정']}: 검증 {x['검증 CAGR']*100:.1f}%/{x['검증 MDD']*100:.1f}%  학습 {x['학습 CAGR']*100:.1f}%/"
              f"{x['학습 MDD']*100:.1f}%  학습순위 {x['학습 순위(CAGR)']}/{len(T)}")
    print(f"학습 칼마·검증 칼마 순위 상관 {T['학습 칼마'].rank().corr(T['검증 칼마'].rank()):.2f}")

    # 참고: 종목 모멘텀 (생존 편향)
    if len([t for t in NDX_ALL if t in C]) >= 10:
        E, _ = sim(W_stock(C), R, rfv, idx)
        s = segs(E)
        print(f"\n[참고, 판정 제외] 지금 나스닥100 종목 모멘텀 상위10(생존 편향): 학습 {s['학습 CAGR']*100:.1f}%/"
              f"{s['학습 MDD']*100:.1f}%  검증 {s['검증 CAGR']*100:.1f}%/{s['검증 MDD']*100:.1f}%")
        pd.DataFrame([{"설정": "나스닥100 현재 종목 모멘텀 상위10 (생존 편향)", **s}]).to_csv(
            os.path.join(OUT, "stock_ref.csv"), index=False)

    # 참고: 합류 매수를 개별 종목에 (학습으로 고른 P 후보 설정 그대로, 생존 편향)
    pc_ = [n for n in Rz["설정"] if Ws[n]["kind"] == "conf"]
    stk = [t for t in NDX_ALL if t in C]
    if pc_ and len(stk) >= 10:
        cfg = Ws[pc_[0]]
        Pm = pd.DataFrame({t: conf_pos(C[t], cfg["tol"], cfg["m"], cfg["N"], cfg["w"], cfg["filt"], 1.0) for t in stk})
        nav = C[stk].notna().sum(axis=1).clip(lower=1)
        Wst = Pm.div(nav, axis=0) * cfg["L"]
        E, _ = sim(Wst, R, rfv, idx)
        s = segs(E)
        Eh, _ = sim(W_ew(C, stk), R, rfv, idx)
        sh = segs(Eh)
        print(f"[참고, 판정 제외] 합류 매수 '{pc_[0]}'를 지금 나스닥100 종목 {len(stk)}개에 균등: 학습 {s['학습 CAGR']*100:.1f}%/"
              f"{s['학습 MDD']*100:.1f}%  검증 {s['검증 CAGR']*100:.1f}%/{s['검증 MDD']*100:.1f}%  "
              f"(같은 종목 균등 보유 검증 {sh['검증 CAGR']*100:.1f}%/{sh['검증 MDD']*100:.1f}%)")
        pd.DataFrame([{"설정": f"합류 매수 종목 적용: {pc_[0]} (생존 편향)", **s},
                      {"설정": "같은 종목 균등 보유 (생존 편향)", **sh}]).to_csv(os.path.join(OUT, "conf_stocks_ref.csv"), index=False)

    passed = Rz[Rz["통과"]]
    if len(passed):
        print("\n>>> 통과:", passed["설정"].tolist())
    else:
        bc = Rz.sort_values(["통과 기준 수", "검증 칼마"], ascending=False).iloc[0]
        print(f"\n>>> 통과 없음. 가장 가까운 후보: {bc['설정']} ({bc['통과 기준 수']}/4)")
    cv = {"QQQ 계속 보유": hold["QQQ"][0]}
    for nm in Rz["설정"]:
        cv[nm] = curves[nm]
    pd.DataFrame({k: v / v.iloc[0] for k, v in cv.items()}).to_csv(os.path.join(OUT, "curves.csv"))
    print("\n저장:", OUT)


if __name__ == "__main__":
    main()
