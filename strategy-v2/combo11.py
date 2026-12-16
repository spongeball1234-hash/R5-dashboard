"""combo11: 지표 이어 붙이기 + 익절·손절 바꾸기 (연구용 백테스트, 증권사 연결 없음).

A) 스토캐스틱 단독 규칙 4개.
B) 큰 흐름 필터 5개 × 진입 신호 11개(겹침 확인 3개 포함) × 청산(익절) 9개 × 손절 6개 = 2970개.
   - 판단은 그날 종가, 매매는 다음 날 시가. 손절·익절 가격은 장중 고가·저가로 확인(같은 날 둘 다면 손절 먼저).
   - 필터가 꺼지면 항상 다음 날 시가에 청산(필터 없음은 제외).
C) 우연 거르기: 학습(2000~2014)으로만 고르고 검증(2015~)에서 확인, 학습 상위 10개를 다른 시장 4곳에서 확인,
   상위 5개는 '진입일만 무작위로 바꾼 판' 200개와 비교(같은 필터·청산·손절, 같은 진입 빈도).
비용 편도 0.1%, 쉬는 돈은 3개월 국채 금리.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import library10 as L  # noqa: E402
from library10 import sma, rsi, vol, atr, ichimoku, seg_stats, pc, F, latch, START, IS_END, OOS_START, COST

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_combo11")
FAKE = "--fake" in sys.argv

# 필요한 자료만 받기
L.FUNDS, L.SECT, L.NDX = [], [], []
L.IDX = ["^NDX", "^RUT", "^GSPC", "^IRX", "^TNX", "^VIX", "^VIX3M"]


# ================================================================ 지표
def ema(c, n):
    return c.ewm(span=n, adjust=False).mean()


def stoch(b, n=14, s=3):
    ll, hh = b.l.rolling(n).min(), b.h.rolling(n).max()
    k = 100 * (b.c - ll) / (hh - ll).replace(0, np.nan)
    sk = k.rolling(s).mean()
    return sk, sk.rolling(s).mean()


def macd(c):
    m = ema(c, 12) - ema(c, 26)
    return m, ema(m, 9)


def trendline_break(b, w=5):
    """내려가는 추세선(확인된 꼭지점 두 개를 이은 선)을 종가가 위로 뚫는 날. 꼭지점은 w일 뒤에야 확인(미래 정보 없음)."""
    h, c = b.h.values, b.c.values
    n = len(c)
    out = np.zeros(n, bool)
    piv = []
    for i in range(n):
        j = i - w
        if j >= w and not np.isnan(h[j]):
            win = h[j - w:j + w + 1]
            if not np.isnan(win).any() and h[j] == win.max():
                piv.append(j)
        if len(piv) >= 2 and i > 0:
            p1, p2 = piv[-2], piv[-1]
            if h[p2] < h[p1]:
                sl = (h[p2] - h[p1]) / (p2 - p1)
                lv, lv0 = h[p2] + sl * (i - p2), h[p2] + sl * (i - 1 - p2)
                if c[i] > lv and c[i - 1] <= lv0:
                    out[i] = True
    return pd.Series(out, b.c.index)


def within(s, k):
    return s.astype(float).rolling(k, min_periods=1).max() > 0


def indicators(b):
    c = b.c
    sk, sd = stoch(b)
    m, ms = macd(c)
    x = {}
    x["filters"] = {
        "없음": pd.Series(True, c.index),
        "200일선 위": c > sma(c, 200),
        "골든크로스": sma(c, 50) > sma(c, 200),
        "일목 구름 위": ichimoku(b) > 0,
        "둘 다(고점·변동성)": (vol(c) < 0.20) & (c >= c.rolling(252).max() * 0.85),
    }
    st_up = (sk > sd) & (sk.shift(1) <= sd.shift(1)) & (sk.shift(1) < 20)
    mc_up = (m > ms) & (m.shift(1) <= ms.shift(1))
    e20 = ema(c, 20)
    don = c > b.h.rolling(20).max().shift(1)
    tl = trendline_break(b)
    r2 = rsi(c, 2) < 10
    x["entries"] = {
        "RSI(2)<10": r2,
        "스토캐스틱 20 아래 상향 교차": st_up,
        "MACD 상향 교차": mc_up,
        "20일 지수이평 되찾기": (c.shift(1) < e20.shift(1)) & (c > e20),
        "20일 신고가 돌파": don,
        "볼린저 하단 아래": c < sma(c, 20) - 2 * c.rolling(20).std(),
        "IBS<0.2": ((c - b.l) / (b.h - b.l).replace(0, np.nan)) < 0.2,
        "추세선 돌파": tl,
        "RSI(2) 뒤 3일 안 스토캐스틱 교차": st_up & within(r2, 3),
        "MACD 교차 + 5일 안 신고가": (mc_up & within(don, 5)) | (don & within(mc_up, 5)),
        "추세선 돌파 + MACD 양수": tl & (m > ms),
    }
    x["e20"], x["s5"], x["atr"] = e20, sma(c, 5), atr(b, 14)
    x["lo10"] = b.l.rolling(10).min()
    x["sk"], x["sd"] = sk, sd
    return x


XMODES = ["5일선 위 마감(Connors)", "익절 +5%", "익절 +10%", "익절 +20%", "2R 절반 익절 후 20일 지수이평 추적",
          "ATR 3배 추적", "20일 지수이평 아래 마감", "10일 보유", "20일 보유"]
SMODES = ["손절 없음", "손절 -5%", "손절 -8%", "ATR 2배 손절", "전저점(10일) 손절", "10일 지나도 손실이면 청산"]


# ================================================================ 매매 엔진 (한 번에 한 포지션)
def tsim(b, x, ent, filt, xm, sm, rf, regime=True):
    o, h, l, c = (np.asarray(v, float) for v in (b.o, b.h, b.l, b.c))
    e20, s5, at, lo10 = (np.asarray(x[k], float) for k in ("e20", "s5", "atr", "lo10"))
    ent = np.asarray(ent, bool)
    filt = np.asarray(filt, bool)
    rfv = np.asarray(rf.reindex(b.c.index).fillna(0.0), float) / 252
    idx = b.c.index
    i0 = int(np.searchsorted(idx.values, np.datetime64(START)))
    n = len(c)
    eq = np.empty(n)
    eq[:i0] = 1.0
    cash, units = 1.0, 0.0
    pend_in = pend_out = False
    epx = stop = tp = hc = R = 0.0
    held, half, cost_basis, proceeds, tin = 0, False, 0.0, 0.0, 0
    trades = []
    inpos = np.zeros(n, bool)

    def close_trade(px, frac=1.0):
        nonlocal cash, units, proceeds
        q = units * frac
        cash += q * px * (1 - COST)
        proceeds += q * px * (1 - COST)
        units -= q

    for i in range(i0, n):
        cash *= 1 + rfv[i - 1]
        if pend_out and units > 0:
            close_trade(o[i])
            trades.append((idx[tin], proceeds / cost_basis - 1))
            units = 0.0
        pend_out = False
        if pend_in and units == 0 and not np.isnan(o[i]):
            epx = o[i]
            cost_basis = cash
            units = cash * (1 - COST) / epx
            cash, proceeds = 0.0, 0.0
            tin, held, half, hc = i, 0, False, epx
            a = at[i - 1] if not np.isnan(at[i - 1]) else epx * 0.02
            stop = {1: epx * 0.95, 2: epx * 0.92, 3: epx - 2 * a, 4: lo10[i - 1]}.get(sm, 0.0)
            if sm == 4 and (np.isnan(stop) or stop >= epx):
                stop = epx - 2 * a
            R = (epx - stop) if stop > 0 else 2 * a
            tp = {1: epx * 1.05, 2: epx * 1.10, 3: epx * 1.20, 4: epx + 2 * R}.get(xm, 0.0)
        pend_in = False
        if units > 0:
            if stop > 0 and l[i] <= stop:
                close_trade(min(o[i], stop))
                trades.append((idx[tin], proceeds / cost_basis - 1))
                units = 0.0
            elif tp > 0 and h[i] >= tp:
                px = max(o[i], tp)
                if xm == 4 and not half:
                    close_trade(px, 0.5)
                    half, tp, stop = True, 0.0, max(stop, epx)
                else:
                    close_trade(px)
                    trades.append((idx[tin], proceeds / cost_basis - 1))
                    units = 0.0
        if units > 0:
            held += 1
            hc = max(hc, c[i])
            if xm == 5 and not np.isnan(at[i]):
                stop = max(stop, hc - 3 * at[i])
            ex = False
            if regime and not filt[i]:
                ex = True
            if xm == 0 and c[i] > s5[i]:
                ex = True
            if (xm == 6 or (xm == 4 and half)) and c[i] < e20[i]:
                ex = True
            if xm == 7 and held >= 10:
                ex = True
            if xm == 8 and held >= 20:
                ex = True
            if sm == 5 and held >= 10 and c[i] < epx:
                ex = True
            pend_out = ex
        elif ent[i] and filt[i]:
            pend_in = True
        inpos[i] = units > 0
        eq[i] = cash + units * c[i]
    if units > 0:
        trades.append((idx[tin], (proceeds + units * c[-1] * (1 - COST)) / cost_basis - 1))
    return pd.Series(eq, idx), pd.Series(inpos, idx), trades


def tstats(E, inpos, trades, a, b):
    s = seg_stats(E.loc[a:b])
    tr = [r for d, r in trades if (a is None or d >= pd.Timestamp(a)) and (b is None or d <= pd.Timestamp(b))]
    s["매매수"] = len(tr)
    s["투자비중"] = inpos.loc[a:b].mean()
    if len(tr) >= 3:
        w = [r for r in tr if r > 0]
        lo = [r for r in tr if r <= 0]
        s["승률"] = len(w) / len(tr)
        s["손익비"] = np.mean(w) / abs(np.mean(lo)) if w and lo else np.nan
    return s


def segs(E, inpos, trades):
    return {"학습": tstats(E, inpos, trades, START, IS_END), "검증": tstats(E, inpos, trades, OOS_START, None),
            "전체": tstats(E, inpos, trades, START, None)}


def hold_stats(b, rf):
    E, _ = L.vsim(b.c.pct_change().fillna(0.0), pd.Series(1.0, b.c.index), rf)
    return {k: seg_stats(E.loc[a:z]) for k, a, z in (("학습", START, IS_END), ("검증", OOS_START, None), ("전체", START, None))}


def main():
    os.makedirs(OUT, exist_ok=True)
    L.FAKE = FAKE
    C, R, rf, bars, un, raw = L.prep()
    b = bars["QQQ"]
    X = {t: indicators(bars[t]) for t in bars}
    x = X["QQQ"]
    H = hold_stats(b, rf)
    print("=== QQQ 보유: 학습 %s/%s, 검증 %s/%s, 전체 %s/%s" % (
        pc(H["학습"]["CAGR"]), pc(H["학습"]["MDD"]), pc(H["검증"]["CAGR"]), pc(H["검증"]["MDD"]),
        pc(H["전체"]["CAGR"]), pc(H["전체"]["MDD"])))

    # ---- A) 스토캐스틱 단독
    print("\n=== A) 스토캐스틱 단독 (판단 종가, 다음 날 종가 매매)")
    sk, sd = x["sk"], x["sd"]
    r = b.c.pct_change().fillna(0.0)
    A = {
        "스토캐스틱 %K > %D 동안 보유": F(sk > sd),
        "20 아래 상향 교차 매수, 80 위 하향 교차 매도": latch((sk > sd) & (sk.shift(1) < 20) & (sk.shift(1) <= sd.shift(1)),
                                                 (sk < sd) & (sk.shift(1) > 80) & (sk.shift(1) >= sd.shift(1))),
        "%K > 50 동안 보유": F(sk > 50),
        "20/80 교차 + 200일선 위만": latch((sk > sd) & (sk.shift(1) < 20) & (sk.shift(1) <= sd.shift(1)) & (b.c > sma(b.c, 200)),
                                     ((sk < sd) & (sk.shift(1) > 80)) | (b.c < sma(b.c, 200))),
    }
    rowsA = []
    for nm, w in A.items():
        E, p = L.vsim(r, w, rf)
        ss = {k: seg_stats(E.loc[a:z], p.loc[a:z]) for k, a, z in (("학습", START, IS_END), ("검증", OOS_START, None), ("전체", START, None))}
        print(f"  {nm}: 학습 {pc(ss['학습']['CAGR'])}/{pc(ss['학습']['MDD'])} | 검증 {pc(ss['검증']['CAGR'])}/{pc(ss['검증']['MDD'])} "
              f"승률 {pc(ss['검증']['승률'])} 매매 {ss['검증']['매매수']} | 전체 {pc(ss['전체']['CAGR'])}/{pc(ss['전체']['MDD'])}")
        rowsA.append({"전략": nm, **{f"{k} {m}": ss[k][m] for k in ss for m in ("CAGR", "MDD", "칼마", "승률", "손익비", "매매수")}})
    pd.DataFrame(rowsA).to_csv(os.path.join(OUT, "stoch.csv"), index=False, encoding="utf-8-sig")

    # ---- B) 조합 격자
    print("\n=== B) 필터 × 진입 × 익절 × 손절")
    rows, curves = [], {}
    for fn, fl in x["filters"].items():
        for en, es in x["entries"].items():
            for xm, xn in enumerate(XMODES):
                for sm, sn in enumerate(SMODES):
                    E, ip, tr = tsim(b, x, es.fillna(False), fl.fillna(False), xm, sm, rf, regime=(fn != "없음"))
                    S = segs(E, ip, tr)
                    row = {"필터": fn, "진입": en, "익절": xn, "손절": sn, "xm": xm, "sm": sm}
                    for k in S:
                        for m in ("CAGR", "MDD", "칼마", "승률", "손익비", "매매수", "투자비중"):
                            row[f"{k} {m}"] = S[k][m]
                    rows.append(row)
    D = pd.DataFrame(rows)
    N = len(D)
    for k in ("학습", "검증", "전체"):
        D[f"{k} 둘다넘음"] = (D[f"{k} CAGR"] > H[k]["CAGR"]) & (D[f"{k} MDD"] > H[k]["MDD"])
        D[f"{k} 칼마넘음"] = D[f"{k} 칼마"] > H[k]["칼마"]
    D["학습 순위"] = D["학습 칼마"].where(D["학습 매매수"] >= 15).rank(ascending=False)
    D["검증 순위"] = D["검증 칼마"].rank(ascending=False)
    print(f"  시험한 조합 {N}개 (학습 매매 15번 이상인 것 {int(D['학습 순위'].notna().sum())}개만 고를 수 있음)")
    for k in ("학습", "검증", "전체"):
        print(f"  {k}에서 QQQ를 수익·낙폭 둘 다 넘은 조합: {int(D[f'{k} 둘다넘음'].sum())}개 ({D[f'{k} 둘다넘음'].mean()*100:.1f}%), "
              f"칼마만 넘은 조합 {int(D[f'{k} 칼마넘음'].sum())}개")
    both = D[D["학습 둘다넘음"] & D["검증 둘다넘음"]]
    print(f"  학습·검증 둘 다에서 둘 다 넘은 조합: {len(both)}개")
    print(f"  학습 칼마 순위와 검증 칼마 순위 상관: {D[['학습 칼마', '검증 칼마']].corr(method='spearman').iloc[0, 1]:.2f}")

    print("\n  익절 방식별 평균(모든 필터·진입·손절 평균): 학습 칼마 / 검증 칼마 / 검증 연수익 / 검증 낙폭 / 검증 승률")
    for col in ("익절", "손절", "필터", "진입"):
        g = D.groupby(col)[["학습 칼마", "검증 칼마", "검증 CAGR", "검증 MDD", "검증 승률", "검증 매매수"]].median()
        print(f"  -- {col}별 (중앙값)")
        for nm, rr in g.sort_values("검증 칼마", ascending=False).iterrows():
            print(f"     {nm}: {rr['학습 칼마']:.2f} / {rr['검증 칼마']:.2f} / {pc(rr['검증 CAGR'])} / {pc(rr['검증 MDD'])} / "
                  f"{pc(rr['검증 승률'])} / 매매 {rr['검증 매매수']:.0f}")
        g.to_csv(os.path.join(OUT, f"by_{col}.csv"), encoding="utf-8-sig")

    # ---- C) 학습으로 고른 상위 10
    keycols = ["학습 CAGR", "학습 MDD", "검증 CAGR", "검증 MDD", "학습 매매수"]
    U = D.round({k: 5 for k in keycols}).drop_duplicates(subset=keycols)
    print(f"\n  결과가 서로 다른 조합 {len(U)}개 (손절·익절이 한 번도 안 걸려 같은 결과가 나온 조합은 하나로 셈)")
    elig = U[U["학습 순위"].notna()]
    top = elig.sort_values("학습 칼마", ascending=False).head(10).copy()
    top["고른 기준"] = "학습 칼마"
    top2 = elig[elig["학습 MDD"] > -0.30].sort_values("학습 CAGR", ascending=False).head(5).copy()
    top2["고른 기준"] = "학습 연수익(낙폭 30% 이내)"
    top = pd.concat([top, top2[~top2.index.isin(top.index)]])
    print("\n=== C) 학습으로 고른 조합: 칼마 상위 10 + 연수익 상위 5 (검증 순위는 전체 %d개 중)" % N)
    mk_rows = []
    for j, (ii, rr) in enumerate(top.iterrows()):
        wins = []
        for t in ("SPY", "IWM", "EWJ", "EWG"):
            if t not in bars:
                continue
            xt = X[t]
            E, ip, tr = tsim(bars[t], xt, xt["entries"][rr["진입"]].fillna(False), xt["filters"][rr["필터"]].fillna(False),
                             rr["xm"], rr["sm"], rf, regime=(rr["필터"] != "없음"))
            sf = seg_stats(E.loc[START:])
            hf = hold_stats(bars[t], rf)["전체"]
            wins.append(sf["칼마"] > hf["칼마"])
        top.loc[ii, "다른 시장"] = f"{sum(wins)}/{len(wins)}"
        print(f"  {j+1}. ({rr['고른 기준']}) [{rr['필터']}] {rr['진입']} / {rr['익절']} / {rr['손절']}: 학습 {pc(rr['학습 CAGR'])}/{pc(rr['학습 MDD'])} "
              f"매매 {rr['학습 매매수']:.0f} | 검증 {pc(rr['검증 CAGR'])}/{pc(rr['검증 MDD'])} 승률 {pc(rr['검증 승률'])} "
              f"손익비 {rr['검증 손익비']:.2f} 매매 {rr['검증 매매수']:.0f} | 검증 순위 {rr['검증 순위']:.0f} | "
              f"전체 {pc(rr['전체 CAGR'])}/{pc(rr['전체 MDD'])} | 다른 시장 {top.loc[ii, '다른 시장']}")

    # 진입일만 무작위로 바꾼 판과 비교 (상위 5)
    print("\n  진입일만 무작위로 바꾼 판 200개와 비교 (같은 필터·익절·손절, 같은 진입 빈도)")
    rng = np.random.default_rng(7)
    NR = 40 if FAKE else 200
    for j, (ii, rr) in enumerate(pd.concat([top.head(5), top[top['고른 기준'] != '학습 칼마'].head(3)]).iterrows()):
        es = x["entries"][rr["진입"]].fillna(False)
        fl = x["filters"][rr["필터"]].fillna(False)
        pe = es.loc[START:].mean()
        sims = []
        for _ in range(NR):
            re = pd.Series(rng.random(len(es)) < pe, es.index)
            E, ip, tr = tsim(b, x, re, fl, rr["xm"], rr["sm"], rf, regime=(rr["필터"] != "없음"))
            sims.append((seg_stats(E.loc[START:IS_END])["칼마"], seg_stats(E.loc[OOS_START:])["칼마"]))
        sims = np.array(sims)
        pi = (sims[:, 0] < rr["학습 칼마"]).mean()
        po = (sims[:, 1] < rr["검증 칼마"]).mean()
        top.loc[ii, "무작위 진입보다 나은 비율(학습)"] = pi
        top.loc[ii, "무작위 진입보다 나은 비율(검증)"] = po
        print(f"  {j+1}. 학습 칼마 {rr['학습 칼마']:.2f}는 무작위 진입의 {pi*100:.0f}%보다 높음, 검증 칼마 {rr['검증 칼마']:.2f}는 {po*100:.0f}%보다 높음 "
              f"(무작위 진입 검증 칼마 중앙값 {np.nanmedian(sims[:, 1]):.2f})")
    top.to_csv(os.path.join(OUT, "top10.csv"), index=False, encoding="utf-8-sig")

    # 참고: 뒤늦게(검증 성적으로) 고른 1등
    best_oos = D.sort_values("검증 칼마", ascending=False).iloc[0]
    print(f"\n  참고(뒤늦게 고름): 검증 1등 [{best_oos['필터']}] {best_oos['진입']} / {best_oos['익절']} / {best_oos['손절']}: "
          f"학습 {pc(best_oos['학습 CAGR'])}/{pc(best_oos['학습 MDD'])} 순위 {best_oos['학습 순위']}, "
          f"검증 {pc(best_oos['검증 CAGR'])}/{pc(best_oos['검증 MDD'])}")
    if len(both):
        print("  학습·검증 둘 다 넘은 조합 목록:")
        for _, rr in both.sort_values("학습 칼마", ascending=False).head(15).iterrows():
            print(f"   [{rr['필터']}] {rr['진입']} / {rr['익절']} / {rr['손절']}: 학습 {pc(rr['학습 CAGR'])}/{pc(rr['학습 MDD'])} "
                  f"검증 {pc(rr['검증 CAGR'])}/{pc(rr['검증 MDD'])} 매매 {rr['검증 매매수']:.0f}")

    # 곡선 저장: 학습 1~3등
    for j, (ii, rr) in enumerate(top.head(3).iterrows()):
        E, ip, tr = tsim(b, x, x["entries"][rr["진입"]].fillna(False), x["filters"][rr["필터"]].fillna(False),
                         rr["xm"], rr["sm"], rf, regime=(rr["필터"] != "없음"))
        curves[f"학습 {j+1}등"] = E.loc[START:]
    Eh, _ = L.vsim(r, pd.Series(1.0, r.index), rf)
    curves["QQQ 계속 보유"] = Eh
    pd.DataFrame(curves).to_csv(os.path.join(OUT, "curves.csv"), encoding="utf-8-sig")
    D.to_csv(os.path.join(OUT, "grid.csv"), index=False, encoding="utf-8-sig")
    print("저장:", OUT)


if __name__ == "__main__":
    main()
