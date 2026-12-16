"""진화 3단계: 고친 눌림목(1차 판)을 TQQQ와 떼어 종목에서 계속 다듬기. 연구용, 실거래·증권사 연결 없음.

미리 정한 후보만 시험하고, 고르기는 학습 구간(2005~2014) 숫자로만. 검증 구간(2015~)은 고른 뒤에 봄.
1단계 (이익 키우기): 1차 판은 이긴 매매를 너무 일찍 판다는 의심.
   a) 그대로  b) 절반 익절 뒤 9EMA 대신 21EMA로 따라가기  c) 21EMA 25% 넘게 뜨면 파는 규칙 없애기  d) b+c
   학습 구간 연수익(CAGR)이 가장 높은 판.
2단계 (노는 돈): 평균 투자 비중이 낮아 대부분 현금(단기금리)으로 쉬고 있음.
   a) 남는 돈은 현금  b) 남는 돈은 QQQ가 200일선 위일 때 QQQ에 둠(이틀 전 종가 신호, 바꿀 때 비용 0.1%)
   학습 구간 연수익이 높은 판.
3단계 (크기): 한 번 위험 0.5% vs 1%. 학습 구간 연수익/최대낙폭(칼마)이 높은 판.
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

COST = RI.COST


def bt(A, rf, Mk, qret, start, end=None, risk=0.005, trail="e9", trim=True, idle="rf", dbg=None):
    O, H, L, C, S = A["O"], A["H"], A["L"], A["C"], A["S"]
    E9, E21, R3, idx = A["E9"], A["E21"], A["R3"], A["idx"]
    ATR = A["ATR"]
    rfd = (rf.reindex(idx).ffill().fillna(0) / 252).to_numpy()
    qr = qret.reindex(idx).fillna(0).to_numpy()
    mk = Mk.reindex(idx).ffill()
    reg = mk["up200"].fillna(False).to_numpy(bool)
    first = idx.searchsorted(pd.Timestamp(start))
    last = len(idx) if end is None else idx.searchsorted(pd.Timestamp(end), side="right")
    cash, pos, sell_next, trades = 1.0, {}, set(), []
    curve = np.full(len(idx), np.nan)
    expo = np.full(len(idx), np.nan)

    def close_part(k, frac, px, why, i):
        nonlocal cash
        p_ = pos[k]
        sh = p_["sh"] * frac
        cash += sh * px * (1 - COST)
        p_["realized"] += sh * (px * (1 - COST) - p_["entry"] * (1 + COST))
        p_["sh"] -= sh
        if p_["sh"] <= 1e-12:
            rc = p_["sh0"] * (p_["entry"] - p_["stop0"])
            trades.append({"date": p_["d0"], "tick": p_["tick"], "pnl": p_["realized"] / (p_["sh0"] * p_["entry"]),
                           "R": p_["realized"] / rc if rc > 0 else np.nan, "exit": why, "days": i - p_["i0"]})
            del pos[k]

    for i in range(first, last):
        for k in list(sell_next):
            if k in pos and not np.isnan(O[i, k]):
                close_part(k, 1.0, O[i, k], pos[k].get("why", "ema"), i)
        sell_next = set()
        for k in list(pos):
            p_ = pos[k]
            if np.isnan(L[i, k]) or p_["i0"] == i:
                continue
            if L[i, k] <= p_["stop"]:
                close_part(k, 1.0, min(O[i, k], p_["stop"]), "be" if p_["half"] else "stop", i)
                continue
            tgt = p_["entry"] + 3.0 * p_["R"]
            if not p_["half"] and H[i, k] >= tgt:
                close_part(k, 0.5, max(O[i, k], tgt), "3R", i)
                if k in pos:
                    pos[k]["half"] = True
                    pos[k]["stop"] = max(pos[k]["stop"], pos[k]["entry"])
        if i >= 1 and reg[i - 1]:
            cands = sorted(np.where(S[i - 1])[0], key=lambda k: -np.nan_to_num(R3[i - 1, k]))
            for k in cands:
                if k in pos or np.isnan(O[i, k]):
                    continue
                trig = H[i - 1, k]
                if not C[i, k] > trig:
                    continue
                px = C[i, k]
                stop = max(px - 1.5 * ATR[i - 1, k], px * 0.90)
                Rps = px - stop
                if not Rps > 0:
                    continue
                eqv = cash + sum(p["sh"] * C[i - 1, kk] for kk, p in pos.items() if not np.isnan(C[i - 1, kk]))
                sh = eqv * risk / Rps
                if sh * px * (1 + COST) > cash:
                    sh = cash / (px * (1 + COST))
                if sh * px < eqv * 0.01:
                    continue
                cash -= sh * px * (1 + COST)
                pos[k] = {"sh": sh, "sh0": sh, "entry": px, "stop": stop, "stop0": stop, "R": Rps,
                          "half": False, "realized": 0.0, "i0": i, "d0": idx[i], "tick": A["cols"][k]}
        # 노는 돈
        c_pre = cash
        if idle == "qqq" and i >= 2:
            on, was = reg[i - 2], (reg[i - 3] if i >= 3 else reg[i - 2])
            if on != was:
                cash *= 1 - COST
            cash *= 1 + (qr[i] if on else rfd[i])
        else:
            cash *= 1 + rfd[i]
        val = cash
        inv = 0.0
        for k, p_ in pos.items():
            ck = C[i, k]
            if np.isnan(ck):
                continue
            val += p_["sh"] * ck
            inv += p_["sh"] * ck
            if p_["half"]:
                out, why = (ck < E9[i, k], "ema9") if trail == "e9" else (ck < E21[i, k], "ema21")
            else:
                out, why = ck < E21[i, k], "ema21"
            if trim and ck > E21[i, k] * 1.25:
                out, why = True, "extended"
            if out:
                sell_next.add(k)
                p_["why"] = why
        curve[i] = val
        if dbg is not None:
            dbg.append((idx[i], c_pre, cash - c_pre, val, inv, len(pos)))
        expo[i] = inv / val if val > 0 else np.nan
    for k in list(pos):
        j = last - 1
        close_part(k, 1.0, C[j, k] if not np.isnan(C[j, k]) else pos[k]["entry"], "end", j)
    return pd.Series(curve, index=idx).dropna(), pd.DataFrame(trades), pd.Series(expo, index=idx).dropna()


def run_seg(nm, A, rf, Mk, qret, kw, rows, step):
    eq, t, ex = bt(A, rf, Mk, qret, RI.S_IS[0], None, **kw)
    res = {}
    for seg, (a, b) in (("학습 2005~2014", RI.S_IS), ("검증 2015~", RI.S_OOS)):
        s = RI.line(f"[{step}] {nm} {seg}", eq, t, a, b)
        e = ex.loc[a:b].mean() if b else ex.loc[a:].mean()
        print(f"      평균 종목 투자 비중 {e*100:.0f}%")
        rows.append({"단계": step, "판": nm, "구간": seg, "종목비중": e, **s})
        res[seg] = s
    yrs = eq.groupby(eq.index.year).last() / eq.groupby(eq.index.year).first() - 1
    print("      연도별:", " ".join(f"{y}:{v*100:.0f}%" for y, v in yrs.items()))
    return res, eq, t


def main():
    out = os.path.join(HERE, "results_evolve")
    os.makedirs(out, exist_ok=True)
    raw = V.fetch(False)
    D = V.build(raw)
    D, ftds, w_ftd, Mk = RI.market(D, RI.load_ix())
    P = F.load_stocks(F.universe())
    rf = D["rf"]
    qret = D["qc"].pct_change()
    A = RI.luk_prep(P)
    rows = []
    IS = "학습 2005~2014"

    print("=== 1단계: 이익 키우기 (청산 규칙)")
    c1 = {"a 그대로(1차 판)": {}, "b 절반 뒤 21EMA로 따라가기": {"trail": "e21"},
          "c 25% 과열 매도 없앰": {"trim": False}, "d b+c": {"trail": "e21", "trim": False}}
    r1 = {nm: run_seg(nm, A, rf, Mk, qret, kw, rows, "1단계")[0] for nm, kw in c1.items()}
    pick1 = max(r1, key=lambda n: r1[n][IS]["CAGR"])
    kw1 = c1[pick1]
    print(f"  → 학습 구간으로 고른 판: {pick1}")

    print("=== 2단계: 노는 돈")
    c2 = {"a 남는 돈 현금": {**kw1}, "b 남는 돈 QQQ(200일선 위일 때)": {**kw1, "idle": "qqq"}}
    r2 = {nm: run_seg(nm, A, rf, Mk, qret, kw, rows, "2단계")[0] for nm, kw in c2.items()}
    pick2 = max(r2, key=lambda n: r2[n][IS]["CAGR"])
    kw2 = c2[pick2]
    print(f"  → 학습 구간으로 고른 판: {pick2}")

    print("=== 3단계: 크기")
    c3 = {"a 위험 0.5%": {**kw2}, "b 위험 1%": {**kw2, "risk": 0.01}}
    r3 = {}
    for nm, kw in c3.items():
        r3[nm], eq, t = run_seg(nm, A, rf, Mk, qret, kw, rows, "3단계")
        t.to_csv(os.path.join(out, f"trades_3_{nm[0]}.csv"), index=False)
    pick3 = max(r3, key=lambda n: r3[n][IS]["CAGR"] / abs(r3[n][IS]["MDD"]))
    print(f"  → 학습 구간 칼마로 고른 판: {pick3}")

    print("=== 비교: QQQ 200일선 위에서만 보유(종목 매매 없음)")
    on = Mk["up200"].reindex(D.index).fillna(False).shift(2).fillna(False)
    sw = on.astype(int).diff().abs().fillna(0)
    r = np.where(on, qret.fillna(0), D["rf"].fillna(0) / 252) - sw * COST
    eqq = pd.Series((1 + r).cumprod(), index=D.index)
    q = D["qc"]
    for seg, (a, b) in (("학습 2005~2014", RI.S_IS), ("검증 2015~", RI.S_OOS)):
        s1 = RI.seg_stats(eqq, a, b)
        s2 = RI.seg_stats(q, a, b)
        print(f"  QQQ 200일선 타이밍 {seg}: CAGR {RI.pc(s1['CAGR'])} MDD {RI.pc(s1['MDD'])}")
        print(f"  QQQ 계속 보유 {seg}: CAGR {RI.pc(s2['CAGR'])} MDD {RI.pc(s2['MDD'])}")
        rows.append({"단계": "비교", "판": "QQQ 200일선 타이밍", "구간": seg, **s1})
        rows.append({"단계": "비교", "판": "QQQ 계속 보유", "구간": seg, **s2})
    pd.DataFrame(rows).to_csv(os.path.join(out, "evolve3.csv"), index=False)
    print("고른 판:", pick1, "|", pick2, "|", pick3)


if __name__ == "__main__":
    main()
