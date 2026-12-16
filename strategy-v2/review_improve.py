"""매매 복기 → 약점 보강 → 학습/검증 구간 분리 확인. 연구용, 실거래·증권사 연결 없음.

원칙
- 복기와 규칙 고르기는 학습 구간 거래만 봄. 검증 구간 숫자는 고른 다음에만 계산.
  종목 전략: 학습 2005~2014, 검증 2015~. 지수(QQQ/TQQQ): 학습 ~2012, 검증 2013~ (앞선 비교와 같게).
  SOXL 1시간봉: 앞 절반 학습, 뒤 절반 검증.
- 후보 규칙은 복기 전에 미리 정한 몇 개뿐(격자를 크게 돌리지 않음). 학습 구간 연수익(CAGR)이 가장 좋은 판을 고름.
- 비용 편도 0.1% (SOXL은 0.05%, 앞 검증과 같게). 종목 범위는 지금의 S&P500+나스닥100(생존 편향 있음).
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ftd_test as F  # noqa: E402
import luk_pullback as LK  # noqa: E402
import v2_backtest as V  # noqa: E402

OUT = os.path.join(HERE, "results_review")
COST = 0.001
S_IS = ("2005-01-01", "2014-12-31")
S_OOS = ("2015-01-01", None)
X_IS = (None, "2012-12-31")
X_OOS = ("2013-01-01", None)


def pc(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x*100:.1f}%"


def seg_stats(eq, a, b):
    x = eq.loc[a:b]
    if len(x) < 20:
        return {}
    x = x / x.iloc[0]
    yrs = (x.index[-1] - x.index[0]).days / 365.25
    return {"CAGR": x.iloc[-1] ** (1 / yrs) - 1, "MDD": (x / x.cummax() - 1).min()}


def tr_stats(t, a=None, b=None, col="pnl"):
    if len(t) and a is not None:
        m = t.date >= pd.Timestamp(a)
        if b is not None:
            m &= t.date <= pd.Timestamp(b)
        t = t[m]
    if not len(t):
        return {"매매수": 0}
    w, l = t[t[col] > 0][col], t[t[col] <= 0][col]
    return {"매매수": len(t), "승률": len(w) / len(t), "평균이익": w.mean(), "평균손실": l.mean(),
            "손익비": w.mean() / -l.mean() if len(w) and len(l) else np.nan,
            "이익팩터": w.sum() / -l.sum() if len(l) and l.sum() < 0 else np.nan}


def line(name, eq, t, a, b, col="pnl"):
    s = {**seg_stats(eq, a, b), **tr_stats(t, a, b, col)}
    keys = ["CAGR", "MDD", "매매수", "승률", "평균이익", "평균손실", "손익비", "이익팩터"]
    txt = "  ".join(f"{k} {s[k]:.2f}" if k in ("손익비", "이익팩터") and k in s and not pd.isna(s[k])
                    else (f"{k} {s[k]}" if k == "매매수" else f"{k} {pc(s.get(k))}") for k in keys if k in s)
    print(f"  {name}: {txt}")
    return s


def review(t, feats, a, b, col="R"):
    """학습 구간 거래를 특징별 5등분(참/거짓은 2묶음)해서 승률·평균 손익."""
    t = t[(t.date >= pd.Timestamp(a)) & (t.date <= pd.Timestamp(b))]
    print(f"  복기 대상: 학습 구간 거래 {len(t)}건, 평균 {col} {t[col].mean():.3f}")
    rows = []
    for f in feats:
        x = t[f]
        if x.dropna().nunique() <= 2:
            g = x
        else:
            try:
                g = pd.qcut(x, 5, duplicates="drop")
            except ValueError:
                continue
        s = t.groupby(g, observed=True)[col].agg(["count", "mean", lambda v: (v > 0).mean()])
        s.columns = ["건수", "평균", "승률"]
        print(f"   [{f}]")
        for k, r in s.iterrows():
            print(f"     {str(k):>28}  건수 {int(r['건수']):5d}  승률 {r['승률']*100:5.1f}%  평균 {r['평균']:+.3f}")
            rows.append({"특징": f, "구간": str(k), **r.to_dict()})
    if "exit" in t:
        s = t.groupby("exit")[col].agg(["count", "mean"])
        print("   [청산 이유]")
        for k, r in s.iterrows():
            print(f"     {k:>28}  건수 {int(r['count']):5d}  평균 {r['mean']:+.3f}")
    return pd.DataFrame(rows)


# ───────────────────────── 시장 상태 ─────────────────────────
def load_ix():
    import yfinance as yf
    ix = yf.download("^IXIC", start="1971-01-01", auto_adjust=False, progress=False)
    if isinstance(ix.columns, pd.MultiIndex):
        ix.columns = ix.columns.get_level_values(0)
    ix = ix[["Close", "Volume"]].dropna()
    return ix[ix["Volume"] > 0]


def market(D, ix):
    D = D.copy()
    D["ix_close"] = ix["Close"].reindex(D.index).ffill()
    ftds = F.find_ftd(ix, drop=0.07)
    w_ftd = F.ftd_weights(D, ftds, 0.07)
    s200 = D["qc"].rolling(200).mean()
    s50 = D["qc"].rolling(50).mean()
    M = pd.DataFrame({"ftd_on": w_ftd > 0, "up200": D["qc"] > s200, "mkt200": D["qc"] / s200 - 1,
                      "up50": D["qc"] > s50}, index=D.index)
    # FTD 뒤 15거래일 안
    win = pd.Series(False, index=D.index)
    for f in ftds:
        if f["ftd"] in D.index:
            i = D.index.get_loc(f["ftd"])
            win.iloc[i:i + 15] = True
    M["ftd15"] = win
    return D, ftds, w_ftd, M


# ───────────────────────── 1) 마틴 룩 눌림목 ─────────────────────────
def luk_prep(P):
    setup, e9, e21, r3 = LK.signals(P)
    H, L, C = P["High"], P["Low"], P["Close"]
    tr = pd.concat([H - L, (H - C.shift()).abs(), (L - C.shift()).abs()]).groupby(level=0).max().reindex(C.index)
    atr = tr.rolling(14).mean()
    return {"O": P["Open"].to_numpy(float), "H": H.to_numpy(float), "L": L.to_numpy(float),
            "C": C.to_numpy(float), "S": setup.to_numpy(), "E9": e9.to_numpy(), "E21": e21.to_numpy(),
            "R3": r3.to_numpy(), "R3K": r3.rank(axis=1, pct=True).to_numpy(), "ATR": atr.to_numpy(),
            "idx": C.index, "cols": list(C.columns)}


def luk_bt(A, rf, Mk, start, end=None, regime=None, stop_mode="pct", entry="break",
           risk=0.005, target_r=3.0, min_r3k=None):
    O, H, L, C, S = A["O"], A["H"], A["L"], A["C"], A["S"]
    E9, E21, R3, R3K, ATR, idx = A["E9"], A["E21"], A["R3"], A["R3K"], A["ATR"], A["idx"]
    rfd = (rf.reindex(idx).ffill().fillna(0) / 252).to_numpy()
    mk = Mk.reindex(idx).ffill()
    reg = np.ones(len(idx), bool) if regime is None else mk[regime].fillna(False).to_numpy(bool)
    m200, fon = mk["mkt200"].to_numpy(float), mk["ftd_on"].fillna(False).to_numpy(bool)
    first = idx.searchsorted(pd.Timestamp(start))
    last = len(idx) if end is None else idx.searchsorted(pd.Timestamp(end), side="right")
    cash, pos, sell_next, trades = 1.0, {}, set(), []
    curve = np.full(len(idx), np.nan)

    def close_part(k, frac, px, why, i):
        nonlocal cash
        p_ = pos[k]
        sh = p_["sh"] * frac
        cash += sh * px * (1 - COST)
        p_["realized"] += sh * (px * (1 - COST) - p_["entry"] * (1 + COST))
        p_["sh"] -= sh
        if p_["sh"] <= 1e-12:
            rc = p_["sh0"] * (p_["entry"] - p_["stop0"])
            trades.append({**p_["f"], "pnl": p_["realized"] / (p_["sh0"] * p_["entry"]),
                           "R": p_["realized"] / rc if rc > 0 else np.nan, "exit": why,
                           "days": i - p_["i0"]})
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
            tgt = p_["entry"] + target_r * p_["R"]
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
                if min_r3k is not None and not R3K[i - 1, k] >= min_r3k:
                    continue
                trig = H[i - 1, k]
                if entry == "break":
                    if H[i, k] <= trig:
                        continue
                    px = max(O[i, k], trig)
                else:                          # 종가 확인: 종가가 어제 고가 위로 마감했을 때 종가에 매수
                    if not C[i, k] > trig:
                        continue
                    px = C[i, k]
                if stop_mode == "pct":
                    stop = max(L[i - 1, k], px * 0.97)
                else:                          # 변동폭(ATR) 기준: 1.5 ATR, 최대 10%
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
                f = {"date": idx[i], "tick": A["cols"][k], "gap": O[i, k] / trig - 1, "stop_pct": Rps / px,
                     "atr_pct": ATR[i - 1, k] / C[i - 1, k], "ext21": C[i - 1, k] / E21[i - 1, k] - 1,
                     "r3rank": R3K[i - 1, k], "mkt200": m200[i - 1], "ftd_on": bool(fon[i - 1])}
                pos[k] = {"sh": sh, "sh0": sh, "entry": px, "stop": stop, "stop0": stop, "R": Rps,
                          "half": False, "realized": 0.0, "i0": i, "f": f}
                if entry == "break" and L[i, k] <= stop:
                    close_part(k, 1.0, stop, "same_day_stop", i)
        cash *= 1 + rfd[i]
        val = cash
        for k, p_ in pos.items():
            ck = C[i, k]
            if np.isnan(ck):
                continue
            val += p_["sh"] * ck
            if p_["half"]:
                out, why = ck < E9[i, k], "ema9"
            else:
                out, why = ck < E21[i, k], "ema21"
            if ck > E21[i, k] * 1.25:
                out, why = True, "extended"
            if out:
                sell_next.add(k)
                p_["why"] = why
        curve[i] = val
    for k in list(pos):
        j = last - 1
        close_part(k, 1.0, C[j, k] if not np.isnan(C[j, k]) else pos[k]["entry"], "end", j)
    return pd.Series(curve, index=idx).dropna(), pd.DataFrame(trades)


def part_luk(P, rf, Mk):
    print("\n" + "=" * 70 + "\n1) 마틴 룩 눌림목 (일봉판, 한 번 위험 0.5%)\n" + "=" * 70)
    A = luk_prep(P)
    eq0, t0 = luk_bt(A, rf, Mk, S_IS[0])
    t0.to_csv(os.path.join(OUT, "luk_trades_base.csv"), index=False)
    review(t0, ["gap", "stop_pct", "atr_pct", "ext21", "r3rank", "mkt200", "ftd_on"], *S_IS).to_csv(
        os.path.join(OUT, "luk_review.csv"), index=False)
    t_is = t0[t0.date <= pd.Timestamp(S_IS[1])]
    print(f"  학습 구간 손실 중 매수 당일 손절 비율: {(t_is.exit == 'same_day_stop').mean()*100:.0f}%")
    rows = []
    for reg in (None, "up200", "ftd_on"):
        for sm in ("pct", "atr"):
            for en in ("break", "close"):
                eq, t = luk_bt(A, rf, Mk, S_IS[0], S_IS[1], reg, sm, en)
                s = {**seg_stats(eq, *S_IS), **tr_stats(t, *S_IS)}
                rows.append({"시장필터": reg or "없음", "손절": sm, "진입": en, **s})
                print(f"  학습 {reg or '없음':>6} {sm:>3} {en:>5}: CAGR {pc(s.get('CAGR'))} MDD {pc(s.get('MDD'))} "
                      f"승률 {pc(s.get('승률'))} 손익비 {s.get('손익비', np.nan):.2f} 이익팩터 {s.get('이익팩터', np.nan):.2f} 건수 {s['매매수']}")
    G = pd.DataFrame(rows)
    G.to_csv(os.path.join(OUT, "luk_grid_is.csv"), index=False)
    b = G.sort_values("CAGR", ascending=False).iloc[0]
    reg = None if b["시장필터"] == "없음" else b["시장필터"]
    print(f"  학습 구간 1등: 시장필터 {b['시장필터']}, 손절 {b['손절']}, 진입 {b['진입']}")
    eq1, t1 = luk_bt(A, rf, Mk, S_IS[0], None, reg, b["손절"], b["진입"])
    t1.to_csv(os.path.join(OUT, "luk_trades_best.csv"), index=False)
    out = []
    for nm, eq, t in (("고치기 전", eq0, t0), ("고친 뒤", eq1, t1)):
        for seg, (a, bb) in (("학습 2005~2014", S_IS), ("검증 2015~", S_OOS)):
            s = line(f"{nm} {seg}", eq, t, a, bb)
            out.append({"전략": "눌림목", "판": nm, "구간": seg, **s})
    return out, b


# ───────────────────────── 2) 주도주 돌파 (FTD 글) ─────────────────────────
def leader_prep(P):
    O, C, Vv = P["Open"], P["Close"], P["Volume"]
    s50, s200 = C.rolling(50).mean(), C.rolling(200).mean()
    e21 = C.ewm(span=21, adjust=False).mean()
    hi252 = C.rolling(252, min_periods=200).max()
    v50 = Vv.rolling(50).mean()
    v10 = Vv.rolling(10).mean()
    v50p = Vv.shift(10).rolling(50).mean()
    dollar = (C * Vv).rolling(50).mean()
    rs = (0.4 * C.pct_change(63) + 0.2 * C.pct_change(126) + 0.2 * C.pct_change(189)
          + 0.2 * C.pct_change(252)).rank(axis=1, pct=True) * 99
    liq = dollar.rank(axis=1, pct=True)
    # 돌파일 j 기준. 체크리스트는 모두 전날(j-1)까지의 값으로만 봄(미래 정보 없음).
    Cp = C.shift(1)
    piv = Cp.rolling(65).max()                                   # j-1까지 65일 최고 종가
    age = Cp.rolling(65).apply(lambda x: len(x) - 1 - np.argmax(x), raw=True)
    depth = 1 - Cp.rolling(65).min() / piv
    chk = ((Cp > s50.shift(1)) & (s50.shift(1) > s200.shift(1)) & (age >= 15) & (depth <= 0.35)
           & (Cp >= piv * 0.95) & (v10.shift(1) < v50p.shift(1)) & (rs.shift(1) >= 80) & (liq.shift(1) >= 0.5))
    brk = (C >= hi252) & (C > piv) & (Vv >= 1.4 * v50)
    sig = chk & brk
    return {"O": O.to_numpy(float), "C": C.to_numpy(float), "S50": s50.to_numpy(), "E21": e21.to_numpy(),
            "sig": sig.fillna(False).to_numpy(), "rs": rs.to_numpy(), "depth": depth.to_numpy(),
            "ext": (C / piv - 1).to_numpy(), "volr": (Vv / v50).to_numpy(), "idx": C.index,
            "cols": list(C.columns)}


def leader_bt(A, rf, Mk, start, end=None, regime="ftd15", exit_ma="s50", stop=0.08, max_pos=10, size=0.1):
    O, C, idx = A["O"], A["C"], A["idx"]
    MA = A["S50"] if exit_ma == "s50" else A["E21"]
    mk = Mk.reindex(idx).ffill()
    reg = np.ones(len(idx), bool) if regime == "none" else mk[regime].fillna(False).to_numpy(bool)
    m200, fon = mk["mkt200"].to_numpy(float), mk["ftd_on"].fillna(False).to_numpy(bool)
    rfd = (rf.reindex(idx).ffill().fillna(0) / 252).to_numpy()
    first = idx.searchsorted(pd.Timestamp(start))
    last = len(idx) if end is None else idx.searchsorted(pd.Timestamp(end), side="right")
    cash, pos, sells, trades = 1.0, {}, {}, []
    curve = np.full(len(idx), np.nan)
    for i in range(first, last):
        for k, why in list(sells.items()):
            if k in pos:
                px = O[i, k] if not np.isnan(O[i, k]) else C[i - 1, k]
                sh, ent, f = pos.pop(k)
                cash += sh * px * (1 - COST)
                trades.append({**f, "pnl": px / ent - 1 - 2 * COST, "exit": why, "days": i - f["i0"]})
        sells = {}
        j = i - 1
        if j >= 0 and reg[j]:
            cands = sorted(np.where(A["sig"][j])[0], key=lambda k: -np.nan_to_num(A["rs"][j, k]))
            for k in cands:
                if k in pos or len(pos) >= max_pos or np.isnan(O[i, k]):
                    continue
                val = cash + sum(sh * C[j, kk] for kk, (sh, _, _) in pos.items() if not np.isnan(C[j, kk]))
                amt = min(val * size, cash)
                if amt <= val * 0.01:
                    continue
                f = {"date": idx[i], "tick": A["cols"][k], "i0": i, "rs": A["rs"][j, k], "depth": A["depth"][j, k],
                     "ext": A["ext"][j, k], "volr": A["volr"][j, k], "mkt200": m200[j], "ftd_on": bool(fon[j])}
                pos[k] = (amt * (1 - COST) / O[i, k], O[i, k], f)
                cash -= amt
        cash *= 1 + rfd[i]
        val = cash
        for k, (sh, ent, f) in pos.items():
            ci = C[i, k]
            if np.isnan(ci):
                continue
            val += sh * ci
            if ci <= ent * (1 - stop):
                sells[k] = "stop"
            elif ci < MA[i, k]:
                sells[k] = "ma"
        curve[i] = val
    for k, (sh, ent, f) in pos.items():
        jj = last - 1
        trades.append({**f, "pnl": C[jj, k] / ent - 1 - 2 * COST, "exit": "end", "days": jj - f["i0"]})
    return pd.Series(curve, index=idx).dropna(), pd.DataFrame(trades)


def part_leader(P, rf, Mk):
    print("\n" + "=" * 70 + "\n2) FTD 글의 주도주 돌파 (종목당 10%, 최대 10종목)\n" + "=" * 70)
    A = leader_prep(P)
    eq0, t0 = leader_bt(A, rf, Mk, S_IS[0])
    t0.to_csv(os.path.join(OUT, "leader_trades_base.csv"), index=False)
    print(f"  학습 구간 평균 주식 비중(현금 아닌 비율) 확인용: 매매 {len(t0[t0.date <= pd.Timestamp(S_IS[1])])}건")
    # 놓친 기회: 시장 필터를 빼면 학습 구간 신호가 몇 건인지
    eqa, ta = leader_bt(A, rf, Mk, S_IS[0], S_IS[1], "none")
    review(ta, ["rs", "depth", "ext", "volr", "mkt200", "ftd_on"], *S_IS, col="pnl").to_csv(
        os.path.join(OUT, "leader_review.csv"), index=False)
    rows = []
    for reg in ("ftd15", "ftd_on", "up200", "none"):
        for ex, st in (("s50", 0.08), ("e21", 0.08), ("s50", 0.05)):
            eq, t = leader_bt(A, rf, Mk, S_IS[0], S_IS[1], reg, ex, st)
            s = {**seg_stats(eq, *S_IS), **tr_stats(t, *S_IS)}
            rows.append({"시장필터": reg, "청산선": ex, "손절": st, **s})
            print(f"  학습 {reg:>6} {ex} {int(st*100)}%: CAGR {pc(s.get('CAGR'))} MDD {pc(s.get('MDD'))} "
                  f"승률 {pc(s.get('승률'))} 손익비 {s.get('손익비', np.nan):.2f} 건수 {s['매매수']}")
    G = pd.DataFrame(rows)
    G.to_csv(os.path.join(OUT, "leader_grid_is.csv"), index=False)
    b = G.sort_values("CAGR", ascending=False).iloc[0]
    print(f"  학습 구간 1등: 시장필터 {b['시장필터']}, 청산선 {b['청산선']}, 손절 {b['손절']}")
    eq1, t1 = leader_bt(A, rf, Mk, S_IS[0], None, b["시장필터"], b["청산선"], b["손절"])
    t1.to_csv(os.path.join(OUT, "leader_trades_best.csv"), index=False)
    out = []
    for nm, eq, t in (("고치기 전", eq0, t0), ("고친 뒤", eq1, t1)):
        for seg, (a, bb) in (("학습 2005~2014", S_IS), ("검증 2015~", S_OOS)):
            s = line(f"{nm} {seg}", eq, t, a, bb)
            out.append({"전략": "주도주 돌파", "판": nm, "구간": seg, **s})
    return out, b


# ───────────────────────── 3) FTD 지수 매매 ─────────────────────────
def seg_trades(w, o, a=None, b=None):
    on = w.to_numpy()
    oo = o.to_numpy()
    out, ent = [], None
    for i in range(1, len(on)):
        if ent is None and on[i - 1] > 0:
            ent, d = oo[i], w.index[i]
        elif ent is not None and on[i - 1] == 0:
            out.append({"date": d, "pnl": oo[i] / ent - 1 - 2 * COST})
            ent = None
    return pd.DataFrame(out)


def part_index(D, ftds, w_ftd, Mk):
    print("\n" + "=" * 70 + "\n3) FTD 지수 매매 (QQQ, TQQQ)\n" + "=" * 70)
    qc, qo = D["qc"], D["qo"]
    # 복기: 학습 구간에서 빠져 있던 동안 QQQ가 얼마나 올랐나(놓친 구간), 들고 있는 동안 얼마나 빠졌나
    X = D.loc[:X_IS[1]]
    r = np.log(qc).diff().loc[X.index]
    on = w_ftd.shift(1).reindex(X.index).fillna(0) > 0
    print(f"  학습 구간 보유 비율 {on.mean()*100:.0f}%, 보유 중 QQQ 로그수익 합 {r[on].sum():+.2f}, 빠져 있을 때 {r[~on].sum():+.2f}")
    up = Mk["up200"].shift(1).reindex(X.index).fillna(False)
    print(f"  빠져 있던 날 중 QQQ가 200일선 위였던 날 {((~on) & up).sum()}일, 그날들 로그수익 합 {r[(~on) & up].sum():+.2f}")
    # FTD별 복기 (학습 구간)
    T = pd.DataFrame([{"date": f["ftd"], "day_n": f["day_n"], "gain": f["gain"], "vol_ratio": f["vol_ratio"],
                       "drawdown": f["drawdown"], "failed": f["failed"]} for f in ftds])
    T = T[(T.date >= qc.index[0]) & (T.date <= pd.Timestamp(X_IS[1]))]
    T["mkt200"] = Mk["mkt200"].reindex(T.date).to_numpy()
    T["ret3m"] = [qc.loc[d:].iloc[:64].iloc[-1] / qc.loc[d] - 1 if d in qc.index else np.nan for d in T.date]
    review(T, ["day_n", "gain", "vol_ratio", "drawdown", "mkt200"], qc.index[0], X_IS[1], col="ret3m")
    s200 = qc.rolling(200).mean()
    trend = (qc > s200).astype(float)
    hyst = V.hysteresis(qc > s200 * 1.01, qc < s200 * 0.99).astype(float)
    W = {"FTD만(고치기 전)": w_ftd.astype(float),
         "FTD 또는 200일선 위": np.maximum(w_ftd.astype(float), trend),
         "FTD 또는 200일선 위(±1% 완충)": np.maximum(w_ftd.astype(float), hyst),
         "200일선 위만(비교)": hyst}
    Dq = D.copy()
    Dq["to"], Dq["tc"] = D["qo"], D["qc"]
    start = D.index[0] + pd.Timedelta(days=5)
    out, rows = [], []
    for asset, DD in (("QQQ", Dq), ("TQQQ", D)):
        best, bc = None, -9
        for nm, w in W.items():
            eq = V.run(DD, w, COST, 0.0, start)
            s = seg_stats(eq, start, X_IS[1])
            rows.append({"종목": asset, "판": nm, **{f"학습 {k}": v for k, v in s.items()}})
            print(f"  학습 {asset} {nm}: CAGR {pc(s['CAGR'])} MDD {pc(s['MDD'])}")
            if not nm.startswith("200일선") and s["CAGR"] > bc:
                best, bc = nm, s["CAGR"]
        print(f"  {asset} 학습 구간 1등(200일선 단독 비교판 제외): {best}")
        for nm in ("FTD만(고치기 전)", best):
            eq = V.run(DD, W[nm], COST, 0.0, start)
            t = seg_trades(W[nm], DD["to"])
            for seg, (a, b) in (("학습 ~2012", (start, X_IS[1])), ("검증 2013~", X_OOS)):
                s = line(f"{asset} {'고치기 전' if nm.startswith('FTD만') else '고친 뒤'} {seg}", eq, t, a, b)
                out.append({"전략": f"FTD {asset}", "판": "고치기 전" if nm.startswith("FTD만") else f"고친 뒤({nm})",
                            "구간": seg, **s})
        bh = DD["tc"] / DD["tc"].iloc[0]
        for seg, (a, b) in (("학습 ~2012", (start, X_IS[1])), ("검증 2013~", X_OOS)):
            s = seg_stats(bh, a, b)
            print(f"  {asset} 계속 보유 {seg}: CAGR {pc(s['CAGR'])} MDD {pc(s['MDD'])}")
            out.append({"전략": f"FTD {asset}", "판": "계속 보유", "구간": seg, **s})
    # 참고: 앞선 TQQQ 후보들 검증 구간
    for nm, fn in (("R5", V.s_r5), ("투표×변동성", V.s_vote_vt)):
        eq = V.run(D, fn(D), COST, 0.0, start)
        s = seg_stats(eq, *X_OOS)
        print(f"  참고 {nm} 검증 2013~: CAGR {pc(s['CAGR'])} MDD {pc(s['MDD'])}")
        out.append({"전략": "FTD TQQQ", "판": f"참고 {nm}", "구간": "검증 2013~", **s})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "index_grid_is.csv"), index=False)
    return out


# ───────────────────────── 4) SOXL RSI 단타 (1시간봉 2년) ─────────────────────────
def part_soxl():
    import soxl_rsi_scalp as SX
    print("\n" + "=" * 70 + "\n4) SOXL RSI 단타 (1시간봉 2년, 앞 절반 학습 / 뒤 절반 검증)\n" + "=" * 70)
    df = SX.fix_splits(SX.fetch("1h", "730d"), "1시간봉")
    cut = df.index[len(df) // 2]
    c = df["Close"]
    sma = c.rolling(140).mean()          # 1시간봉 140개 ≈ 20거래일
    trend = np.where(c > sma, 1, np.where(c < sma, -1, 2))
    trend = np.where(sma.isna(), 2, trend)
    hours = df.index.hour
    base = dict(loss=0.02, step=0.015, overnight=False, cost=0.0005)
    cv0, tr0, _ = SX.backtest(df, **base)
    tr0["date"] = pd.to_datetime(tr0["start"])
    tr0["추세와 같은 방향"] = [bool(trend[df.index.get_loc(s)] == sd) for s, sd in zip(tr0["start"], tr0["side"])]
    tr0["진입 시각"] = [s.hour for s in tr0["start"]]
    tr0["방향"] = tr0["side"].map({1: "롱", -1: "숏"})
    print(f"  학습 구간: {df.index[0].date()} ~ {cut.date()}, 검증: {cut.date()} ~ {df.index[-1].date()}")
    tri = tr0[tr0.date < cut]
    for f in ("방향", "추세와 같은 방향", "진입 시각", "reason"):
        s = tri.groupby(f)["pnl"].agg(["count", "mean", lambda v: (v > 0).mean()])
        print(f"   [{f}]")
        for k, r in s.iterrows():
            print(f"     {str(k):>10}  건수 {int(r['count']):4d}  승률 {r.iloc[2]*100:5.1f}%  평균 {r['mean']*100:+.2f}%")
    late = np.where(hours >= 15, 0, 2)
    variants = {
        "고치기 전": dict(base),
        "추세 방향만": {**base, "allow": trend},
        "추세 방향만, 다음 날까지 보유": {**base, "allow": trend, "overnight": True},
        "마지막 시간 진입 안 함": {**base, "allow": late},
    }
    eqs, rows = {}, []
    for nm, kw in variants.items():
        cv, tr, _ = SX.backtest(df, **kw)
        tr = tr if len(tr) else pd.DataFrame(columns=["side", "pnl", "reason", "start"])
        tr["date"] = pd.to_datetime(tr["start"])
        eqs[nm] = (cv, tr)
        s = {**seg_stats(cv, df.index[0], cut), **tr_stats(tr, df.index[0], cut)}
        rows.append({"판": nm, **s})
        print(f"  학습 {nm}: CAGR {pc(s.get('CAGR'))} MDD {pc(s.get('MDD'))} 승률 {pc(s.get('승률'))} "
              f"손익비 {s.get('손익비', np.nan):.2f} 건수 {s['매매수']}")
    G = pd.DataFrame(rows)
    b = G[G["판"] != "고치기 전"].sort_values("CAGR", ascending=False).iloc[0]["판"]
    print(f"  학습 구간 1등: {b}")
    out = []
    for nm in ("고치기 전", b):
        cv, tr = eqs[nm]
        for seg, (a, bb) in (("학습 앞 1년", (df.index[0], cut)), ("검증 뒤 1년", (cut, None))):
            s = line(f"{'고치기 전' if nm == '고치기 전' else '고친 뒤'} {seg}", cv, tr, a, bb)
            out.append({"전략": "SOXL RSI", "판": nm, "구간": seg, **s})
    bh = df["Close"] / df["Close"].iloc[0]
    s = seg_stats(bh, cut, None)
    print(f"  SOXL 보유 검증 뒤 1년: CAGR {pc(s['CAGR'])} MDD {pc(s['MDD'])}")
    out.append({"전략": "SOXL RSI", "판": "SOXL 보유", "구간": "검증 뒤 1년", **s})
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    allrows = []
    try:
        allrows += part_soxl()
    except Exception as e:  # noqa: BLE001
        print("SOXL 부분 실패:", repr(e))
    raw = V.fetch(False)
    D = V.build(raw)
    ix = load_ix()
    D, ftds, w_ftd, Mk = market(D, ix)
    allrows += part_index(D, ftds, w_ftd, Mk)
    ticks = F.universe()
    P = F.load_stocks(ticks)
    print(f"\n종목 {P['Close'].shape[1]}개 (지금의 S&P500+나스닥100, 생존 편향 있음)")
    rf = D["rf"]
    r, _ = part_leader(P, rf, Mk)
    allrows += r
    r, _ = part_luk(P, rf, Mk)
    allrows += r
    q = D["qc"]
    for seg, (a, b) in (("학습 2005~2014", S_IS), ("검증 2015~", S_OOS)):
        s = seg_stats(q / q.iloc[0], a, b)
        print(f"QQQ 계속 보유 {seg}: CAGR {pc(s['CAGR'])} MDD {pc(s['MDD'])}")
        allrows.append({"전략": "비교", "판": "QQQ 보유", "구간": seg, **s})
    pd.DataFrame(allrows).to_csv(os.path.join(OUT, "before_after.csv"), index=False)
    print("저장:", OUT)


if __name__ == "__main__":
    main()
