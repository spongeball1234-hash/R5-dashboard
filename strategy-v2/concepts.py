"""여러 콘셉트를 한 번에 시험 (QQQ 일봉). 연구용 백테스트, 실거래·증권사 연결 없음.
체결: 종가 t 신호 → t+1 시가, 비용 편도 0.1%, 쉬는 돈은 단기국채 금리, QQQ 총수익.
학습 2000~2014, 검증 2015~. 콘셉트마다 미리 정한 후보 3~4개 중 학습 구간 칼마(연수익/최대낙폭) 1등만 검증.
콘셉트 사이 최종 1·2등도 학습 칼마로 고르고, 그 둘은 2배 QQQ(QLD형 합성)에도 붙여 봄.
"""
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import timing5 as T  # noqa: E402
import v2_backtest as V  # noqa: E402

OUT = os.path.join(HERE, "results_concepts")
ISK, OSK = "학습 2000~2014", "검증 2015~"


def pivots(x, k, high=True):
    """k일 양쪽으로 가장 높은(낮은) 날 = 꼭지점. k일 뒤에야 확정되므로 확정일 기준으로 씀."""
    a = x.to_numpy()
    n = len(a)
    conf = []  # (확정일, 꼭지점 날, 값)
    for j in range(k, n - k):
        w = a[j - k:j + k + 1]
        if (high and a[j] == np.nanmax(w)) or (not high and a[j] == np.nanmin(w)):
            conf.append((j + k, j, a[j]))
    return conf


def line_at(conf, n):
    """날마다 '확정된 마지막 꼭지점 두 개'를 이은 선을 그날까지 연장한 값."""
    out = np.full(n, np.nan)
    p = 0
    last = []
    for t in range(n):
        while p < len(conf) and conf[p][0] <= t:
            last = (last + [conf[p]])[-2:]
            p += 1
        if len(last) == 2:
            (_, j1, v1), (_, j2, v2) = last
            if j2 > j1:
                out[t] = v2 + (v2 - v1) / (j2 - j1) * (t - j2)
    return out


def trendline(D, k, filt=False):
    c = D["qc"]
    n = len(c)
    res = line_at(pivots(D["qh"], k, True), n)
    sup = line_at(pivots(D["ql"], k, False), n)
    on = pd.Series(c.to_numpy() > res, c.index)
    off = pd.Series(c.to_numpy() < sup, c.index)
    s = V.hysteresis(on, off)
    if filt:
        s = s & (c > c.rolling(200).mean())
    return s.astype(float)


def donchian(c, n_in, n_out):
    return V.hysteresis(c > c.rolling(n_in).max().shift(), c < c.rolling(n_out).min().shift()).astype(float)


def ma_cross(c, f, s, ema=False):
    if ema:
        a, b = c.ewm(span=f, adjust=False).mean(), c.ewm(span=s, adjust=False).mean()
    else:
        a, b = c.rolling(f).mean(), c.rolling(s).mean()
    return (a > b).astype(float).where(b.notna(), 0.0)


def abs_mom(c, rf, months):
    """월말에만 판단: 지난 N개월 수익이 같은 기간 단기금리보다 높으면 보유."""
    lb = months * 21
    mom = c / c.shift(lb) - 1
    hurdle = rf.rolling(lb).mean() * months / 12
    sig = (mom > hurdle).astype(float).where(mom.notna(), 0.0)
    me = c.index.to_series().dt.month != c.index.to_series().shift(-1).dt.month
    return sig.where(me).ffill().fillna(0.0)


def low_vol(c, thr):
    v = c.pct_change().rolling(20).std() * math.sqrt(252)
    return (v < thr).astype(float).where(v.notna(), 0.0)


def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def rsi2(c, lvl):
    r = rsi(c, 2)
    up = c > c.rolling(200).mean()
    return V.hysteresis((r < lvl) & up, (c > c.rolling(5).mean()) | ~up).astype(float)


def near_high(c, pct):
    h = c.rolling(252).max()
    return (c >= h * (1 - pct)).astype(float).where(h.notna(), 0.0)


def credit(D, n):
    x = D["credit"]
    return (x > x.rolling(n).mean()).astype(float).where(x.rolling(n).mean().notna(), 0.0)


def vote(D):
    c = D["qc"]
    sigs = [(c > c.rolling(200).mean()).astype(float), abs_mom(c, D["rf"], 12), donchian(c, 55, 20)]
    return sum(sigs) / len(sigs)


def main():
    os.makedirs(OUT, exist_ok=True)
    D = V.build(V.fetch(False))
    Q = T.as_qqq(D)
    c, rf = D["qc"], D["rf"]
    if "credit" in D:
        print("신용(하이일드÷국채) 데이터 시작:", D["credit"].first_valid_index())
    C = {
        "추세선 돌파 (꼭지점 두 개를 이은 선)": {
            "꼭지점 5일": trendline(D, 5), "꼭지점 10일": trendline(D, 10),
            "꼭지점 20일": trendline(D, 20), "꼭지점 10일 + 200일선 위만": trendline(D, 10, True)},
        "채널 돌파 (N일 신고가 매수, M일 신저가 매도)": {
            "20/10일": donchian(c, 20, 10), "55/20일": donchian(c, 55, 20), "100/50일": donchian(c, 100, 50)},
        "이동평균 교차": {
            "50/200일": ma_cross(c, 50, 200), "20/100일": ma_cross(c, 20, 100), "10/50일 EMA": ma_cross(c, 10, 50, True)},
        "절대 모멘텀 (월말 판단)": {"3개월": abs_mom(c, rf, 3), "6개월": abs_mom(c, rf, 6), "12개월": abs_mom(c, rf, 12)},
        "낮은 변동성일 때만 보유": {"20일 변동성 20% 미만": low_vol(c, 0.20), "25% 미만": low_vol(c, 0.25),
                             "30% 미만": low_vol(c, 0.30)},
        "단기 과매도 매수 (RSI2, 200일선 위)": {"RSI2<5": rsi2(c, 5), "RSI2<10": rsi2(c, 10), "RSI2<15": rsi2(c, 15)},
        "52주 신고가 근처일 때만 보유": {"고점 -10% 안": near_high(c, 0.10), "-15% 안": near_high(c, 0.15),
                                "-20% 안": near_high(c, 0.20)},
        "200일선 ±3% 띠 (지난 단계 고른 판)": {"±3% 띠": V.hysteresis(c / c.rolling(200).mean() > 1.03,
                                                         c / c.rolling(200).mean() < 0.97).astype(float)},
        "여러 신호 투표 (200일선·12개월 모멘텀·55/20 채널)": {"평균 비중": vote(D)},
    }
    if "credit" in D:
        C["신용 흐름 (하이일드 채권÷국채가 이평 위)"] = {"50일": credit(D, 50), "100일": credit(D, 100), "200일": credit(D, 200)}
    rows, best, curves = [], {}, {}
    print("=== 비교: QQQ 계속 보유")
    hold = T.show("비교", "QQQ 계속 보유", Q, pd.Series(1.0, D.index), 0.0, rows)
    for cn, cands in C.items():
        print(f"=== {cn}")
        res = {}
        for vn, w in cands.items():
            w = w.reindex(D.index).fillna(0.0)
            s = {}
            for sg, (a, b) in ((ISK, T.IS),):
                s[sg] = T.seg(Q, w, 0.0, a, b)[0]
            res[vn] = (s[ISK], w)
            x = s[ISK]
            print(f"   학습 {vn}: CAGR {T.pc(x['CAGR'])} MDD {T.pc(x['MDD'])} 칼마 {x['칼마']:.2f} 매매 {x['매매수']}")
            rows.append({"콘셉트": cn, "판": vn, "구간": ISK, "고름": False, **x})
        pick = max(res, key=lambda v: res[v][0]["칼마"] if not np.isnan(res[v][0]["칼마"]) else -9)
        w = res[pick][1]
        print(f"  → 학습으로 고른 판: {pick}")
        out = T.show("콘셉트", f"{cn} | {pick}", Q, w, 0.0, rows)
        rows[-2]["콘셉트"] = rows[-1]["콘셉트"] = cn
        rows[-2]["고름"] = rows[-1]["고름"] = True
        best[cn] = (pick, out, w)
        curves[cn] = V.run(Q, w, V.COST, 0.0, T.IS[0], None)
    rank = sorted(best, key=lambda k: -best[k][1][ISK]["칼마"])
    print("\n=== 학습 칼마 순위")
    for k in rank:
        p, o, _ = best[k]
        print(f"  {k} [{p}] 학습 칼마 {o[ISK]['칼마']:.2f} | 검증 CAGR {T.pc(o[OSK]['CAGR'])} MDD {T.pc(o[OSK]['MDD'])} "
              f"칼마 {o[OSK]['칼마']:.2f}")
    print("\n=== 1·2등을 2배 QQQ(QLD형 합성)에")
    L2 = T.as_lev(D, 2)
    for k in rank[:2]:
        T.show("2배", f"{k} | {best[k][0]} | 2배", L2, best[k][2], 0.0, rows)
        curves[k + " (2배)"] = V.run(L2, best[k][2], V.COST, 0.0, T.IS[0], None)
    curves["QQQ 계속 보유"] = V.run(Q, pd.Series(1.0, D.index), V.COST, 0.0, T.IS[0], None)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "concepts.csv"), index=False)
    pd.DataFrame(curves).to_csv(os.path.join(OUT, "curves.csv"))
    print("1·2등:", rank[:2])


if __name__ == "__main__":
    main()
