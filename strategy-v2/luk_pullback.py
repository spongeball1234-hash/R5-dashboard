"""마틴 룩 '눌림목(콜백) 매수' 글 검증, 일봉판. 연구용, 실거래·증권사 연결 없음.

분봉 트리거는 무료로 받을 수 있는 기록이 1분봉 7일, 5·15분봉 60일뿐이라 일봉으로 옮겼어요.
- 종목 범위: 지금의 나스닥100+S&P500 (생존 편향 있음: 상장폐지·편출 종목 빠짐 → 결과가 실제보다 좋게 나올 수 있음).
- 1단계 강세주: 1·3·6개월 수익 중 하나라도 +30% 넘고 그 기간 순위 상위 25% 안, 50일 평균 거래대금 2천만 달러 이상.
  정리 구간: 최근 20일 최고 종가가 3일 이상 전(쉬는 중), 최근 5일 저점 > 그 전 10일 저점(저점 상승),
  5일 평균 변동폭 < 20일 평균 변동폭(폭 축소), 종가가 9·21 EMA 위, 21 EMA가 5일 전보다 같거나 높음.
- 2단계 지지: 그날 저가가 9·21·50 EMA 중 하나의 2% 안쪽까지 내려왔음.
- 트리거(일봉판): 다음 날 가격이 오늘 고가를 넘으면 그 가격에 매수(갭 상승이면 시가).
- 3단계 손절: 오늘 저가, 단 손절폭은 최대 3%(진입가 -3%와 오늘 저가 중 가까운 쪽). 한 번에 자산의 0.5%만 위험.
  매수 당일 저가가 손절가 아래면 그날 손절로 처리(보수적으로).
- 4단계 매도: 3R(또는 5R)에 절반 익절 후 남은 물량은 본전 손절, 종가가 9 EMA 아래면 다음 날 시가에 매도.
  절반 익절 전에는 손절선과 21 EMA 종가 이탈만 봄(셋업이 깨진 것). 평균선에서 너무 멀어지면(21 EMA +25%) 나머지 정리.
- 비용 편도 0.1%. 레버리지 없음(현금 한도 안에서만), 남는 현금은 단기국채 금리.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ftd_test as F  # noqa: E402
import v2_backtest as V  # noqa: E402

OUT = os.path.join(HERE, "results_luk")
COST = 0.001


def ema(df, n):
    return df.ewm(span=n, adjust=False).mean()


def signals(P):
    O, H, L, C, Vv = (P[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    e9, e21, e50 = ema(C, 9), ema(C, 21), ema(C, 50)
    r1, r3, r6 = C.pct_change(21), C.pct_change(63), C.pct_change(126)
    strong = pd.DataFrame(False, index=C.index, columns=C.columns)
    for r in (r1, r3, r6):
        strong |= (r > 0.30) & (r.rank(axis=1, pct=True) >= 0.75)
    liquid = (C * Vv).rolling(50).mean() >= 20e6
    hi20 = C.rolling(20).max()
    age = C.rolling(20).apply(lambda x: len(x) - 1 - np.argmax(x), raw=True)
    rest = age >= 3
    low5 = L.rolling(5).min()
    low_prev = L.shift(5).rolling(10).min()
    higher_lows = low5 > low_prev
    tr = pd.concat([H - L, (H - C.shift()).abs(), (L - C.shift()).abs()]).groupby(level=0).max()
    tr = tr.reindex(C.index)
    narrow = tr.rolling(5).mean() < tr.rolling(20).mean()
    reclaim = (C > e9) & (C > e21) & (e21 >= e21.shift(5))
    near = ((L <= e9 * 1.02) & (L >= e9 * 0.97)) | ((L <= e21 * 1.02) & (L >= e21 * 0.97)) | ((L <= e50 * 1.02) & (L >= e50 * 0.97))
    setup = strong & liquid & rest & higher_lows & narrow & reclaim & near & (hi20 > 0)
    return setup.fillna(False), e9, e21, r3


def backtest(P, rf, start="2005-01-01", target_r=3.0, risk=0.005, max_stop=0.03, trim=True,
             trail_early=False, optimistic=False):
    O, H, L, C = (P[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    idx = P["Close"].index
    cols = list(P["Close"].columns)
    setup, e9, e21, r3 = signals(P)
    S, E9, E21, R3 = setup.to_numpy(), e9.to_numpy(), e21.to_numpy(), r3.to_numpy()
    rfd = (rf.reindex(idx).ffill().fillna(0) / 252).to_numpy()
    cash = 1.0
    pos = {}       # k -> dict(sh, entry, stop, R, half_done)
    curve = np.full(len(idx), np.nan)
    trades = []    # (pnl_pct_on_position, pnl_R)
    sell_next = set()
    first = idx.searchsorted(pd.Timestamp(start))

    def close_part(k, frac, px):
        nonlocal cash
        p_ = pos[k]
        sh = p_["sh"] * frac
        cash += sh * px * (1 - COST)
        p_["realized"] += sh * (px * (1 - COST) - p_["entry"] * (1 + COST))
        p_["sh"] -= sh
        if p_["sh"] <= 1e-12:
            risk_cash = p_["sh0"] * (p_["entry"] - p_["stop0"])
            trades.append((p_["realized"] / (p_["sh0"] * p_["entry"]), p_["realized"] / risk_cash if risk_cash > 0 else np.nan))
            del pos[k]

    for i in range(first, len(idx)):
        # 1) 다음 날 시가 매도 (9 EMA 이탈 등)
        for k in list(sell_next):
            if k in pos and not np.isnan(O[i, k]):
                close_part(k, 1.0, O[i, k])
        sell_next = set()
        # 2) 보유 종목: 손절·목표가 (장중)
        for k in list(pos):
            p_ = pos[k]
            if np.isnan(L[i, k]):
                continue
            if L[i, k] <= p_["stop"]:
                close_part(k, 1.0, min(O[i, k], p_["stop"]))
                continue
            tgt = p_["entry"] + target_r * p_["R"]
            if not p_["half"] and H[i, k] >= tgt:
                close_part(k, 0.5, max(O[i, k], tgt))
                if k in pos:
                    pos[k]["half"] = True
                    pos[k]["stop"] = max(pos[k]["stop"], pos[k]["entry"])   # 절반 익절 뒤 남은 물량은 본전 손절
        # 3) 신규 매수: 어제 셋업 → 오늘 어제 고가 돌파
        if i >= 1:
            cands = np.where(S[i - 1])[0]
            cands = sorted(cands, key=lambda k: -np.nan_to_num(R3[i - 1, k]))
            for k in cands:
                if k in pos or np.isnan(O[i, k]):
                    continue
                trig = H[i - 1, k]
                if H[i, k] <= trig:
                    continue
                entry = max(O[i, k], trig)
                stop = max(L[i - 1, k], entry * (1 - max_stop))
                Rps = entry - stop
                if Rps <= 0:
                    continue
                eqv = cash + sum(p["sh"] * C[i - 1, kk] for kk, p in pos.items() if not np.isnan(C[i - 1, kk]))
                sh = eqv * risk / Rps
                cost_cash = sh * entry * (1 + COST)
                if cost_cash > cash:
                    sh = cash / (entry * (1 + COST))
                    cost_cash = cash
                if sh * entry < eqv * 0.01:
                    continue
                cash -= cost_cash
                pos[k] = {"sh": sh, "sh0": sh, "entry": entry, "stop": stop, "stop0": stop, "R": Rps,
                          "half": False, "realized": 0.0}
                # 같은 날 손절: 보수적이면 저가가 손절가 아래면 손절. 낙관적이면 갭 상승으로 산 날만 따짐
                # (갭이 아니면 저가가 먼저 나오고 그 뒤 돌파했다고 봄)
                if L[i, k] <= stop and (not optimistic or O[i, k] >= trig):
                    close_part(k, 1.0, stop)
        # 4) 종가 판단
        cash *= 1 + rfd[i]
        val = cash
        for k, p_ in list(pos.items()):
            ck = C[i, k]
            if np.isnan(ck):
                continue
            val += p_["sh"] * ck
            if p_["half"] or trail_early:
                out = ck < E9[i, k]          # 절반 익절 뒤 9 EMA로 따라가기
            else:
                out = ck < E21[i, k]         # 그 전엔 손절선 + 21 EMA 종가 이탈(셋업 깨짐)
            if out or (trim and ck > E21[i, k] * 1.25):
                sell_next.add(k)
        curve[i] = val
    for k in list(pos):
        close_part(k, 1.0, C[-1, k] if not np.isnan(C[-1, k]) else pos[k]["entry"])
    eq = pd.Series(curve, index=idx).dropna()
    return eq, pd.DataFrame(trades, columns=["pnl", "R"])


def tstats(t):
    if not len(t):
        return {"매매수": 0}
    w, l = t[t.pnl > 0], t[t.pnl <= 0]
    return {"매매수": len(t), "승률": len(w) / len(t), "평균이익": w.pnl.mean(), "평균손실": l.pnl.mean(),
            "평균이익R": w.R.mean(), "평균손실R": l.R.mean(),
            "손익비": w.pnl.mean() / -l.pnl.mean(), "이익팩터": w.pnl.sum() / -l.pnl.sum()}


def main():
    os.makedirs(OUT, exist_ok=True)
    ticks = F.universe()
    P = F.load_stocks(ticks)
    print(f"종목 {P['Close'].shape[1]}개 (지금의 나스닥100+S&P500, 생존 편향 있음), {P['Close'].index[0].date()} ~ {P['Close'].index[-1].date()}")
    raw = V.fetch(False)
    D = V.build(raw)
    rf = D["rf"]
    start = "2005-01-01"
    q = D["qc"].loc[start:] / D["qc"].loc[start:].iloc[0]
    rows = []
    for name, kw in (("기본(3R 절반 익절, 손절 최대 3%)", {}),
                     ("같은 날 순서 낙관적", {"optimistic": True}),
                     ("5R 절반 익절", {"target_r": 5.0}),
                     ("손절폭 제한 없이 전일 저가", {"max_stop": 1.0}),
                     ("한 번 위험 1%", {"risk": 0.01}),
                     ("처음부터 9 EMA 따라가기", {"trail_early": True})):
        eq, t = backtest(P, rf, start, **kw)
        st = {**F.estats(eq), **tstats(t)}
        print(name, {k: F.p(v) for k, v in st.items()})
        rows.append({"판": name, **st})
        if not kw:
            t.to_csv(os.path.join(OUT, "trades.csv"), index=False)
            eq.to_csv(os.path.join(OUT, "equity.csv"))
            yrs = eq.groupby(eq.index.year).last() / eq.groupby(eq.index.year).first() - 1
            print("연도별:", " ".join(f"{y}:{v*100:.0f}%" for y, v in yrs.items()))
    print("QQQ 계속 보유", {k: F.p(v) for k, v in F.estats(q).items()})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "summary.csv"), index=False)


if __name__ == "__main__":
    main()
