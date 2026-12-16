"""FTD(팔로스루데이) 글 검증. 연구용, 실거래·증권사 연결 없음.

1) 나스닥 종합지수(^IXIC) 일봉으로 FTD를 전부 찾아 실패율과 이후 1·3개월 수익.
   - 조정 구간: 직전 최고 종가에서 drop% 이상 내려온 상태.
   - 1일째 = 그 조정의 가장 낮은 종가. 이후 그 종가 아래로 마감하면 그날이 새 1일째.
   - 4일째부터 하루 +1.25% 이상 & 거래량이 전날보다 많으면 FTD.
   - FTD 뒤 1일째 종가 아래로 마감하면 실패.
2) FTD 날 QQQ·TQQQ를 사는 판: FTD 다음 날 시가 매수, 실패(1일째 종가 이탈)하거나 새 조정(고점 대비 drop%)이 오면 다음 날 시가 매도.
3) 주도주 규칙: FTD 날 기준 체크리스트를 통과한 종목이 FTD 뒤 15거래일 안에 거래량 1.4배 이상 실린 52주 신고가로 돌파하면 다음 날 시가 매수.
   매도는 종가가 50일선 아래이거나 매수가 대비 -8%면 다음 날 시가. 한 종목 10%씩 최대 10종목, 남는 돈은 단기국채 금리.
   비교: 체크리스트 없이 FTD 뒤 돌파한 종목 아무거나(같은 매도 규칙).
   종목 범위는 지금의 나스닥100+S&P500이라 생존 편향이 있음(상장폐지·편출 종목 빠짐). 두 판 모두 같은 범위라 상대 비교로 봐야 함.
"""
import argparse
import io
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v2_backtest as V  # noqa: E402

OUT = os.path.join(HERE, "results_ftd")
DATA = os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)
COST = 0.001


# ───────────────────────── FTD 찾기 ─────────────────────────
def find_ftd(ix, drop=0.07, gain=0.0125, min_day=4):
    c, v = ix["Close"].to_numpy(float), ix["Volume"].to_numpy(float)
    dates = ix.index
    peak = c[0]
    mode = "up"          # up: 조정 아님 / corr: 조정 중(FTD 기다림) / ftd: FTD 뒤 확인 중
    d1 = None            # 1일째 인덱스
    out = []
    cur = None
    for i in range(1, len(c)):
        if mode == "up":
            peak = max(peak, c[i])
            if c[i] <= peak * (1 - drop):
                mode, d1 = "corr", i
        elif mode == "corr":
            if c[i] < c[d1]:
                d1 = i
            day = i - d1 + 1
            if day >= min_day and c[i] / c[i - 1] - 1 >= gain and v[i] > v[i - 1] > 0:
                cur = {"ftd": dates[i], "day1": dates[d1], "day_n": day, "d1_close": c[d1],
                       "gain": c[i] / c[i - 1] - 1, "vol_ratio": v[i] / v[i - 1],
                       "drawdown": c[d1] / peak - 1, "i": i, "i1": d1, "failed": False, "fail_date": None}
                out.append(cur)
                mode, peak = "ftd", c[i]
        elif mode == "ftd":
            peak = max(peak, c[i])
            if c[i] < cur["d1_close"]:
                cur["failed"], cur["fail_date"] = True, dates[i]
                mode, d1 = "corr", i                 # 다시 조정, 새 1일째부터
            elif c[i] <= peak * (1 - drop):
                mode, d1 = "corr", i                 # 실패는 아니지만 새 조정
    return out


def fwd(c, i, n):
    return c[i + n] / c[i] - 1 if i + n < len(c) else np.nan


# ───────────────────────── 지수 매매(QQQ/TQQQ) ─────────────────────────
def ftd_weights(D, ftds, drop):
    """FTD 다음 날부터 보유, 실패 또는 새 조정 시작 때까지."""
    w = pd.Series(0.0, index=D.index)
    c = D["qc"]
    for f in ftds:
        if f["ftd"] not in w.index:
            continue
        i0 = w.index.get_loc(f["ftd"])
        peak = c.iloc[i0]
        for j in range(i0, len(w)):
            peak = max(peak, c.iloc[j])
            # 신호는 종가 j 기준 → run()이 다음 날 시가에 체결
            if j > i0 and (D["ix_close"].iloc[j] < f["d1_close"] or c.iloc[j] <= peak * (1 - drop)):
                break
            w.iloc[j] = 1.0
    return w


# ───────────────────────── 종목 ─────────────────────────
def universe():
    path = os.path.join(DATA, "universe.txt")
    if os.path.exists(path):
        return open(path).read().split()
    import urllib.request
    ticks = set()
    for url, col in (("https://en.wikipedia.org/wiki/Nasdaq-100", "Ticker"),
                     ("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", "Symbol")):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-backtest/1.0"})
            html = urllib.request.urlopen(req, timeout=30).read().decode()
            for t in pd.read_html(io.StringIO(html)):
                if col in t.columns:
                    ticks |= set(t[col].astype(str).str.replace(".", "-", regex=False))
                    break
        except Exception as e:  # noqa: BLE001
            print("[경고] 종목 목록", url, e, file=sys.stderr)
    ticks = sorted(t for t in ticks if t and t != "nan")
    open(path, "w").write("\n".join(ticks))
    return ticks


def load_stocks(ticks, start="2003-01-01"):
    path = os.path.join(DATA, "stocks_ohlc.pkl")
    if os.path.exists(path):
        return pd.read_pickle(path)
    import yfinance as yf
    frames = {}
    for k in range(0, len(ticks), 100):
        chunk = ticks[k:k + 100]
        df = yf.download(chunk, start=start, auto_adjust=True, progress=False, group_by="ticker", threads=True)
        for t in chunk:
            try:
                d = df[t][["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                if len(d) > 300:
                    frames[t] = d
            except Exception:  # noqa: BLE001
                pass
    panel = {f: pd.DataFrame({t: frames[t][f] for t in frames}) for f in ("Open", "High", "Low", "Close", "Volume")}
    pd.to_pickle(panel, path)
    return panel


def leader_backtest(P, ftds, rf, start, check=True, max_pos=10, size=0.1, window=15, stop=0.08):
    O, C, Vv = P["Open"], P["Close"], P["Volume"]
    idx = C.index
    s50, s200 = C.rolling(50).mean(), C.rolling(200).mean()
    hi252 = C.rolling(252, min_periods=200).max()
    v50 = Vv.rolling(50).mean()
    v10 = Vv.rolling(10).mean()
    v50_prev = Vv.shift(10).rolling(50).mean()
    dollar = (C * Vv).rolling(50).mean()
    # IBD식 상대강도: 3개월 40%, 6·9·12개월 각 20%
    rs_raw = 0.4 * C.pct_change(63) + 0.2 * C.pct_change(126) + 0.2 * C.pct_change(189) + 0.2 * C.pct_change(252)
    rs = rs_raw.rank(axis=1, pct=True) * 99
    liq = dollar.rank(axis=1, pct=True)

    # 매수 후보: (매수일 인덱스, 종목)
    buys = []
    for f in ftds:
        if f["ftd"] < pd.Timestamp(start) or f["ftd"] not in idx:
            continue
        i = idx.get_loc(f["ftd"])
        row = C.iloc[i]
        # 베이스 피벗: 최근 65일 최고 종가, 그 고점이 3주(15거래일) 이상 전
        win = C.iloc[max(0, i - 65):i + 1]
        pivot = win.max()
        pivot_age = (len(win) - 1) - win.values.argmax(axis=0)
        depth = 1 - win.min() / pivot
        if check:
            ok = ((row > s50.iloc[i]) & (s50.iloc[i] > s200.iloc[i])
                  & (pivot_age >= 15) & (depth <= 0.35)
                  & (row >= pivot * 0.95)
                  & (v10.iloc[i] < v50_prev.iloc[i])
                  & (rs.iloc[i] >= 80) & (liq.iloc[i] >= 0.5))
        else:
            ok = pd.Series(True, index=C.columns)
        cands = [t for t in C.columns if ok.get(t, False)]
        for t in cands:
            for j in range(i, min(i + window, len(idx) - 1)):
                cj = C[t].iloc[j]
                if (cj >= hi252[t].iloc[j] and (not check or cj > pivot[t])
                        and Vv[t].iloc[j] >= 1.4 * v50[t].iloc[j]):
                    buys.append((j + 1, t, f["ftd"]))
                    break
    buys.sort()

    # 포트폴리오 시뮬레이션
    eq, cash = 1.0, 1.0
    pos = {}       # t -> [주식수, 매수가]
    curve = pd.Series(np.nan, index=idx)
    trades = []
    bi = 0
    rfd = (rf.reindex(idx).ffill().fillna(0) / 252).to_numpy()
    sells = set()
    first = idx.searchsorted(pd.Timestamp(start))
    for i in range(first, len(idx)):
        # 시가 체결: 매도 먼저, 그다음 매수
        for t in list(sells):
            if t in pos:
                px = O[t].iloc[i]
                if np.isnan(px):
                    px = C[t].iloc[i - 1]
                sh, ent = pos.pop(t)
                cash += sh * px * (1 - COST)
                trades.append(px / ent - 1 - 2 * COST)
        sells = set()
        while bi < len(buys) and buys[bi][0] <= i:
            j, t, _ = buys[bi]
            bi += 1
            if j < i or t in pos or len(pos) >= max_pos:
                continue
            px = O[t].iloc[i]
            if np.isnan(px):
                continue
            val = sum(sh * C[k].iloc[i - 1] for k, (sh, _) in pos.items()) + cash
            amt = min(val * size, cash)
            if amt <= 0:
                continue
            pos[t] = [amt * (1 - COST) / px, px]
            cash -= amt
        cash *= 1 + rfd[i]
        val = cash + sum(sh * C[t].iloc[i] for t, (sh, _) in pos.items() if not np.isnan(C[t].iloc[i]))
        curve.iloc[i] = val
        for t, (sh, ent) in pos.items():
            ci = C[t].iloc[i]
            if np.isnan(ci) or ci < s50[t].iloc[i] or ci <= ent * (1 - stop):
                sells.add(t)
    for t, (sh, ent) in pos.items():
        trades.append(C[t].iloc[-1] / ent - 1 - 2 * COST)
    curve = curve.dropna()
    return curve, np.array(trades), len(buys)


def tstats(tr):
    if len(tr) == 0:
        return {"매매수": 0}
    w, l = tr[tr > 0], tr[tr <= 0]
    return {"매매수": len(tr), "승률": (tr > 0).mean(), "평균이익": w.mean() if len(w) else np.nan,
            "평균손실": l.mean() if len(l) else np.nan,
            "손익비": w.mean() / -l.mean() if len(w) and len(l) else np.nan,
            "이익팩터": w.sum() / -l.sum() if len(w) and len(l) else np.nan}


def estats(eq):
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    return {"CAGR": eq.iloc[-1] ** (1 / yrs) - 1, "MDD": (eq / eq.cummax() - 1).min(), "최종배수": eq.iloc[-1]}


def p(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x*100:.1f}%" if abs(x) < 50 else f"{x:.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-stocks", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(DATA, exist_ok=True)
    import yfinance as yf

    ix = yf.download("^IXIC", start="1971-01-01", auto_adjust=False, progress=False)
    if isinstance(ix.columns, pd.MultiIndex):
        ix.columns = ix.columns.get_level_values(0)
    ix = ix[["Close", "Volume"]].dropna()
    ix = ix[ix["Volume"] > 0]
    print(f"나스닥 종합 거래량 있는 기간: {ix.index[0].date()} ~ {ix.index[-1].date()}")
    c = ix["Close"].to_numpy(float)

    lines = []
    for drop in (0.07, 0.10):
        ftds = find_ftd(ix, drop=drop)
        rows = []
        for f in ftds:
            rows.append({"FTD": f["ftd"].date(), "1일째": f["day1"].date(), "몇일째": f["day_n"], "상승": f["gain"],
                         "거래량배": f["vol_ratio"], "직전낙폭": f["drawdown"], "실패": f["failed"],
                         "실패일": f["fail_date"].date() if f["fail_date"] is not None else "",
                         "1개월": fwd(c, f["i"], 21), "3개월": fwd(c, f["i"], 63), "6개월": fwd(c, f["i"], 126)})
        T = pd.DataFrame(rows)
        T.to_csv(os.path.join(OUT, f"ftd_list_drop{int(drop*100)}.csv"), index=False)
        # 같은 기간 아무 날이나의 평균 1·3개월 수익(비교)
        base1 = pd.Series(c).pct_change(21).shift(-21).mean()
        base3 = pd.Series(c).pct_change(63).shift(-63).mean()
        msg = (f"\n[조정 기준 고점 대비 -{int(drop*100)}%] FTD {len(T)}번, 실패 {int(T['실패'].sum())}번 ({T['실패'].mean()*100:.0f}%)\n"
               f"  이후 1개월 나스닥: 평균 {T['1개월'].mean()*100:.1f}%, 오른 비율 {(T['1개월']>0).mean()*100:.0f}% (아무 날 평균 {base1*100:.1f}%)\n"
               f"  이후 3개월 나스닥: 평균 {T['3개월'].mean()*100:.1f}%, 오른 비율 {(T['3개월']>0).mean()*100:.0f}% (아무 날 평균 {base3*100:.1f}%)\n"
               f"  실패 안 한 FTD 3개월 평균 {T.loc[~T['실패'],'3개월'].mean()*100:.1f}%, 실패한 FTD 3개월 평균 {T.loc[T['실패'],'3개월'].mean()*100:.1f}%")
        print(msg)
        lines.append(msg)
        recent = T.tail(12)
        print(recent[["FTD", "1일째", "몇일째", "상승", "실패", "1개월", "3개월"]].to_string(index=False))
        for yr in ("2022-03-18", "2026-04-14", "2026-06-15", "2025-04-22"):
            hit = T[T["FTD"].astype(str) == yr]
            print(f"  글의 사례 {yr}: {'잡힘' if len(hit) else '안 잡힘'}{'' if not len(hit) else (' (실패)' if hit['실패'].iloc[0] else ' (성공)')}")

    # 지수 매매 (QQQ 1999~, TQQQ 합성 포함)
    raw = V.fetch(False)
    D = V.build(raw)
    D["ix_close"] = ix["Close"].reindex(D.index).ffill()
    drop = 0.07
    ftds = find_ftd(ix, drop=drop)
    w = ftd_weights(D, ftds, drop)
    res = []
    start = D.index[0] + pd.Timedelta(days=5)
    # QQQ로: run()은 TQQQ 가격을 쓰므로 QQQ 노출 1/3 비중으로 근사하지 않고 QQQ 엔진 따로
    Dq = D.copy()
    Dq["to"], Dq["tc"] = D["qo"], D["qc"]
    for name, DD in (("FTD 때 QQQ 매수", Dq), ("FTD 때 TQQQ 매수", D)):
        eq = V.run(DD, w, COST, 0.0, start)
        st = estats(eq)
        tr = np.array(eq.attrs["win"].get("_list", [])) if isinstance(eq.attrs.get("win"), dict) else np.array([])
        res.append((name, eq, st))
    qqq_bh = Dq["qc"].loc[start:] / Dq["qc"].loc[start:].iloc[0]
    tq_bh = D["tc"].loc[start:] / D["tc"].loc[start:].iloc[0]
    # 매매별 손익 (FTD 매수 구간)
    def seg_trades(DD):
        out = []
        on = w.to_numpy()
        o, cc = DD["to"].to_numpy(), DD["tc"].to_numpy()
        ent = None
        for i in range(1, len(on)):
            if ent is None and on[i - 1] > 0:
                ent = o[i]
            elif ent is not None and on[i - 1] == 0:
                out.append(o[i] / ent - 1 - 2 * COST)
                ent = None
        return np.array(out)
    print("\n=== 지수 매매", start.date(), "~", D.index[-1].date())
    for (name, eq, st), DD in zip(res, (Dq, D)):
        ts = tstats(seg_trades(DD))
        print(name, {k: p(v) for k, v in {**st, **ts}.items()}, f"보유 비중 {w.loc[start:].mean()*100:.0f}%")
    print("QQQ 계속 보유", {k: p(v) for k, v in estats(qqq_bh).items()})
    print("TQQQ 계속 보유", {k: p(v) for k, v in estats(tq_bh).items()})

    if a.no_stocks:
        return
    ticks = universe()
    print(f"\n종목 범위: 지금의 나스닥100+S&P500 {len(ticks)}개 (생존 편향 있음)")
    P = load_stocks(ticks)
    print(f"받은 종목 {P['Close'].shape[1]}개, {P['Close'].index[0].date()} ~ {P['Close'].index[-1].date()}")
    st0 = "2005-01-01"
    rf = D["rf"]
    out = {}
    for name, chk in (("주도주 체크리스트+돌파", True), ("체크리스트 없이 FTD 뒤 신고가 돌파", False)):
        eq, tr, nb = leader_backtest(P, ftds, rf, st0, check=chk)
        out[name] = (eq, tr)
        print(name, {k: p(v) for k, v in {**estats(eq), **tstats(tr)}.items()}, f"매수 후보 {nb}건")
    s = pd.Timestamp(st0)
    for name, (eq0, _) in ((r[0], (r[1], None)) for r in res):
        e = eq0.loc[s:] / eq0.loc[s:].iloc[0]
        print(name, f"(2005~)", {k: p(v) for k, v in estats(e).items()})
    q = Dq["qc"].loc[s:] / Dq["qc"].loc[s:].iloc[0]
    print("QQQ 계속 보유 (2005~)", {k: p(v) for k, v in estats(q).items()})
    pd.DataFrame({k: v[0] for k, v in out.items()}).to_csv(os.path.join(OUT, "leader_equity.csv"))
    print("저장:", OUT)


if __name__ == "__main__":
    main()
