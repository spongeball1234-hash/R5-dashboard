"""trend16: 추세선 겹침 매매의 실제 매매 기록과 '상단 돌파 때 새 추세선' 변형 (연구용 백테스트, 증권사 연결·실거래 없음).

사용자 조건: 주식만(QQQ 등), 쉬는 날은 현금(3개월 국채 금리). 채권·금 쓰지 않음.

기본 규칙(hunt15 P묶음과 같음)
  - 지지 추세선: 종가 기준 꼭지점(앞뒤 w일 최저) 중 최근 두 저점을 이은 선. 꼭지점은 w일 뒤에야 확인되므로 그때부터 씀.
  - 저항 추세선: 같은 방식으로 최근 두 고점을 이은 선.
  - 매수: 지지선, 50·100·200일선, 피보나치 38.2·50·61.8%(최근 N일 고점·저점) 중 m개 이상이 종가 ±tol 안, 종가가 지지선×(1-tol) 위.
  - 매도: 종가가 저항선×0.995 이상(저항선이 매수가보다 위일 때). 손절: 지지선×0.97 아래 또는 매수가 -8%. 60일 지나면 정리.
  - 판단은 그날 종가, 체결은 다음 날 종가. 비용 편도 0.1%.

변형(사용자 요청: 상단 돌파 때 새 추세선을 그려서 팔기)
  - 저항선에 닿은 날 종가가 저항선×(1+b)를 넘으면 '돌파'로 보고 팔지 않음. 넘지 못하면(닿기만 하면) 팜.
  - 돌파 뒤 새 선 그리는 방식 두 가지:
      평행: 옛 저항선이 새 지지선, 옛 저항선 + 그날 채널 폭이 새 저항선(기울기 그대로).
      새꼭지점: 돌파 뒤 새 고점 꼭지점이 확인될 때까지는 옛 저항선×0.97 아래로 떨어지면 팜. 새 고점이 확인되면 최근 두 고점을 이은 선이 새 저항선.
  - 새 저항선에서도 같은 규칙(닿으면 팔고, 다시 돌파하면 또 새로 그림).
  - 시간 손절: 매수 뒤 60일 / 돌파 때마다 60일 다시 셈.
  - b 0.5·1·2% × 방식 2 × 시간 2 = 12가지를 기본 규칙 96개 설정 각각에 걸어 1,152개.

통과 기준(hunt12~15와 같음, 돌리기 전에 고정)
  1. 학습(2000~2014)만으로 고름: 학습 MDD -25/-30/-35% 안 학습 CAGR 1등, 학습 칼마 1등
  2. 검증(2015~) CAGR > QQQ 보유, MDD도 더 얕음
  3. SPY·IWM·EWJ·EWG 중 3곳 이상에서 2000~ 칼마 > 그 시장 보유
  4. 검증 칼마 > 같은 평균 비중·평균 보유 기간의 무작위 보유 300개의 95% 선
"""
import os
import sys

import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_trend16")
os.makedirs(OUT, exist_ok=True)
FAKE = "--fake" in sys.argv
IS0, IS1, OOS0 = "2000-01-03", "2014-12-31", "2015-01-01"
TICK = ["QQQ", "SPY", "IWM", "EWJ", "EWG"]


def fetch():
    if FAKE:
        idx = pd.bdate_range("1999-01-01", "2026-12-15")
        rng = np.random.default_rng(1)
        C = {}
        for t in TICK:
            C[t] = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, len(idx)))), idx)
        rf = pd.Series(0.02, idx)
        return pd.DataFrame(C), rf
    import yfinance as yf
    C = {}
    for t in TICK:
        d = yf.download(t, start="1995-01-01", auto_adjust=True, progress=False)
        s = d["Close"]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        C[t] = s
        print(f"  {t} {len(s)}일")
    C = pd.DataFrame(C)
    d = yf.download("^IRX", start="1995-01-01", auto_adjust=False, progress=False)["Close"]
    if isinstance(d, pd.DataFrame):
        d = d.iloc[:, 0]
    rf = (d / 100).reindex(C.index).ffill().fillna(0.0)
    return C, rf


def sma(c, n):
    return c.rolling(n).mean()


_LC = {}


def tl_lines(c, w):
    """그날까지 확인된 꼭지점으로 그은 지지·저항선 값과, 선을 만든 꼭지점 번호."""
    key = (c.name, len(c), w)
    if key in _LC:
        return _LC[key]
    v = c.values.astype(float)
    n = len(v)
    sup, res = np.full(n, np.nan), np.full(n, np.nan)
    sa, sb, ra, rb = (np.full(n, -1) for _ in range(4))
    lastH = np.full(n, -1)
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
            sa[i], sb[i] = a, b
        if len(highs) >= 2:
            a, b = highs[-2], highs[-1]
            res[i] = v[a] + (v[b] - v[a]) / (b - a) * (i - a)
            ra[i], rb[i] = a, b
        if highs:
            lastH[i] = highs[-1]
    _LC[key] = (sup, res, sa, sb, ra, rb, lastH)
    return _LC[key]


def conf_count(c, tol, N):
    v = c.values.astype(float)
    sup = tl_lines(c, W_NOW)[0]
    hi, lo = c.rolling(N).max().values, c.rolling(N).min().values
    lines = [sup, sma(c, 50).values, sma(c, 100).values, sma(c, 200).values]
    for r in (0.382, 0.5, 0.618):
        lines.append(np.where(hi > lo, hi - r * (hi - lo), np.nan))
    with np.errstate(invalid="ignore"):
        return sum(np.nan_to_num(np.abs(x - v) / v <= tol).astype(int) for x in lines)


W_NOW = 5


def run(c, tol, m, N, w, filt, var=None, log=False):
    """var=None: 기본 규칙. var=(b, 방식, 시간)이면 돌파 변형. 반환: 판단일 기준 보유 여부(0/1), 매매 기록."""
    global W_NOW
    W_NOW = w
    v = c.values.astype(float)
    n = len(v)
    sup, res, sa, sb, ra, rb, lastH = tl_lines(c, w)
    cnt = conf_count(c, tol, N)
    gold = (sma(c, 50) > sma(c, 200)).values if filt else np.ones(n, bool)
    pos = np.zeros(n)
    trades = []
    on = False
    for i in range(n):
        if np.isnan(v[i]):
            continue
        if on:
            days += 1
            # 지금 쓰는 위·아래 선
            if mode == "orig":
                up, lowl = res[i], sup[i]
            elif mode == "par":
                up = p_res0 + p_slope * (i - p_i0)
                lowl = p_sup0 + p_slope * (i - p_i0)
            else:  # 새꼭지점: 돌파 뒤 새 고점이 확인되기 전엔 옛 선 위에서 버팀
                if lastH[i] > brk_i and ra[i] >= 0:
                    up, lowl = res[i], max(sup[i], old_up0 + old_slope * (i - brk_i)) if not np.isnan(sup[i]) else old_up0 + old_slope * (i - brk_i)
                    waiting = False
                else:
                    up = np.nan
                    lowl = old_up0 + old_slope * (i - brk_i)
                    waiting = True
            reason = None
            touch = not np.isnan(up) and up > ent and v[i] >= up * 0.995
            if touch and var is not None and v[i] >= up * (1 + var[0]):
                # 돌파: 팔지 않고 새 선
                nbrk += 1
                if var[2] == "돌파때다시":
                    days = 0
                if var[1] == "평행":
                    if mode == "orig":
                        width = up - lowl if not np.isnan(lowl) else up * 0.1
                        slope = (v[rb[i]] - v[ra[i]]) / (rb[i] - ra[i])
                    else:
                        width = up - lowl
                        slope = p_slope
                    p_i0, p_sup0, p_res0, p_slope = i, up, up + width, slope
                    mode = "par"
                    events.append((i, "돌파", float(up), float(up + width)))
                else:
                    if mode == "orig":
                        old_slope = (v[rb[i]] - v[ra[i]]) / (rb[i] - ra[i])
                    else:
                        old_slope = (v[rb[i]] - v[ra[i]]) / (rb[i] - ra[i]) if ra[i] >= 0 else 0.0
                    old_up0, brk_i = up, i
                    mode = "new"
                    events.append((i, "돌파", float(up), np.nan))
            elif touch:
                reason = "상단 도달"
            if reason is None:
                broke_line = (not np.isnan(lowl)) and v[i] < lowl * 0.97
                if mode == "new" and waiting:
                    broke_line = v[i] < lowl * 0.97
                if broke_line:
                    reason = "하단 이탈" if mode == "orig" else "새 선 아래로 되돌아옴"
                elif v[i] < ent * 0.92:
                    reason = "매수가 -8%"
                elif days >= 60:
                    reason = "60일"
            if reason:
                on = False
                if log:
                    trades.append(dict(판단_매수=i_ent, 판단_매도=i, 이유=reason, 돌파횟수=nbrk, 사건=list(events)))
        else:
            ok_sup = np.isnan(sup[i]) or v[i] >= sup[i] * (1 - tol)
            if cnt[i] >= m and ok_sup and gold[i]:
                on, ent, days, i_ent, mode, nbrk, events = True, v[i], 0, i, "orig", 0, []
                waiting = False
        pos[i] = 1.0 if on else 0.0
    if on and log:
        trades.append(dict(판단_매수=i_ent, 판단_매도=None, 이유="보유 중", 돌파횟수=nbrk, 사건=list(events)))
    return pos, trades


def sim(r, rf, pos, L):
    p = pd.Series(pos, r.index).shift(1).fillna(0.0) * L   # 판단 다음 날 체결
    pp = p.shift(1).fillna(0.0)
    cash = 1 - pp
    rate = np.where(cash >= 0, rf, rf + 0.004)
    ret = pp * r.fillna(0) + cash * rate / 252 - 0.0095 * np.clip(pp - 1, 0, 1) / 252 - 0.001 * (p - pp).abs()
    return ret


def stats(ret, a, b=None):
    x = ret.loc[a:b] if b else ret.loc[a:]
    e = (1 + x).cumprod()
    yrs = len(x) / 252
    cagr = e.iloc[-1] ** (1 / yrs) - 1
    mdd = (e / e.cummax() - 1).min()
    return cagr, mdd, cagr / abs(mdd) if mdd < 0 else np.nan


def rand_hold(r, rf, frac, hold, seed, n=300):
    rng = np.random.default_rng(seed)
    out = []
    T = len(r)
    off = hold * (1 - frac) / max(frac, 1e-3)
    for _ in range(n):
        pos = np.zeros(T)
        i = int(rng.integers(0, int(max(off, 2))))
        while i < T:
            h = max(1, int(rng.exponential(hold)))
            pos[i:i + h] = 1
            i += h + max(1, int(rng.exponential(max(off, 1))))
        out.append(stats(sim(r, rf, pos, 1.0), OOS0)[2])
    return float(np.nanpercentile(out, 95))


def main():
    print(__doc__)
    C, rf = fetch()
    C = C.loc["1999-01-01":]
    rf = rf.reindex(C.index).ffill().fillna(0.0)
    R = C.pct_change(fill_method=None)
    q = C["QQQ"].dropna()
    q.name = "QQQ"
    q.to_frame("QQQ").to_csv(f"{OUT}/qqq.csv")
    rq, rfq = R["QQQ"].reindex(q.index), rf.reindex(q.index)
    hold = {t: stats(R[t].dropna(), "2000-01-03") for t in TICK}
    qh_is, qh_oos = stats(rq, IS0, IS1), stats(rq, OOS0)
    print(f"QQQ 보유: 학습 {qh_is[0]:.1%}/{qh_is[1]:.1%}  검증 {qh_oos[0]:.1%}/{qh_oos[1]:.1%} (칼마 {qh_oos[2]:.2f})")

    base = [(tol, m, N, w, filt, L) for tol in (0.01, 0.02) for m in (2, 3) for N in (63, 126, 252)
            for w in (5, 10) for filt in (False, True) for L in (1.0, 2.0)]
    vars_ = [None] + [(b, how, tm) for b in (0.005, 0.01, 0.02) for how in ("평행", "새꼭지점") for tm in ("60일", "돌파때다시")]
    rows = []
    for (tol, m, N, w, filt, L) in base:
        for var in vars_:
            pos, _ = run(q, tol, m, N, w, filt, var)
            ret = sim(rq, rfq, pos, L)
            a, b_ = stats(ret, IS0, IS1), stats(ret, OOS0)
            nm = f"합류 ±{tol:.0%} {m}선 피보{N} 꼭지점{w}{' 골든필터' if filt else ''} ×{L:.1f}"
            vn = "기본(상단에서 팜)" if var is None else f"돌파{var[0]:.1%} {var[1]} {var[2]}"
            rows.append(dict(묶음="기본" if var is None else "돌파 변형", 설정=nm, 변형=vn, cfg=(tol, m, N, w, filt, L), var=var,
                             **{"학습 CAGR": a[0], "학습 MDD": a[1], "학습 칼마": a[2], "검증 CAGR": b_[0], "검증 MDD": b_[1],
                                "검증 칼마": b_[2], "보유 비중": pos[q.index >= OOS0].mean()}))
    A = pd.DataFrame(rows)
    A["검증 둘다넘음"] = (A["검증 CAGR"] > qh_oos[0]) & (A["검증 MDD"] > qh_oos[1])
    print(f"시험 설정: 기본 {int((A['묶음']=='기본').sum())}개, 돌파 변형 {int((A['묶음']=='돌파 변형').sum())}개")

    def other(cfg, var):
        tol, m, N, w, filt, L = cfg
        ok, det = 0, []
        for t in ["SPY", "IWM", "EWJ", "EWG"]:
            c = C[t].dropna()
            c.name = t
            pos, _ = run(c, tol, m, N, w, filt, var)
            k = stats(sim(R[t].reindex(c.index), rf.reindex(c.index), pos, L), "2000-01-03")[2]
            ok += k > hold[t][2]
            det.append(f"{t} {k:.2f}/{hold[t][2]:.2f}{'○' if k > hold[t][2] else '×'}")
        return ok, "; ".join(det)

    cands = {}
    V = A[A["묶음"] == "돌파 변형"]
    for lim in (-0.25, -0.30, -0.35):
        s = V[V["학습 MDD"] >= lim]
        if len(s):
            cands.setdefault(s["학습 CAGR"].idxmax(), []).append(f"학습 낙폭 {int(lim*100)}% 안 CAGR 1등")
    cands.setdefault(V["학습 칼마"].idxmax(), []).append("학습 칼마 1등")
    out = []
    print("=== 돌파 변형 후보 판정 (학습 숫자로만 고름)")
    for k, why in cands.items():
        r = A.loc[k]
        o, det = other(r["cfg"], r["var"])
        pos, _ = run(q, *r["cfg"][:5], r["var"])
        frac = pos[q.index >= OOS0].mean()
        hs = []
        _, tr = run(q, *r["cfg"][:5], r["var"], log=True)
        hs = [t["판단_매도"] - t["판단_매수"] for t in tr if t["판단_매도"] is not None]
        p95 = rand_hold(rq, rfq, frac, float(np.mean(hs)) if hs else 20, 7)
        c1, c2, c3, c4 = True, bool(r["검증 둘다넘음"]), o >= 3, r["검증 칼마"] > p95
        npass = sum([c1, c2, c3, c4])
        out.append(dict(설정=r["설정"], 변형=r["변형"], 고른이유=" / ".join(why), **{k2: r[k2] for k2 in
                        ["학습 CAGR", "학습 MDD", "검증 CAGR", "검증 MDD", "검증 칼마", "보유 비중"]},
                        다른시장=f"{o}/4", 무작위95=p95, 통과수=npass, 상세=det))
        print(f"  [{npass}/4] {r['설정']} · {r['변형']}  ({' / '.join(why)})")
        print(f"      학습 {r['학습 CAGR']:.1%}/{r['학습 MDD']:.1%}  검증 {r['검증 CAGR']:.1%}/{r['검증 MDD']:.1%} 칼마 {r['검증 칼마']:.2f} "
              f"(무작위 95%선 {p95:.2f})  보유 {r['보유 비중']:.0%}  다른시장 {o}/4: {det}")
    pd.DataFrame(out).to_csv(f"{OUT}/candidates.csv", index=False)
    A.drop(columns=["cfg", "var"]).to_csv(f"{OUT}/all.csv", index=False)
    if not any(o["통과수"] == 4 for o in out):
        print(">>> 통과 없음.")
    else:
        print(">>> 통과 있음.")

    # 같은 기본 설정에서 기본 vs 변형 (참고)
    B = A[A["묶음"] == "기본"].set_index("설정")
    imp = []
    for nm, g in A[A["묶음"] == "돌파 변형"].groupby("설정"):
        imp.append(dict(설정=nm, 기본검증=B.loc[nm, "검증 CAGR"], 변형검증최고=g["검증 CAGR"].max(),
                        기본비중=B.loc[nm, "보유 비중"], 변형비중평균=g["보유 비중"].mean()))
    imp = pd.DataFrame(imp)
    print(f"참고: 같은 기본 설정 96개에서 돌파 변형을 걸면 검증 CAGR 평균 {imp['기본검증'].mean():.1%} → 변형 12가지 중 최고의 평균 {imp['변형검증최고'].mean():.1%}, "
          f"보유 비중 {imp['기본비중'].mean():.0%} → {imp['변형비중평균'].mean():.0%}")
    for g, s in A.groupby("묶음"):
        print(f"  {g}: {len(s)}개, 검증 둘다 넘음 {int(s['검증 둘다넘음'].sum())}, 검증 CAGR 최고 {s['검증 CAGR'].max():.1%}, 중앙값 {s['검증 CAGR'].median():.1%}")

    # ---- 매매 기록: 지난 라운드 후보(±1% 3선 피보252 꼭지점5, 필터 없음)와 같은 설정의 변형
    EX = (0.01, 3, 252, 5, False)
    best_var = A[(A["설정"].str.startswith("합류 ±1% 3선 피보252 꼭지점5 ×1.0")) & (A["묶음"] == "돌파 변형")]
    best_var = best_var.loc[best_var["학습 칼마"].idxmax(), "var"]
    print(f"매매 기록 설정: ±1% 3선 피보252 꼭지점5 필터 없음, 변형은 같은 설정 중 학습 칼마 1등 {best_var}")
    sup, res, sa, sb, ra, rb, lastH = tl_lines(q, 5)
    d = q.index
    v = q.values
    logs = []
    for tag, var in (("기본", None), ("변형", best_var)):
        _, tr = run(q, *EX, var, log=True)
        for t in tr:
            i, j = t["판단_매수"], t["판단_매도"]
            ei = min(i + 1, len(v) - 1)
            xj = min(j + 1, len(v) - 1) if j is not None else len(v) - 1
            nxt = [u["판단_매수"] for u in tr if u["판단_매수"] > (j if j is not None else 10**9)]
            nx = min(nxt[0] + 1, len(v) - 1) if nxt else None
            missed = v[nx] / v[xj] - 1 if nx is not None else v[-1] / v[xj] - 1
            peak_gap = v[xj:(nx if nx else len(v) - 1) + 1].max() / v[xj] - 1
            logs.append(dict(규칙=tag, 매수판단일=d[i].date(), 매수일=d[ei].date(), 매수가=v[ei], 매도판단일=d[j].date() if j is not None else "",
                             매도일=d[xj].date() if j is not None else "", 매도가=v[xj] if j is not None else np.nan, 이유=t["이유"],
                             수익=v[xj] / v[ei] - 1, 보유일=xj - ei, 돌파횟수=t["돌파횟수"],
                             다음매수일=d[nx].date() if nx is not None else "", 쉬는동안QQQ=missed, 쉬는동안최고=peak_gap,
                             매수때지지선=sup[i], 매수때저항선=res[i], 지지꼭지점=f"{d[sa[i]].date()},{d[sb[i]].date()}" if sa[i] >= 0 else "",
                             저항꼭지점=f"{d[ra[i]].date()},{d[rb[i]].date()}" if ra[i] >= 0 else "",
                             매도때선=(res[j] if j is not None else np.nan), 사건="; ".join(f"{d[e[0]].date()} {e[1]} {e[2]:.2f}" for e in t["사건"])))
    Lg = pd.DataFrame(logs)
    Lg.to_csv(f"{OUT}/trades.csv", index=False)
    for tag in ("기본", "변형"):
        s = Lg[(Lg["규칙"] == tag) & (pd.to_datetime(Lg["매수일"]) >= OOS0)]
        if len(s):
            print(f"[{tag}] 2015~ 매매 {len(s)}번, 승률 {(s['수익'] > 0).mean():.0%}, 평균 {s['수익'].mean():.2%}, 평균 보유 {s['보유일'].mean():.0f}일, "
                  f"이유별 {s['이유'].value_counts().to_dict()}")
    try:
        charts(q, Lg, sup, res, sa, sb, ra, rb)
    except Exception as e:  # 차트 실패해도 결과는 남김
        print("차트 실패:", e)
    print("저장:", OUT)


def charts(q, Lg, sup, res, sa, sb, ra, rb):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d, v = q.index, q.values
    pos_of = {x.date(): k for k, x in enumerate(d)}
    o = Lg[pd.to_datetime(Lg["매수일"]) >= OOS0]
    b = o[o["규칙"] == "기본"]
    picks = []
    t1 = b[b["이유"] == "상단 도달"].sort_values("쉬는동안QQQ", ascending=False).head(1)
    t2 = b[b["이유"].isin(["하단 이탈", "매수가 -8%"])].sort_values("수익").head(1)
    t3 = o[(o["규칙"] == "변형") & (o["돌파횟수"] > 0)].sort_values("수익", ascending=False).head(1)
    for nm, t in (("1_상단매도후놓침", t1), ("2_하단이탈손실", t2), ("3_돌파변형", t3)):
        if len(t):
            picks.append((nm, t.iloc[0]))
    for nm, t in picks:
        i = pos_of[t["매수판단일"]]
        j = pos_of[t["매도판단일"]] if t["매도판단일"] != "" else len(v) - 1
        nx = pos_of[t["다음매수일"]] if t["다음매수일"] != "" else min(j + 80, len(v) - 1)
        a0, a1 = max(0, i - 160), min(len(v) - 1, max(nx, j) + 15)
        fig, ax = plt.subplots(figsize=(9, 4.2))
        ax.plot(d[a0:a1], v[a0:a1], color="#222", lw=1.1, label="QQQ 종가")
        for n_, col in ((50, "#7aa6d8"), (100, "#a58fd0"), (200, "#d8a07a")):
            ax.plot(d[a0:a1], q.rolling(n_).mean().values[a0:a1], color=col, lw=0.8, label=f"{n_}일선")
        if sa[i] >= 0:
            x = np.arange(sa[i], j + 1)
            y = v[sa[i]] + (v[sb[i]] - v[sa[i]]) / (sb[i] - sa[i]) * (x - sa[i])
            ax.plot(d[x], y, color="#2e8b57", lw=1.4, ls="--", label="지지선(매수일까지 데이터)")
        if ra[i] >= 0:
            x = np.arange(ra[i], j + 1)
            y = v[ra[i]] + (v[rb[i]] - v[ra[i]]) / (rb[i] - ra[i]) * (x - ra[i])
            ax.plot(d[x], y, color="#c0392b", lw=1.4, ls="--", label="저항선(매수일까지 데이터)")
        if ra[j] >= 0 and ra[j] != ra[i]:
            x = np.arange(ra[j], j + 1)
            y = v[ra[j]] + (v[rb[j]] - v[ra[j]]) / (rb[j] - ra[j]) * (x - ra[j])
            ax.plot(d[x], y, color="#e67e22", lw=1.2, ls=":", label="매도일에 쓴 저항선")
        hi = q.rolling(252).max().values[i]
        lo = q.rolling(252).min().values[i]
        for r_ in (0.382, 0.5, 0.618):
            ax.hlines(hi - r_ * (hi - lo), d[max(a0, i - 40)], d[min(i + 40, a1 - 1)], color="#999", lw=0.7, ls="-.")
        ei, xj = min(i + 1, len(v) - 1), min(j + 1, len(v) - 1)
        ax.scatter([d[ei]], [v[ei]], marker="^", color="#2e8b57", s=70, zorder=5, label=f"매수 {t['매수일']}")
        if t["매도판단일"] != "":
            ax.scatter([d[xj]], [v[xj]], marker="v", color="#c0392b", s=70, zorder=5, label=f"매도 {t['매도일']} ({t['수익']:+.1%})")
        if t["다음매수일"] != "":
            ax.scatter([d[nx]], [v[nx]], marker="^", color="#888", s=50, zorder=5, label=f"다음 매수 {t['다음매수일']}")
            ax.axvspan(d[xj], d[nx], color="#f3d9d9", alpha=0.5)
        ax.set_ylim(v[a0:a1].min() * 0.95, v[a0:a1].max() * 1.05)
        ax.legend(fontsize=6.5, loc="upper left", ncol=2)
        ax.set_title(nm)
        fig.tight_layout()
        fig.savefig(f"{OUT}/ex_{nm}.png", dpi=140)
        plt.close(fig)
    print("차트:", [p[0] for p in picks])


if __name__ == "__main__":
    main()
