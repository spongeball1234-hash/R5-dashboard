"""gianluca21: 지안루카 브루니 '가치구간 되돌림' 장중 전략 검증 (연구용, 주문·증권사 연결 없음).

이미지 규칙(다른 채널 정리본)을 옮긴 것
  하루: 선물은 뉴욕 18시 시작(야간 포함), ETF는 정규장.
  가치구간(VA): 봉마다 거래량을 고가~저가에 고르게 나눠 하루 분포를 만들고, 가장 많은 가격대에서 양옆으로 넓혀 70%.
  추세: 전날 VA가 그 전날보다 상단·하단 모두 높으면 오늘 롱만, 모두 낮으면 숏만 (실시간으로 알 수 있는 값).
  구조: 오늘 처음 전날 VAH 위로 마감하면 돌파. 그 전 오늘 최저가가 구조 저점, 돌파 뒤 최고가가 구조 고점. 구조 저점 아래 마감이면 그날 끝.
  진입: 돌파 뒤 가격이 VA로 되돌아와(저가 <= VAH) 닿은 봉부터 w봉 안에, 종가 >= VAH + m 이고 직전 봉 고가 + m 위 마감(장악형),
        거래량이 '직전 봉보다 크고 20봉 평균보다 큼'이 아니면 그 종가에 진입. 하루 첫 신호만.
  청산: 손절 신호봉 저가, 목표 R배(구조 고점이 그 사이면 구조 고점), 장 끝 정리. 같은 봉에 둘 다 닿으면 손절.
  변동성 상태: ATR(14)의 200봉 백분위. 75 넘는 '극단' 빼기 선택. 상태 나이 = 백분위 구간(0-25/25-50/50-75/75-100)이 바뀐 뒤 지난 봉 수
               (원문은 베이지안 변화점 모델, 여기선 단순화).
  승패 규칙(선택): 직전 신호가 졌으면 이번 신호는 건너뛰되, 가상 승패는 기록.
  크기: 점수(높은 변동성 51~75, 새 상태 30봉 미만, 연패 뒤 첫 승 다음, 거래량이 직전 봉보다 작음, 뉴욕 정규장) 5점 위험 5%, 4점 2.5%, 3점 2%, 2점 1.67%, 1점 이하 0.5%.
        선물은 노출 10배 제한. 주식(QQQ·TQQQ)은 롱만, 노출 100% 제한(현금 계좌).
네 기준 (장중 데이터가 짧아 이렇게 바꿈, 신뢰도 낮음)
  1 1시간봉 약 730일의 앞 절반으로만 설정을 고름(앞 칼마 1등, 매매 20번 이상)
  2 뒤 절반에서 CAGR·MDD 모두 같은 기간 QQQ 보유보다 나음
  3 같은 설정을 ES(S&P 선물)에 적용해 뒤 절반 칼마 > ES 보유
  4 뒤 절반 칼마 > 같은 매매 수·방향·보유 봉 수·노출을 무작위 시점에 둔 300개의 95% 선
"""
import os
import sys
import numpy as np
import pandas as pd

FAKE = "--fake" in sys.argv
OUT = "results_gianluca21"
os.makedirs(OUT, exist_ok=True)
TICK = {"NQ=F": ("fut", 0.5), "ES=F": ("fut", 0.5), "QQQ": ("etf", 2.0), "SPY": ("etf", 2.0), "TQQQ": ("etf", 2.0)}


def fake(t, iv):
    rng = np.random.default_rng(abs(hash((t, iv))) % 2 ** 32)
    days = 60 if iv == "15m" else 730
    step = 15 if iv == "15m" else 60
    idx = pd.date_range(end=pd.Timestamp("2026-12-16 16:00", tz="America/New_York"), periods=days * 24 * 60 // step, freq=f"{step}min")
    if TICK[t][0] == "fut":
        idx = idx[(idx.weekday < 5) & (idx.hour != 17)]
    else:
        idx = idx[(idx.weekday < 5) & (idx.hour * 60 + idx.minute >= 570) & (idx.hour < 16)]
    n = len(idx)
    vol = 0.003 * np.exp(np.cumsum(rng.normal(0, 0.03, n)) * 0.1)
    c = 20000 * np.exp(np.cumsum(rng.normal(0.00002, 1, n) * vol))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, vol / 2)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, vol / 2)))
    return pd.DataFrame({"Open": o, "High": h, "Low": lo, "Close": c, "Volume": rng.lognormal(8, 0.6, n)}, idx)


def get(t, iv):
    if FAKE:
        return fake(t, iv)
    import yfinance as yf
    per = {"15m": "60d", "60m": "730d", "1d": "max"}[iv]
    d = yf.download(t, period=per, interval=iv, prepost=(TICK[t][0] == "fut"), auto_adjust=False, progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if d.index.tz is None:
        d.index = d.index.tz_localize("UTC")
    d.index = d.index.tz_convert("America/New_York")
    if TICK[t][0] == "etf":
        m = d.index.hour * 60 + d.index.minute
        d = d[(m >= 570) & (m < 960)]
    return d


class Prep:
    def __init__(self, d, kind):
        self.idx = d.index
        self.O, self.H, self.L, self.C, self.V = (d[k].values.astype(float) for k in ("Open", "High", "Low", "Close", "Volume"))
        n = len(d)
        key = (d.index + pd.Timedelta(hours=6)).date if kind == "fut" else d.index.date
        self.day = pd.factorize(pd.Index(key))[0]
        m = d.index.hour * 60 + d.index.minute
        self.ny = ((m >= 570) & (m < 960))
        tr = np.maximum(self.H - self.L, np.maximum(abs(self.H - np.r_[self.C[0], self.C[:-1]]), abs(self.L - np.r_[self.C[0], self.C[:-1]])))
        atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean()
        self.atrp = atr.rolling(200).apply(lambda x: (x[:-1] < x[-1]).mean() * 100, raw=True).values
        b = np.digitize(np.nan_to_num(self.atrp, nan=50), [25, 50, 75])
        age = np.zeros(n)
        for i in range(1, n):
            age[i] = age[i - 1] + 1 if b[i] == b[i - 1] else 0
        self.age = age
        self.vavg = pd.Series(self.V).rolling(20).mean().values
        # 하루 가치구간
        nd = self.day.max() + 1
        self.vah, self.val = np.full(nd, np.nan), np.full(nd, np.nan)
        self.dstart = np.searchsorted(self.day, np.arange(nd))
        self.dend = np.r_[self.dstart[1:], n]
        for k in range(nd):
            s, e = self.dstart[k], self.dend[k]
            if e - s < 3:
                continue
            lo, hi = self.L[s:e].min(), self.H[s:e].max()
            nb = 200
            grid = np.linspace(lo, hi, nb + 1)
            prof = np.zeros(nb)
            for i in range(s, e):
                a = np.searchsorted(grid, self.L[i], "right") - 1
                z = max(a, np.searchsorted(grid, self.H[i], "left") - 1)
                a, z = min(max(a, 0), nb - 1), min(max(z, 0), nb - 1)
                prof[a:z + 1] += self.V[i] / (z - a + 1)
            if prof.sum() <= 0:
                continue
            p = int(prof.argmax())
            a = z = p
            tot = prof[p]
            while tot < 0.7 * prof.sum():
                up = prof[z + 1] if z + 1 < nb else -1
                dn = prof[a - 1] if a - 1 >= 0 else -1
                if up >= dn:
                    z += 1
                    tot += up
                else:
                    a -= 1
                    tot += dn
            self.val[k], self.vah[k] = grid[a], grid[z + 1]


def run(P, cost_bp, m_bp=1.0, R=2.0, skip_extreme=False, wl_rule=True, touch_w=2, struct_cap=True, sides=("L", "S"), score_size=True, cap=10.0):
    tr = []
    last_res = None
    streak = 0
    prev_after_streak = False
    nd = len(P.vah)
    for k in range(2, nd):
        if np.isnan(P.vah[k - 1]) or np.isnan(P.vah[k - 2]):
            continue
        up = P.vah[k - 1] > P.vah[k - 2] and P.val[k - 1] > P.val[k - 2]
        dn = P.vah[k - 1] < P.vah[k - 2] and P.val[k - 1] < P.val[k - 2]
        side = "L" if up else ("S" if dn else None)
        if side is None or side not in sides:
            continue
        sg = 1 if side == "L" else -1
        lvl = P.vah[k - 1] if side == "L" else P.val[k - 1]
        s, e = P.dstart[k], P.dend[k]
        brk = None
        touch = None
        for i in range(s + 1, e - 1):
            c = P.C[i]
            mm = lvl * m_bp / 1e4
            if brk is None:
                if sg * (c - lvl) > 0:
                    brk = i
                    slo = (P.L[s:i + 1].min() if sg > 0 else P.H[s:i + 1].max())
                    shi = P.H[i] if sg > 0 else P.L[i]
                continue
            shi = max(shi, P.H[i]) if sg > 0 else min(shi, P.L[i])
            if sg * (c - slo) < 0:
                break
            if (P.L[i] <= lvl) if sg > 0 else (P.H[i] >= lvl):
                touch = i
            if touch is None or i - touch >= touch_w:
                continue
            eng = sg * (c - lvl) >= mm and (c >= P.H[i - 1] + mm if sg > 0 else c <= P.L[i - 1] - mm)
            vol_ok = not (P.V[i] > P.V[i - 1] and P.V[i] > np.nan_to_num(P.vavg[i], nan=np.inf))
            if not (eng and vol_ok):
                continue
            ap = P.atrp[i]
            if np.isnan(ap) or (skip_extreme and ap > 75):
                break
            ep = c
            stop = P.L[i] if sg > 0 else P.H[i]
            risk = abs(ep - stop)
            if risk <= 0:
                break
            tgt = ep + sg * R * risk
            if struct_cap and sg * (shi - ep) > 0 and sg * (shi - tgt) < 0:
                tgt = shi
            x, xp, why = None, None, None
            for u in range(i + 1, e):
                hit_s = (P.L[u] <= stop) if sg > 0 else (P.H[u] >= stop)
                hit_t = (P.H[u] >= tgt) if sg > 0 else (P.L[u] <= tgt)
                if hit_s:
                    x, xp, why = u, (min(P.O[u], stop) if sg > 0 else max(P.O[u], stop)), "손절"
                    break
                if hit_t:
                    x, xp, why = u, (max(P.O[u], tgt) if sg > 0 else min(P.O[u], tgt)), "목표"
                    break
            if x is None:
                x, xp, why = e - 1, P.C[e - 1], "장 끝"
            ret = sg * (xp - ep) / ep - 2 * cost_bp / 1e4
            Rm = ret * ep / risk
            score = int(50 < ap <= 75) + int(P.age[i] < 30) + int(prev_after_streak) + int(P.V[i] < P.V[i - 1]) + int(P.ny[i])
            rk = {5: 0.05, 4: 0.025, 3: 0.02, 2: 0.0167}.get(score, 0.005) if score_size else 0.01
            expo = min(cap, rk * ep / risk)
            taken = not (wl_rule and last_res is not None and last_res <= 0)
            if taken:
                tr.append(dict(e=i, x=x, ep=ep, stop=stop, side=side, ret=ret, R=Rm, why=why, score=score, expo=expo, atrp=ap, age=P.age[i]))
            prev_after_streak = (Rm > 0 and streak >= 2)
            streak = streak + 1 if Rm <= 0 else 0
            last_res = Rm
            break
    return tr


def equity(P, tr):
    n = len(P.C)
    eq = np.ones(n)
    cur, last = 1.0, 0
    for t in tr:
        eq[last:t["e"] + 1] = cur
        sg = 1 if t["side"] == "L" else -1
        for kk in range(t["e"] + 1, t["x"]):
            eq[kk] = cur * (1 + t["expo"] * sg * (P.C[kk] - t["ep"]) / t["ep"])
        cur *= max(1e-6, 1 + t["expo"] * t["ret"])
        eq[t["x"]] = cur
        last = t["x"]
    eq[last:] = cur
    return pd.Series(eq, P.idx)


def st(eq, a=None, b=None):
    x = eq.loc[a:b] if (a is not None or b is not None) else eq
    x = x.groupby(x.index.date).last()
    if len(x) < 5:
        return dict(cagr=np.nan, mdd=np.nan, calmar=np.nan, tot=np.nan)
    yrs = (pd.Timestamp(x.index[-1]) - pd.Timestamp(x.index[0])).days / 365.25
    tot = x.iloc[-1] / x.iloc[0] - 1
    cagr = (1 + tot) ** (1 / max(yrs, 0.05)) - 1
    mdd = (x / x.cummax() - 1).min()
    return dict(cagr=cagr, mdd=mdd, calmar=cagr / abs(mdd) if mdd < 0 else np.nan, tot=tot)


def hold(P):
    return pd.Series(P.C / P.C[0], P.idx)


def rs(tr):
    if not tr:
        return dict(n=0, win=np.nan, avgR=np.nan)
    R = np.array([t["R"] for t in tr])
    return dict(n=len(R), win=float((R > 0).mean()), avgR=float(R.mean()))


def rand_p95(P, tr, split, n=300, seed=7):
    rng = np.random.default_rng(seed)
    k0 = int(np.searchsorted(P.idx, split))
    tb = [t for t in tr if t["e"] >= k0]
    if len(tb) < 5:
        return np.nan
    N = len(P.C)
    out = []
    for _ in range(n):
        ft = []
        for t in tb:
            h = max(1, t["x"] - t["e"])
            e = int(rng.integers(k0, N - h - 1))
            sg = 1 if t["side"] == "L" else -1
            ft.append(dict(e=e, x=e + h, ep=P.C[e], side=t["side"], ret=sg * (P.C[e + h] - P.C[e]) / P.C[e] - 1e-4, expo=t["expo"]))
        ft.sort(key=lambda z: z["e"])
        ok, last = [], -1
        for z in ft:
            if z["e"] > last:
                ok.append(z)
                last = z["x"]
        out.append(st(equity(P, ok), split)["calmar"])
    return float(np.nanpercentile(out, 95))


GRID = [dict(m_bp=m, R=R, skip_extreme=x, wl_rule=w, touch_w=tw, struct_cap=sc)
        for m in (0.5, 1.0, 2.0) for R in (1.5, 2.0, 3.0) for x in (False, True) for w in (True, False) for tw in (1, 2, 3) for sc in (True, False)]


def pname(p):
    return (f"돌파폭 {p['m_bp']}bp, 목표 {p['R']}R, 극단 변동성 {'제외' if p['skip_extreme'] else '포함'}, "
            f"패배 뒤 {'건너뜀' if p['wl_rule'] else '그대로'}, 닿은 뒤 {p['touch_w']}봉 안, 구조 고점 정리 {'함' if p['struct_cap'] else '안 함'}")


def main():
    print(__doc__)
    P = {}
    for t in TICK:
        for iv in ("60m", "15m"):
            try:
                d = get(t, iv)
                P[(t, iv)] = Prep(d, TICK[t][0])
                print(f"  {t} {iv}: {len(d)}봉, {d.index[0]} ~ {d.index[-1]}, 하루 {P[(t, iv)].day.max() + 1}개")
            except Exception as ex:  # noqa: BLE001
                print("  못 받음", t, iv, ex)
    nq = P[("NQ=F", "60m")]
    split = nq.idx[0] + (nq.idx[-1] - nq.idx[0]) / 2
    print(f"앞 절반 ~{split.date()}, 뒤 절반 {split.date()}~")
    qq = P[("QQQ", "60m")]
    qb, qa = st(hold(qq), split), st(hold(qq), None, split)
    print(f"QQQ 보유: 앞 {qa['cagr']:.1%}/{qa['mdd']:.1%}, 뒤 {qb['cagr']:.1%}/{qb['mdd']:.1%} 칼마 {qb['calmar']:.2f}")
    nh = st(hold(nq), split)
    print(f"NQ 보유 뒤 {nh['cagr']:.1%}/{nh['mdd']:.1%}")
    rows, keep = [], {}
    for gi, p in enumerate(GRID):
        tr = run(nq, TICK["NQ=F"][1], **p)
        eq = equity(nq, tr)
        a, b = st(eq, None, split), st(eq, split)
        ta = [t for t in tr if nq.idx[t["e"]] < split]
        tb = [t for t in tr if nq.idx[t["e"]] >= split]
        ra, rb = rs(ta), rs(tb)
        rows.append(dict(gi=gi, 설정=pname(p), 앞CAGR=a["cagr"], 앞MDD=a["mdd"], 앞칼마=a["calmar"], 앞매매=ra["n"], 앞승률=ra["win"], 앞평균R=ra["avgR"],
                         뒤CAGR=b["cagr"], 뒤MDD=b["mdd"], 뒤칼마=b["calmar"], 뒤매매=rb["n"], 뒤승률=rb["win"], 뒤평균R=rb["avgR"]))
        keep[gi] = (tr, eq)
    A = pd.DataFrame(rows)
    A["QQQ둘다"] = (A["뒤CAGR"] > qb["cagr"]) & (A["뒤MDD"] > qb["mdd"])
    A.to_csv(f"{OUT}/grid_nq60.csv", index=False)
    print(f"NQ 1시간봉 설정 {len(A)}개: 뒤 절반 평균R 중앙값 {A['뒤평균R'].median():.2f}, 승률 중앙값 {A['뒤승률'].median():.0%}, 매매 중앙값 {A['뒤매매'].median():.0f}번, "
          f"뒤 CAGR 중앙값 {A['뒤CAGR'].median():.1%} (최고 {A['뒤CAGR'].max():.1%}), MDD 중앙값 {A['뒤MDD'].median():.1%}, QQQ 둘 다 넘음 {int(A['QQQ둘다'].sum())}개")
    print(f"  앞 절반 평균R 중앙값 {A['앞평균R'].median():.2f}, 승률 {A['앞승률'].median():.0%}, 매매 {A['앞매매'].median():.0f}번")
    A["구조정리"] = [g["struct_cap"] for g in GRID]
    print("  구조 고점 정리 여부별 평균R 중앙값(앞/뒤):", A.groupby("구조정리")[["앞평균R", "뒤평균R"]].median().round(2).to_dict("index"))
    print(f"  평균R이 0보다 큰 설정: 앞 {int((A['앞평균R'] > 0).sum())}개, 뒤 {int((A['뒤평균R'] > 0).sum())}개, 뒤 +0.2R 이상 {int((A['뒤평균R'] >= 0.2).sum())}개 / {len(A)}")
    s_ = A[A["앞매매"] >= 20]
    if not len(s_):
        print("앞 절반 매매 20번 넘는 설정 없음")
        return
    gi = int(s_.loc[s_["앞칼마"].idxmax(), "gi"])
    p = GRID[gi]
    row = A.loc[gi]
    tr, eq = keep[gi]
    c2 = bool(row["QQQ둘다"])
    es = P[("ES=F", "60m")]
    tre = run(es, TICK["ES=F"][1], **p)
    esb, esh = st(equity(es, tre), split), st(hold(es), split)
    c3 = bool(esb["calmar"] > esh["calmar"])
    p95 = rand_p95(nq, tr, split)
    c4 = bool(row["뒤칼마"] > p95)
    npass = 1 + c2 + c3 + c4
    print(f"=== 고른 설정 (앞 절반 칼마 1등): {pname(p)}")
    print(f"  [{npass}/4] 앞 {row['앞CAGR']:.1%}/{row['앞MDD']:.1%} 매매 {row['앞매매']} 승률 {row['앞승률']:.0%} 평균 {row['앞평균R']:.2f}R")
    print(f"  뒤 {row['뒤CAGR']:.1%}/{row['뒤MDD']:.1%} 칼마 {row['뒤칼마']:.2f} 매매 {row['뒤매매']} 승률 {row['뒤승률']:.0%} 평균 {row['뒤평균R']:.2f}R "
          f"(QQQ {qb['cagr']:.1%}/{qb['mdd']:.1%}) 기준2 {'통과' if c2 else '실패'}")
    print(f"  ES 뒤 {esb['cagr']:.1%}/{esb['mdd']:.1%} 칼마 {esb['calmar']:.2f} vs 보유 {esh['calmar']:.2f} 기준3 {'통과' if c3 else '실패'}")
    print(f"  무작위 95%선 칼마 {p95:.2f} 기준4 {'통과' if c4 else '실패'}")
    T = pd.DataFrame([dict(시각=nq.idx[t["e"]], 방향=t["side"], 점수=t["score"], ATR백분위=t["atrp"], 상태나이=t["age"], R=t["R"], 청산=t["why"], 노출=t["expo"]) for t in tr])
    T.to_csv(f"{OUT}/trades_nq60.csv", index=False)
    if len(T):
        T["변동성"] = pd.cut(T["ATR백분위"], [-1, 25, 50, 75, 101], labels=["낮음", "중간", "높음", "극단"])
        print("  변동성별 평균R:", T.groupby("변동성", observed=True)["R"].agg(["count", "mean"]).round(2).to_dict("index"))
        print("  점수별 평균R:", T.groupby("점수")["R"].agg(["count", "mean"]).round(2).to_dict("index"))
        print("  청산 이유별:", T.groupby("청산")["R"].agg(["count", "mean"]).round(2).to_dict("index"))
        print("  방향별 평균R:", T.groupby("방향")["R"].agg(["count", "mean"]).round(2).to_dict("index"))
        T["새상태"] = T["상태나이"] < 30
        print("  새 상태(30봉 미만) 평균R:", T.groupby("새상태")["R"].agg(["count", "mean"]).round(2).to_dict("index"))
    # 위험 1% 고정 크기
    eqf = equity(nq, run(nq, TICK["NQ=F"][1], score_size=False, **p))
    print(f"  위험 1% 고정 크기: 뒤 {st(eqf, split)['cagr']:.1%}/{st(eqf, split)['mdd']:.1%}")
    # 주식만: QQQ·TQQQ 자체 봉으로 롱만, 현금 1배
    for t in ("QQQ", "TQQQ", "SPY"):
        if (t, "60m") not in P:
            continue
        Px = P[(t, "60m")]
        for lab, pp in (("고른 설정", p),):
            trq = run(Px, TICK[t][1], sides=("L",), cap=1.0, **pp)
            eqq = equity(Px, trq)
            a, b = st(eqq, None, split), st(eqq, split)
            hb = st(hold(Px), split)
            rr = rs([z for z in trq if Px.idx[z["e"]] >= split])
            print(f"  {t} 1시간봉 롱만(현금 1배) {lab}: 앞 {a['cagr']:.1%}/{a['mdd']:.1%}, 뒤 {b['cagr']:.1%}/{b['mdd']:.1%} 칼마 {b['calmar']:.2f}, "
                  f"뒤 매매 {rr['n']} 승률 {rr['win']:.0%} 평균 {rr['avgR']:.2f}R  (보유 뒤 {hb['cagr']:.1%}/{hb['mdd']:.1%})")
        cnt = 0
        for pp in GRID:
            b = st(equity(Px, run(Px, TICK[t][1], sides=("L",), cap=1.0, **pp)), split)
            cnt += int(b["cagr"] > qb["cagr"] and b["mdd"] > qb["mdd"])
        print(f"    {t} 롱만 {len(GRID)}개 중 뒤 절반 QQQ 둘 다 넘음 {cnt}개")
    # 15분봉 60일 (원래 주기)
    for t in ("NQ=F", "ES=F", "QQQ", "TQQQ"):
        if (t, "15m") in P:
            Px = P[(t, "15m")]
            sides = ("L", "S") if TICK[t][0] == "fut" else ("L",)
            cap = 10.0 if TICK[t][0] == "fut" else 1.0
            tot = []
            for pp in GRID:
                tr15 = run(Px, TICK[t][1], sides=sides, cap=cap, **pp)
                tot.append((st(equity(Px, tr15))["tot"], rs(tr15)["avgR"], rs(tr15)["n"]))
            tr15 = run(Px, TICK[t][1], sides=sides, cap=cap, **p)
            s15, r15, h15 = st(equity(Px, tr15)), rs(tr15), st(hold(Px))
            tt = np.array([z[0] for z in tot])
            print(f"  {t} 15분봉 60일 고른 설정: 수익 {s15['tot']:.1%} MDD {s15['mdd']:.1%}, 매매 {r15['n']} 승률 {r15['win']:.0%} 평균 {r15['avgR']:.2f}R "
                  f"(보유 {h15['tot']:.1%}/{h15['mdd']:.1%}); 전체 수익 중앙값 {np.nanmedian(tt):.1%}, 보유보다 나은 것 {int((tt > h15['tot']).sum())}개")
    pd.DataFrame({"전략": eq.groupby(eq.index.date).last(), "QQQ": hold(qq).groupby(qq.idx.date).last()}).to_csv(f"{OUT}/curve_nq60.csv")
    print(">>> 네 기준 다 통과" if npass == 4 else ">>> 네 기준 다 통과하지 못함")


if __name__ == "__main__":
    main()
