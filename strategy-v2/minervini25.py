"""minervini25: 마크 미너비니 '추세 템플릿' 8조건 검증 (연구용 백테스트, 증권사 연결·실거래 없음).

그림(중국어) 규칙: 아래 8개를 모두 통과한 종목만 삼
  1 종가 > 150일선, 200일선      2 150일선 > 200일선      3 200일선이 1개월(21거래일) 넘게 오름
  4 50일선 > 150일선, 200일선    5 종가 > 50일선          6 종가 >= 52주 최저 × 1.30
  7 종가 >= 52주 최고 × 0.75      8 상대강도 >= 70 (그림은 S&P 500 안 1년 수익률 순위로 대신)
  그림의 '2단계(이익·매출·이익률)'는 자료가 없어 시험하지 못함. 그림은 8조건 통과 종목의 약 95%가 2단계에서 걸러진다고 함.

내가 정한 매매 방식 (그림에는 언제 파는지·몇 종목 담는지 없음)
  종목 모음: 지금 S&P 500 구성 종목(위키백과). 지금 남은 종목만이라 생존 편향이 큼.
  상대강도: 1년 수익률 순위(그림 방식) 또는 IBD식 가중(3개월 40% + 6·9·12개월 각 20%) 순위. 기준 70 / 80 / 90.
  담는 수: 상대강도 높은 순 10개 / 20개 (각 1/K, 빈 자리는 현금) / 통과한 전부 같은 비중(전부일 때 50일선 매도판은 50자리).
  파는 법: ① 8조건 유지(다시 맞출 때 조건에서 빠지면 팜) ② 50일선 아래 마감하면 팜 ③ ②에 매수가 -8% 손절 더함.
  다시 맞추기: 매주 마지막 거래일 / 매달 마지막 거래일. ②③은 매도는 매일 보고, 새 매수는 다시 맞추는 날만.
  시장 필터 켬/끔: QQQ < 200일선이면 새로 사지 않음(①은 전부 현금).
  판단 다음 날 종가에 매매, 편도 0.1%, 남는 돈은 3개월 국채 금리. 순수 주식만.
  3×2×3×3×2×2 = 216개.

같은 네 기준 (돌리기 전에 고정)
  1 학습(2000~2014)만으로 고름: 학습 MDD -25/-30/-35% 안 CAGR 1등, 학습 칼마 1등
  2 검증(2015~) CAGR > QQQ 보유, MDD도 더 얕음
  3 다른 종목 모음(지금 S&P 400 중형주)에 같은 값을 써서 2000~ 칼마 > 그 모음 동일비중 보유
  4 검증 칼마 > 같은 날 같은 수·같은 투자 비중으로 무작위 종목을 담은 300개의 95% 선 (같은 생존 편향을 지님)
"""
import io
import os
import sys

import numpy as np
import pandas as pd

FAKE = "--fake" in sys.argv
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_minervini25")
os.makedirs(OUT, exist_ok=True)
IS0, IS1, OOS0 = "2000-01-03", "2014-12-31", "2015-01-01"
COST = 0.001
MAG7 = {"AAPL": "애플", "META": "메타", "AMZN": "아마존", "MSFT": "마이크로소프트", "TSLA": "테슬라", "GOOGL": "구글", "NVDA": "엔비디아"}


def wiki(url, lo, hi):
    import requests
    html = requests.get(url, headers={"User-Agent": "research-backtest"}, timeout=30).text
    for t in pd.read_html(io.StringIO(html)):
        col = [c for c in t.columns if str(c) in ("Symbol", "Ticker symbol", "Ticker")]
        if col and lo <= len(t) <= hi:
            sec = [c for c in t.columns if "Sector" in str(c)]
            return dict(zip(t[col[0]].astype(str).str.replace(".", "-", regex=False),
                            t[sec[0]].astype(str) if sec else [""] * len(t)))
    raise RuntimeError("표 못 찾음 " + url)


def download(ticks):
    import yfinance as yf
    out = []
    ticks = sorted(set(ticks))
    for k in range(0, len(ticks), 80):
        ch = ticks[k:k + 80]
        for _ in range(2):
            try:
                d = yf.download(ch, start="1999-06-01", auto_adjust=True, progress=False, threads=True)["Close"]
                if isinstance(d, pd.Series):
                    d = d.to_frame(ch[0])
                out.append(d)
                break
            except Exception as e:  # noqa: BLE001
                print("  다시 받음", k, e)
    C = pd.concat(out, axis=1)
    C = C.loc[:, ~C.columns.duplicated()]
    C = C.where(C > 0)
    C = C.loc[:, C.notna().sum() > 300]
    return C


def fetch():
    if FAKE:
        idx = pd.bdate_range("1999-06-01", "2026-12-17")
        rng = np.random.default_rng(5)
        def mk(n, pre):
            cols = {}
            for j in range(n):
                st = int(rng.integers(0, len(idx) // 2))
                mu = rng.normal(0.0004, 0.0004)
                r = rng.normal(mu, 0.02, len(idx) - st)
                cols[f"{pre}{j}"] = pd.Series(20 * np.exp(np.cumsum(r)), idx[st:])
            return pd.DataFrame(cols).reindex(idx)
        S, M = mk(120, "S"), mk(80, "M")
        for t in MAG7:
            S[t] = 50 * np.exp(np.cumsum(rng.normal(0.0006, 0.02, len(idx))))
        q = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.013, len(idx)))), idx)
        return S, {t: "기술" for t in S}, M, q, pd.Series(0.02, idx)
    import yfinance as yf
    spx = wiki("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", 480, 520)
    mid = wiki("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies", 380, 420)
    print(f"  S&P 500 {len(spx)}개, S&P 400 {len(mid)}개 (지금 구성)")
    S = download(list(spx))
    M = download([t for t in mid if t not in spx])
    print(f"  받은 종목: S&P 500 {S.shape[1]}개, S&P 400 {M.shape[1]}개, 마지막 날 {S.index[-1].date()}")
    q = yf.download("QQQ", start="1999-06-01", auto_adjust=True, progress=False)["Close"]
    q = q.iloc[:, 0] if isinstance(q, pd.DataFrame) else q
    irx = yf.download("^IRX", start="1999-06-01", auto_adjust=False, progress=False)["Close"]
    irx = irx.iloc[:, 0] if isinstance(irx, pd.DataFrame) else irx
    return S, spx, M, q, irx / 100


class Prep:
    def __init__(self, C, q, rf):
        C = C.ffill(limit=5)
        self.C = C
        self.idx = C.index
        R = C.pct_change(fill_method=None).clip(-0.9, 3.0)
        self.R = R.fillna(0.0).values
        m50, m150, m200 = (C.rolling(n).mean() for n in (50, 150, 200))
        lo, hi = C.rolling(252).min(), C.rolling(252).max()
        self.cond = {
            1: (C > m150) & (C > m200), 2: m150 > m200, 3: m200 > m200.shift(21), 4: (m50 > m150) & (m50 > m200),
            5: C > m50, 6: C >= lo * 1.3, 7: C >= hi * 0.75}
        base = self.cond[1]
        for k in range(2, 8):
            base = base & self.cond[k]
        self.base = base.values
        self.rs = {"1년": (C / C.shift(252) - 1).rank(axis=1, pct=True) * 100,
                   "IBD식": (0.4 * C / C.shift(63) + 0.2 * C / C.shift(126) + 0.2 * C / C.shift(189) + 0.2 * C / C.shift(252)).rank(axis=1, pct=True) * 100}
        self.rsv = {k: v.fillna(-1).values for k, v in self.rs.items()}
        self.c = C.values
        self.m50 = m50.values
        self.valid = m200.notna().values
        qq = q.reindex(self.idx).ffill()
        self.qok = (qq > qq.rolling(200).mean()).values
        self.rfd = (rf.reindex(self.idx).ffill().fillna(0.0) / 252).values
        s = pd.Series(np.arange(len(self.idx)), self.idx)
        self.reb = {"매주": np.isin(np.arange(len(s)), s.groupby(s.index.to_period("W-FRI")).max().values),
                    "매달": np.isin(np.arange(len(s)), s.groupby(s.index.to_period("M")).max().values)}


def sim(P, rsk, thr, K, ex, freq, mkt, log=False):
    n, m = P.R.shape
    slots = 50 if K == "전부" and ex != "8조건" else K
    passm = P.base & (P.rsv[rsk] >= thr)
    w = np.zeros(m)
    cash = 1.0
    ret = np.zeros(n)
    expo = np.zeros(n)
    nh = np.zeros(n, int)
    pend = None
    ent = np.full(m, np.nan)
    trades = []
    reb = P.reb[freq]
    for i in range(n):
        r = P.R[i]
        g = w @ r + cash * P.rfd[i]
        ret[i] = g
        w = w * (1 + r) / (1 + g)
        cash = cash * (1 + P.rfd[i]) / (1 + g)
        if pend is not None:
            ret[i] -= np.abs(pend - w).sum() * COST
            new_in = (pend > 0) & ~(w > 0)
            out_ = (w > 0) & ~(pend > 0)
            ent[new_in] = P.c[i][new_in]
            if log:
                for j in np.where(out_)[0]:
                    trades.append((P.idx[i], j, P.c[i][j] / ent[j] - 1))
            ent[out_] = np.nan
            w = pend
            cash = max(0.0, 1 - w.sum())
            pend = None
        expo[i] = w.sum()
        nh[i] = int((w > 0).sum())
        ok_mkt = (not mkt) or P.qok[i]
        if ex == "8조건":
            if reb[i]:
                new = np.zeros(m)
                if ok_mkt:
                    cand = np.where(passm[i])[0]
                    if len(cand):
                        if K == "전부":
                            new[cand] = 1.0 / len(cand)
                        else:
                            top = cand[np.argsort(-P.rsv[rsk][i][cand])][:K]
                            new[top] = 1.0 / K
                if np.abs(new - w).sum() > 1e-9:
                    pend = new
        else:
            held = w > 0
            sell = held & (P.c[i] < P.m50[i])
            if ex == "50일선+손절8%":
                sell |= held & (P.c[i] < ent * 0.92)
            new = w.copy()
            new[sell] = 0
            if reb[i] and ok_mkt:
                free = slots - int((new > 0).sum())
                room = max(0.0, 1 - new.sum())
                cand = np.where(passm[i] & ~(new > 0))[0]
                if free > 0 and len(cand) and room > 1e-6:
                    top = cand[np.argsort(-P.rsv[rsk][i][cand])][:free]
                    each = min(1.0 / slots, room / len(top))
                    new[top] = each
            if np.abs(new - w).sum() > 1e-9:
                pend = new
    if log:
        for j in np.where(w > 0)[0]:
            trades.append((None, j, P.c[-1][j] / ent[j] - 1))
    return pd.Series(ret, P.idx), expo, nh, trades


def stats(ret, a, b=None):
    r = ret.loc[a:b] if b else ret.loc[a:]
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = (eq / eq.cummax() - 1).min()
    return cagr, mdd, cagr / abs(mdd) if mdd < 0 else np.nan


def ew_hold(P):
    R = pd.DataFrame(P.R, P.idx).where(P.valid)
    return R.mean(axis=1).fillna(0.0)


def rand_p95(P, freq, expo, nh, seed, nrun=300):
    rng = np.random.default_rng(seed)
    reb = np.where(P.reb[freq])[0]
    oos = P.idx >= pd.Timestamp(OOS0)
    res = []
    segs = list(zip(reb[:-1], reb[1:]))
    for _ in range(nrun):
        ret = np.zeros(len(P.idx))
        for a, b in segs:
            k = nh[a + 1] if a + 1 < len(nh) else 0
            e = expo[a + 1] if a + 1 < len(expo) else 0
            sl = slice(a + 2, b + 2)
            if k > 0:
                pool = np.where(P.valid[a])[0]
                pick = rng.choice(pool, size=min(k, len(pool)), replace=False)
                ret[sl] = e * P.R[sl][:, pick].mean(axis=1) + (1 - e) * P.rfd[sl]
            else:
                ret[sl] = P.rfd[sl]
        res.append(stats(pd.Series(ret, P.idx)[oos], OOS0)[2])
    return float(np.nanpercentile(res, 95))


def name(p):
    rsk, thr, K, ex, freq, mkt = p
    return f"상대강도 {rsk} {thr} 이상 | {K}{'개' if K != '전부' else ''} | 매도 {ex} | {freq} | 시장필터 {'켬' if mkt else '끔'}"


def main():
    print(__doc__)
    S, sec, M, q, rf = fetch()
    q = q.reindex(S.index).ffill()
    rf = rf.reindex(S.index).ffill().fillna(0.0)
    P = Prep(S, q, rf)
    rq = q.pct_change(fill_method=None).fillna(0.0)
    qi, qo = stats(rq, IS0, IS1), stats(rq, OOS0)
    ew = ew_hold(P)
    ei, eo = stats(ew, IS0, IS1), stats(ew, OOS0)
    print(f"QQQ 보유: 학습 {qi[0]:.1%}/{qi[1]:.1%}  검증 {qo[0]:.1%}/{qo[1]:.1%} 칼마 {qo[2]:.2f}")
    print(f"지금 S&P 500 종목 동일비중 보유(생존 편향): 학습 {ei[0]:.1%}/{ei[1]:.1%}  검증 {eo[0]:.1%}/{eo[1]:.1%} 칼마 {eo[2]:.2f}")
    # 지금 상태
    last = P.idx[-1]
    rows = []
    for t in MAG7:
        if t in S.columns:
            j = list(S.columns).index(t)
            cs = [bool(P.cond[k].iloc[-1, j]) for k in range(1, 8)]
            rs = float(P.rs["1년"].iloc[-1, j])
            ok = sum(cs) + (rs >= 70)
            rows.append(dict(종목=MAG7[t], 티커=t, 종가=round(float(S[t].iloc[-1]), 2), **{f"조건{k}": cs[k - 1] for k in range(1, 8)},
                             상대강도=round(rs), 조건8=rs >= 70, 통과수=ok))
    mg = pd.DataFrame(rows)
    mg.to_csv(f"{OUT}/mag7.csv", index=False)
    print(f"=== 지금 상태 ({last.date()} 종가)")
    for _, r in mg.iterrows():
        print(f"  {r['종목']} {r['종가']}: {r['통과수']}/8  " + " ".join(f"{k}{'○' if r[f'조건{k}'] else '×'}" for k in range(1, 9)) + f"  상대강도 {r['상대강도']}")
    for d in [pd.Timestamp("2026-12-14"), last]:
        if d in P.idx:
            i = P.idx.get_loc(d)
            pm = P.base[i] & (P.rsv["1년"][i] >= 70)
            names = [S.columns[j] for j in np.where(pm)[0]]
            print(f"  {d.date()} S&P 500 8조건 모두 통과: {len(names)}개")
            if d == last:
                cur = pd.DataFrame({"티커": names, "업종": [sec.get(t, "") for t in names],
                                    "52주 최고 대비": [float(S[t].iloc[-1] / S[t].iloc[-252:].max() - 1) for t in names],
                                    "상대강도": [float(P.rs['1년'].iloc[-1][t]) for t in names]}).sort_values("상대강도", ascending=False)
                cur.to_csv(f"{OUT}/current_pass.csv", index=False)
                print("    업종별: " + ", ".join(f"{k} {v}" for k, v in cur["업종"].value_counts().items()))
                print("    상대강도 위 15: " + ", ".join(cur["티커"].head(15)))
    # 지난 통과 종목 수 흐름
    cnt = pd.Series((P.base & (P.rsv["1년"] >= 70)).sum(axis=1), P.idx)
    cnt.to_csv(f"{OUT}/pass_count.csv")
    print(f"  통과 종목 수: 2000~2014 중앙값 {cnt.loc[IS0:IS1].median():.0f}, 2015~ 중앙값 {cnt.loc[OOS0:].median():.0f}")
    grid = [(rsk, thr, K, ex, freq, mkt) for rsk in ("1년", "IBD식") for thr in (70, 80, 90) for K in (10, 20, "전부")
            for ex in ("8조건", "50일선", "50일선+손절8%") for freq in ("매주", "매달") for mkt in (False, True)]
    rows = []
    for p in grid:
        ret, expo, nh, _ = sim(P, *p)
        a, b = stats(ret, IS0, IS1), stats(ret, OOS0)
        rows.append(dict(설정=name(p), p=p, **{"학습 CAGR": a[0], "학습 MDD": a[1], "학습 칼마": a[2], "검증 CAGR": b[0],
                                               "검증 MDD": b[1], "검증 칼마": b[2], "투자 비중": expo[P.idx >= pd.Timestamp(OOS0)].mean()}))
    A = pd.DataFrame(rows)
    A["둘다"] = (A["검증 CAGR"] > qo[0]) & (A["검증 MDD"] > qo[1])
    print(f"시험 설정 {len(A)}개. 검증 CAGR 중앙값 {A['검증 CAGR'].median():.1%}, 최고 {A['검증 CAGR'].max():.1%}, 낙폭 중앙값 {A['검증 MDD'].median():.1%}, 투자 비중 중앙값 {A['투자 비중'].median():.0%}")
    print(f"  사후로 검증 QQQ 둘 다 넘음 {int(A['둘다'].sum())}개, 수익만 넘음 {int((A['검증 CAGR'] > qo[0]).sum())}개")
    print(f"  학습 칼마·검증 칼마 순위 상관 {A[['학습 칼마', '검증 칼마']].rank().corr().iloc[0, 1]:.2f}")
    for k, nm in enumerate(["상대강도", "기준", "담는 수", "매도", "주기", "시장필터"]):
        g = A.groupby(A["p"].map(lambda x: str(x[k]))).agg(c=("검증 CAGR", "median"), d=("검증 MDD", "median"), e=("투자 비중", "median"), s=("둘다", "sum"))
        print(f"  {nm}: " + " | ".join(f"{i_}: {r.c:.1%}/{r.d:.1%} 투자 {r.e:.0%} 둘다 {int(r.s)}" for i_, r in g.iterrows()))
    if A["둘다"].any():
        print("  사후로 둘 다 넘은 것(검증 칼마 위 5):")
        for _, r in A[A["둘다"]].sort_values("검증 칼마", ascending=False).head(5).iterrows():
            print(f"    {r['설정']}: 학습 {r['학습 CAGR']:.1%}/{r['학습 MDD']:.1%} 검증 {r['검증 CAGR']:.1%}/{r['검증 MDD']:.1%}")
    PM = Prep(M, q, rf)
    em = stats(ew_hold(PM), "2000-01-03")
    print(f"S&P 400(지금 구성, S&P 500과 겹치는 종목 뺌) 동일비중 보유 2000~: {em[0]:.1%}/{em[1]:.1%} 칼마 {em[2]:.2f}")
    cands = {}
    for lim in (-0.25, -0.30, -0.35):
        s = A[A["학습 MDD"] >= lim]
        if len(s):
            cands.setdefault(s["학습 CAGR"].idxmax(), []).append(f"학습 낙폭 {int(lim*100)}% 안 CAGR 1등")
    cands.setdefault(A["학습 칼마"].idxmax(), []).append("학습 칼마 1등")
    out = []
    print("=== 후보 판정 (학습 숫자로만 고름)")
    for k, why in cands.items():
        r = A.loc[k]
        p = r["p"]
        ret, expo, nh, tr = sim(P, *p, log=True)
        mr = sim(PM, *p)[0]
        mc = stats(mr, "2000-01-03")
        p95 = rand_p95(P, p[4], expo, nh, 7)
        c2, c3, c4 = bool(r["둘다"]), mc[2] > em[2], r["검증 칼마"] > p95
        npass = 1 + int(c2) + int(c3) + int(c4)
        to = [x for x in tr if x[0] is not None and x[0] >= pd.Timestamp(OOS0)]
        wr = np.mean([x[2] > 0 for x in to]) if to else np.nan
        avg = np.mean([x[2] for x in to]) if to else np.nan
        print(f"  [{npass}/4] {r['설정']} ({' / '.join(why)})  기준 ○{'○' if c2 else '×'}{'○' if c3 else '×'}{'○' if c4 else '×'}")
        print(f"      학습 {r['학습 CAGR']:.1%}/{r['학습 MDD']:.1%}  검증 {r['검증 CAGR']:.1%}/{r['검증 MDD']:.1%} 칼마 {r['검증 칼마']:.2f} (무작위 95%선 {p95:.2f})  "
              f"투자 비중 {r['투자 비중']:.0%}  검증 매매 {len(to)}번 승률 {wr:.0%} 평균 {avg:.1%}  S&P 400 칼마 {mc[2]:.2f} vs 보유 {em[2]:.2f}")
        held = [S.columns[j] for j in np.where(sim(P, *p)[1][-1:] > 0)[0]] if False else []
        out.append(dict(설정=r["설정"], 고른이유=" / ".join(why), **{c_: r[c_] for c_ in ["학습 CAGR", "학습 MDD", "검증 CAGR", "검증 MDD", "검증 칼마", "투자 비중"]},
                        무작위95=p95, 중형주칼마=mc[2], 중형주보유칼마=em[2], 통과수=npass, 검증매매=len(to), 승률=wr))
        pd.DataFrame({"전략": (1 + ret).cumprod(), "투자비중": expo, "보유수": nh, "QQQ": q, "동일비중": (1 + ew).cumprod()}).to_csv(f"{OUT}/curve_{len(out)}.csv")
    pd.DataFrame(out).to_csv(f"{OUT}/candidates.csv", index=False)
    A.drop(columns=["p"]).to_csv(f"{OUT}/all.csv", index=False)
    print(">>> 통과 있음." if any(o["통과수"] == 4 for o in out) else ">>> 통과 없음.")
    print("저장:", OUT)


if __name__ == "__main__":
    main()
