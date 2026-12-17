"""omar20: Omar '강한 종목의 얕은 눌림만 산다' 검증 (연구용 백테스트, 증권사 연결 없음, 순수 주식, 쉬는 돈은 현금).

이미지 규칙을 주식 매매로 바꾼 것 (옵션·공매도는 뺌)
  ① 고르기: 섹터 ETF(XLK XLF XLE XLV XLI XLY XLP XLU XLB) 중 '돌파 뒤 버티는' 섹터
       = 종가 > 50일선 이고 252일 최고 종가에서 z 안쪽. 그중 63일 수익률 상위 S개 섹터.
     그 섹터의 큰 보유 종목(지금 기준 상위 종목) 중 63일 수익률 상위 n개 = '가장 강한 것'.
     이틀 연속 크게(+b) 오른 직후에는 사지 않음.
  ② 매수점: 9일선 > 20일선(강한 추세), 최근 3일 중 2일 이상 하락으로 눌림, 종가가 9일선 +d 안쪽이고 20일선 위.
     다음 날 바로 사지 않고 (A) 시가가 전일 종가 아래로 시작했다가 전일 종가를 회복하면 전일 종가에 매수
                       (B) 최근 5일 저점(지지) 아래로 빠졌다가 종가로 회복하면 종가에 매수
     손절 = 매수한 날 저가 이탈.
  ④ 오를수록 나눠 팖: 매수가 +t1에서 절반 팔고, 나머지는 종가가 9일선(또는 20일선) 아래로 내려가면 다음 날 시가, 최대 40일.
자금: 한 종목에 20%, 동시 5종목. 비용 편도 0.1%.
같은 네 기준
  1 값은 2000~2014 학습 숫자로만 고름 (학습 칼마 1등, 학습 낙폭 -35% 안 CAGR 1등)
  2 2015~ CAGR > QQQ 보유, MDD도 더 얕음
  3 다른 종목 모음: 나스닥100 현재 종목(섹터 단계 대신 QQQ가 같은 '버팀' 조건일 때, 전체에서 63일 상위)에 같은 값 -> 칼마 > 그 모음 동일비중 보유
  4 2015~ 칼마 > 같은 매매 수·보유 기간을 무작위 종목·날짜에 둔 300개의 95% 선
한계: 섹터별 종목은 '지금' 상위 보유 종목이라 과거 그 시점 구성과 다름 -> 살아남은 강한 종목만 남는 생존 편향.
"""
import os
import sys
import numpy as np
import pandas as pd

FAKE = "--fake" in sys.argv
OUT = "results_omar20"
os.makedirs(OUT, exist_ok=True)
IS0, IS1, OOS0 = "2000-01-03", "2014-12-31", "2015-01-01"
K = 5
COST = 0.001
SECT = {
    "XLK": "AAPL MSFT NVDA AVGO ORCL CRM CSCO AMD ADBE ACN IBM QCOM TXN INTU NOW AMAT MU",
    "XLF": "BRK-B JPM V MA BAC WFC GS MS SPGI AXP C BLK SCHW PGR CB",
    "XLE": "XOM CVX COP EOG SLB WMB PSX MPC OKE KMI VLO OXY",
    "XLV": "LLY UNH JNJ ABBV MRK TMO ABT ISRG DHR AMGN PFE BSX SYK VRTX GILD",
    "XLI": "GE CAT RTX UBER HON UNP ETN BA DE LMT ADP PH GEV WM",
    "XLY": "AMZN TSLA HD MCD BKNG LOW TJX SBUX NKE CMG ORLY MAR ABNB",
    "XLP": "WMT COST PG KO PEP PM MDLZ MO CL TGT KMB GIS",
    "XLU": "NEE SO DUK CEG SRE AEP VST D PCG EXC XEL",
    "XLB": "LIN SHW APD ECL FCX NEM CTVA DD NUE DOW MLM VMC",
}
SECT = {k: v.split() for k, v in SECT.items()}
NDX = ("AAPL MSFT NVDA AMZN META GOOGL AVGO TSLA COST NFLX AMD PEP ADBE CSCO TMUS QCOM INTU TXN AMGN ISRG CMCSA BKNG HON AMAT "
       "VRTX ADP PANW SBUX GILD MU ADI LRCX MDLZ REGN INTC KLAC SNPS CDNS MAR PYPL CTAS ORLY MRVL CSX NXPI ROP ADSK PCAR MNST "
       "FTNT CPRT PAYX ROST ODFL KDP AEP FAST EA CHTR KHC EXC VRSK CTSH XEL IDXX BIIB DLTR MCHP ON LULU CSGP TTWO WBD ILMN "
       "EBAY ZS TEAM DDOG CRWD MELI ASML ABNB WDAY GEHC FANG BKR CEG DXCM MRNA SIRI LIN AZN PDD GFS CCEP TTD MDB ARM DASH").split()


def fetch():
    names = sorted(set(sum(SECT.values(), []) + NDX + list(SECT) + ["QQQ", "SPY"]))
    if FAKE:
        idx = pd.bdate_range("1999-01-01", "2026-12-15")
        rng = np.random.default_rng(5)
        D = {}
        for t in names:
            n = len(idx)
            st = int(rng.integers(0, n // 3))
            r = rng.normal(0.0004, 0.02, n) + 0.0006 * np.sin(np.arange(n) / 150 + rng.random() * 6)
            c = 20 * np.exp(np.cumsum(r))
            o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.006, n))
            h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.008, n)))
            lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.008, n)))
            D[t] = pd.DataFrame({"Open": o, "High": h, "Low": lo, "Close": c}, idx).iloc[st if t not in SECT and t not in ("QQQ", "SPY") else 0:]
        return D, pd.Series(0.02, idx)
    import yfinance as yf
    D = {}
    for t in names:
        try:
            d = yf.download(t, start="1999-01-01", auto_adjust=True, progress=False)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            d = d[["Open", "High", "Low", "Close"]].dropna()
            d = d[(d > 0).all(axis=1)]
            if len(d) > 120:
                D[t] = d
        except Exception as e:  # noqa: BLE001
            print("  못 받음", t, e)
    print(f"  받은 종목 {len(D)}개 / {len(names)}")
    irx = yf.download("^IRX", start="1999-01-01", auto_adjust=False, progress=False)["Close"]
    irx = irx.iloc[:, 0] if isinstance(irx, pd.DataFrame) else irx
    return D, irx / 100


def mat(D, ticks, idx, col):
    return np.array([D[t][col].reindex(idx).values if t in D else np.full(len(idx), np.nan) for t in ticks])


def sma(x, n):
    return pd.DataFrame(x.T).rolling(n).mean().values.T


class U:
    """종목 모음. groups: {그룹 ETF: [종목]}"""

    def __init__(self, D, groups, idx):
        self.groups = groups
        self.t = sorted({x for v in groups.values() for x in v if x in D})
        self.ti = {x: i for i, x in enumerate(self.t)}
        self.idx = idx
        self.O, self.H, self.L, self.C = (mat(D, self.t, idx, k) for k in ("Open", "High", "Low", "Close"))
        self.m9, self.m20 = sma(self.C, 9), sma(self.C, 20)
        self.r63 = self.C / np.roll(self.C, 63, axis=1) - 1
        self.r63[:, :63] = np.nan
        self.d1 = self.C / np.roll(self.C, 1, axis=1) - 1
        self.d1[:, 0] = np.nan
        self.G = list(groups)
        GC = mat(D, self.G, idx, "Close")
        self.gC = GC
        self.g50 = sma(GC, 50)
        self.g252 = pd.DataFrame(GC.T).rolling(252).max().values.T
        self.g63 = GC / np.roll(GC, 63, axis=1) - 1
        self.g63[:, :63] = np.nan
        self.mem = [np.array([self.ti[x] for x in groups[g] if x in self.ti], dtype=int) for g in self.G]
        self.first = np.array([np.argmax(~np.isnan(r)) for r in self.C])

    def picks(self, S, n, z):
        """날마다 '가장 강한' 종목 표시 (그날 종가 기준)."""
        T = len(self.idx)
        P = np.zeros((len(self.t), T), bool)
        ok = (self.gC > self.g50) & (self.gC >= self.g252 * (1 - z))
        for d in range(253, T):
            gs = [j for j in range(len(self.G)) if ok[j, d] and not np.isnan(self.g63[j, d])]
            gs = sorted(gs, key=lambda j: -self.g63[j, d])[:S]
            for j in gs:
                m = self.mem[j]
                v = self.r63[m, d]
                good = m[~np.isnan(v)]
                if not len(good):
                    continue
                top = good[np.argsort(-self.r63[good, d])[:n]]
                P[top, d] = True
        return P

    def setups(self, P, d, b):
        C, m9, m20 = self.C, self.m9, self.m20
        dn = (self.d1 < 0).astype(float)
        dn3 = dn + np.roll(dn, 1, axis=1) + np.roll(dn, 2, axis=1)
        big2 = (self.d1 > b) & (np.roll(self.d1, 1, axis=1) > b)
        with np.errstate(invalid="ignore"):
            s = P & (m9 > m20) & (dn3 >= 2) & (C <= m9 * (1 + d)) & (C > m20) & ~big2
        return s

    def trades(self, S, n, z, d, b, trig, t1, ex, P=None):
        if P is None:
            P = self.picks(S, n, z)
        st = self.setups(P, d, b)
        O, H, L, C = self.O, self.H, self.L, self.C
        mex = self.m9 if ex == 9 else self.m20
        T = len(self.idx)
        out = []
        for i in range(len(self.t)):
            days = np.nonzero(st[i])[0]
            busy = -1
            for s0 in days:
                if s0 <= busy or s0 + 2 >= T:
                    continue
                e = s0 + 1
                pc = C[i, s0]
                sup = np.nanmin(L[i, max(0, s0 - 4):s0 + 1])
                ep = None
                if trig in ("A", "AB") and O[i, e] < pc <= H[i, e]:
                    ep = pc
                if ep is None and trig in ("B", "AB") and L[i, e] < sup < C[i, e]:
                    ep = C[i, e]
                if ep is None:
                    continue
                stop = L[i, e]
                legs = []
                half = False
                x = None
                for u in range(e + 1, min(T, e + 41)):
                    if L[i, u] <= stop:
                        legs.append((u, min(O[i, u], stop), 1.0 if not half else 0.5))
                        x = u
                        break
                    if not half and H[i, u] >= ep * (1 + t1):
                        legs.append((u, max(O[i, u], ep * (1 + t1)), 0.5))
                        half = True
                    if C[i, u] < mex[i, u] and u + 1 < T:
                        legs.append((u + 1, O[i, u + 1], 0.5 if half else 1.0))
                        x = u + 1
                        break
                if x is None:
                    x = min(T - 1, e + 40)
                    legs.append((x, C[i, x], 0.5 if half else 1.0))
                out.append((i, e, ep, legs, x))
                busy = x
        out.sort(key=lambda z_: (z_[1], -np.nan_to_num(self.r63[z_[0], z_[1] - 1])))
        return out


def port(Ux, trades, rf, k=K):
    T = len(Ux.idx)
    contrib = np.zeros(T)
    used = np.zeros(T)
    active = []
    acc = []
    for (i, e, ep, legs, x) in trades:
        active = [a for a in active if a > e]
        if len(active) >= k or x <= e:
            continue
        active.append(x)
        C = Ux.C[i]
        sh = (1 - COST) / ep
        cash = 0.0
        prev = 1.0
        lg = {}
        for (u, px, f) in legs:
            lg.setdefault(u, []).append((px, f))
        sh0 = sh
        for dd in range(e, x + 1):
            for (px, f) in lg.get(dd, []):
                q = sh0 * f if f < 1 else sh
                q = min(q, sh)
                cash += q * px * (1 - COST)
                sh -= q
            c = C[dd] if not np.isnan(C[dd]) else (prev - cash) / max(sh, 1e-12)
            v = cash + sh * c
            contrib[dd] += (v / prev - 1) / k
            prev = v
            if dd < x:
                used[dd] += 1.0 / k
        acc.append((i, e, x, prev - 1))
    ret = contrib + (1 - used) * rf
    return pd.Series(ret, Ux.idx), acc


def stats(ret, a, b=None):
    x = ret.loc[a:b] if b else ret.loc[a:]
    e = (1 + x).cumprod()
    cagr = e.iloc[-1] ** (252 / len(x)) - 1
    mdd = (e / e.cummax() - 1).min()
    return cagr, mdd, cagr / abs(mdd) if mdd < 0 else np.nan


def ew_hold(Ux):
    with np.errstate(invalid="ignore", divide="ignore"):
        r = Ux.C[:, 1:] / Ux.C[:, :-1] - 1
    r = np.where(np.isfinite(r), r, np.nan)
    m = np.array([np.nanmean(col) if np.isfinite(col).any() else 0.0 for col in r.T])
    return pd.Series(np.r_[0, m], Ux.idx)


def rand_p95(Ux, acc, rf, seed, n=300):
    rng = np.random.default_rng(seed)
    k0 = int(np.searchsorted(Ux.idx, pd.Timestamp(OOS0)))
    L = [x - e for (i, e, x, r) in acc if e >= k0]
    if len(L) < 3:
        return np.nan
    T = len(Ux.idx)
    out = []
    for _ in range(n):
        tr = []
        for h in L:
            for _t in range(30):
                e = int(rng.integers(k0, T - h - 1))
                i = int(rng.integers(0, len(Ux.t)))
                if Ux.first[i] < e and not np.isnan(Ux.O[i, e]) and not np.isnan(Ux.O[i, e + h]):
                    tr.append((i, e, Ux.O[i, e], [(e + h, Ux.O[i, e + h], 1.0)], e + h))
                    break
        tr.sort(key=lambda z_: z_[1])
        r, _ = port(Ux, tr, rf)
        out.append(stats(r, OOS0)[2])
    return float(np.nanpercentile(out, 95))


GRID = [dict(S=S, n=n, z=z, d=d, b=0.04, trig=tg, t1=t1, ex=ex)
        for S in (1, 2, 3) for n in (1, 2, 3) for z in (0.03, 0.10) for d in (0.01, 0.03)
        for tg in ("A", "B", "AB") for t1 in (0.10, 0.20) for ex in (9, 20)]


def pname(p):
    tg = {"A": "저가 시작 뒤 전일 종가 회복", "B": "지지 이탈 뒤 회복", "AB": "둘 중 하나"}[p["trig"]]
    return (f"섹터 {p['S']}개·종목 {p['n']}개, 고점 {p['z']:.0%} 안, 9일선+{p['d']:.0%} 안, {tg}, "
            f"+{p['t1']:.0%} 절반, 나머지 {p['ex']}일선 이탈")


def main():
    print(__doc__)
    D, irx = fetch()
    idx = D["QQQ"].loc["2000-01-03":].index
    rf = (irx.reindex(idx).ffill().fillna(0.0) / 252).values
    qr = D["QQQ"]["Close"].reindex(idx).pct_change().fillna(0)
    qo = stats(qr, OOS0)
    print(f"QQQ 보유 검증 {qo[0]:.1%}/{qo[1]:.1%} 칼마 {qo[2]:.2f}, 학습 {stats(qr, IS0, IS1)[0]:.1%}/{stats(qr, IS0, IS1)[1]:.1%}")
    UA = U(D, SECT, idx)
    UB = U(D, {"QQQ": NDX}, idx)
    for nm, Ux in (("섹터 종목", UA), ("나스닥100", UB)):
        ew = ew_hold(Ux)
        print(f"{nm} {len(Ux.t)}종목, 동일비중 보유 2000~ {stats(ew, IS0)[0]:.1%}/{stats(ew, IS0)[1]:.1%} 칼마 {stats(ew, IS0)[2]:.2f}, "
              f"검증 {stats(ew, OOS0)[0]:.1%}/{stats(ew, OOS0)[1]:.1%}")
    ewB = stats(ew_hold(UB), IS0)
    PA, PB = {}, {}
    rows, keep = [], {}
    k0 = np.searchsorted(idx, pd.Timestamp(OOS0))
    for gi, p in enumerate(GRID):
        key = (p["S"], p["n"], p["z"])
        if key not in PA:
            PA[key] = UA.picks(*key)
        tr = UA.trades(**p, P=PA[key])
        r, acc = port(UA, tr, rf)
        a, bb = stats(r, IS0, IS1), stats(r, OOS0)
        tis = [z_ for z_ in acc if z_[1] < k0]
        too = [z_ for z_ in acc if z_[1] >= k0]
        rows.append(dict(gi=gi, 설정=pname(p), 학습CAGR=a[0], 학습MDD=a[1], 학습칼마=a[2], 검증CAGR=bb[0], 검증MDD=bb[1], 검증칼마=bb[2],
                         학습매매=len(tis), 검증매매=len(too), 학습승률=np.mean([z_[3] > 0 for z_ in tis]) if tis else np.nan,
                         검증승률=np.mean([z_[3] > 0 for z_ in too]) if too else np.nan,
                         검증평균=np.mean([z_[3] for z_ in too]) if too else np.nan,
                         평균보유=np.mean([z_[2] - z_[1] for z_ in acc]) if acc else np.nan,
                         투자비중=float(np.mean([1.0 if False else 0 for _ in [0]]))))
        keep[gi] = (r, acc)
    A = pd.DataFrame(rows)
    A["둘다"] = (A["검증CAGR"] > qo[0]) & (A["검증MDD"] > qo[1])
    A.to_csv(f"{OUT}/all.csv", index=False)
    print(f"전체 {len(A)}개: 학습 칼마 중앙값 {A['학습칼마'].median():.2f}, 검증 CAGR 중앙값 {A['검증CAGR'].median():.1%} 최고 {A['검증CAGR'].max():.1%}, "
          f"검증 MDD 중앙값 {A['검증MDD'].median():.1%}, 검증 승률 중앙값 {A['검증승률'].median():.0%}, 검증 매매 중앙값 {A['검증매매'].median():.0f}번, "
          f"평균 보유 {A['평균보유'].median():.1f}일")
    print(f"2015~ QQQ를 수익·낙폭 둘 다 넘은 설정 {int(A['둘다'].sum())}개")
    if A["둘다"].any():
        print(A[A["둘다"]].sort_values("검증CAGR", ascending=False).head(10)[["설정", "학습CAGR", "학습MDD", "검증CAGR", "검증MDD", "학습칼마"]].to_string())
    print("검증 CAGR 상위 5:")
    print(A.sort_values("검증CAGR", ascending=False).head(5)[["설정", "학습CAGR", "학습MDD", "검증CAGR", "검증MDD", "검증매매", "검증승률"]].to_string())
    for col, vals in (("trig", ("A", "B", "AB")), ("ex", (9, 20)), ("S", (1, 2, 3)), ("n", (1, 2, 3))):
        msk = {v: [gi for gi, p in enumerate(GRID) if p[col] == v] for v in vals}
        print(f"  {col}별 검증 CAGR 중앙값: " + ", ".join(f"{v}: {A.loc[m, '검증CAGR'].median():.1%}/{A.loc[m, '검증MDD'].median():.1%}" for v, m in msk.items()))

    print("=== 후보 판정 (학습 숫자로만 고름)")
    cands = {}
    s_ = A[A["학습매매"] >= 20]
    cands.setdefault(int(s_.loc[s_["학습칼마"].idxmax(), "gi"]), []).append("학습 칼마 1등")
    s2 = s_[s_["학습MDD"] >= -0.35]
    if len(s2):
        cands.setdefault(int(s2.loc[s2["학습CAGR"].idxmax(), "gi"]), []).append("학습 낙폭 -35% 안 CAGR 1등")
    C = []
    for gi, why in cands.items():
        p = GRID[gi]
        row = A.loc[gi]
        r, acc = keep[gi]
        p95 = rand_p95(UA, acc, rf, 7)
        key = (p["S"], p["n"], p["z"])
        PB.setdefault(key, UB.picks(1, p["S"] * p["n"], p["z"]))
        rb, _ = port(UB, UB.trades(**p, P=PB[key]), rf)
        ob = stats(rb, IS0)
        c2, c3, c4 = bool(row["둘다"]), ob[2] > ewB[2], row["검증칼마"] > p95
        npass = 1 + int(c2) + int(c3) + int(c4)
        print(f"  [{npass}/4] {pname(p)} ({' / '.join(why)})")
        print(f"      학습 {row['학습CAGR']:.1%}/{row['학습MDD']:.1%} 매매 {row['학습매매']}번 승률 {row['학습승률']:.0%}  "
              f"검증 {row['검증CAGR']:.1%}/{row['검증MDD']:.1%} 칼마 {row['검증칼마']:.2f} (무작위 95%선 {p95:.2f}) 매매 {row['검증매매']}번 승률 {row['검증승률']:.0%} "
              f"평균 {row['검증평균']:.1%}  나스닥100에서 칼마 {ob[2]:.2f} vs 보유 {ewB[2]:.2f} ({ob[0]:.1%}/{ob[1]:.1%})")
        C.append(dict(설정=pname(p), 고른이유=" / ".join(why), 학습CAGR=row["학습CAGR"], 학습MDD=row["학습MDD"], 검증CAGR=row["검증CAGR"],
                      검증MDD=row["검증MDD"], 검증칼마=row["검증칼마"], 무작위95=p95, 나스닥100칼마=ob[2], 보유칼마=ewB[2],
                      검증매매=row["검증매매"], 검증승률=row["검증승률"], 통과수=npass))
        yr = (1 + r).groupby(r.index.year).prod() - 1
        qy = (1 + qr).groupby(qr.index.year).prod() - 1
        print("      해마다(전략/QQQ): " + " ".join(f"{y}:{a_:.0%}/{b_:.0%}" for y, a_, b_ in zip(yr.index, yr.values, qy.values)))
        pd.DataFrame([(UA.t[i], idx[e].date(), idx[x].date(), x - e, rr) for i, e, x, rr in acc],
                     columns=["종목", "매수", "청산", "보유일", "수익"]).to_csv(f"{OUT}/trades_{gi}.csv", index=False)
        pd.DataFrame({"전략": (1 + r).cumprod(), "QQQ": (1 + qr).cumprod(), "동일비중보유": (1 + ew_hold(UA)).cumprod()}).to_csv(f"{OUT}/curve_{gi}.csv")
    pd.DataFrame(C).to_csv(f"{OUT}/candidates.csv", index=False)
    print(">>> 통과 있음." if any(c["통과수"] == 4 for c in C) else ">>> 네 기준 다 통과한 것 없음.")

    # 지금 신호
    print("=== 지금(마지막 날) 고른 종목과 눌림 신호")
    gi0 = list(cands)[0]
    p = GRID[gi0]
    P = PA[(p["S"], p["n"], p["z"])]
    st = UA.setups(P, p["d"], p["b"])
    for dd in (-3, -2, -1):
        sel = [UA.t[i] for i in np.nonzero(P[:, dd])[0]]
        sus = [UA.t[i] for i in np.nonzero(st[:, dd])[0]]
        print(f"  {idx[dd].date()}: 가장 강한 종목 {sel}, 눌림 매수 준비 {sus}")
    print("저장:", OUT)


if __name__ == "__main__":
    main()
