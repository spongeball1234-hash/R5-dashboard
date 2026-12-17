"""kellogg19: 잭 켈로그 '인기주 세 구간' 매매 검증 (연구용 백테스트, 증권사 연결 없음).

이미지 규칙을 기계적으로 바꾼 것
  첫 급등: 10일 수익률 >= G 이고, 그 사이 거래량이 50일 평균의 3배 넘은 날이 있음. 앞 120일 안에 급등이 없었던 첫 급등만.
           급등 고점 P = 급등 뒤 최고 종가, 급등 거래량 PV = 그동안 최대 거래량. 종가가 P에서 pull 이상 빠지면 '횡보 시작'으로 보고 P·PV를 고정.
  ① 횡보 하단 매수(Swing): 횡보 시작 뒤 R일 넘게 지났고, 최근 R일 종가 폭 (최고-최저)/최저 <= W,
     최근 20일 평균 거래량 >= 급등 전 50일 평균의 1.5배(거래량이 남아 있음), 종가 <= R일 최저 x (1+near) -> 다음 날 시가 매수.
     손절: 종가 < 매수 때 R일 최저 x 0.97. 익절: 종가 >= 매수 때 R일 최고. 60일 지나면 정리.
  ② 돌파 매수(Breakout): 횡보 시작 뒤 종가 > P 이고 거래량 > PV x vf -> 다음 날 시가 매수. 손절: 종가 < P(이전 고점 아래로 되돌아옴).
     '한 구간만': 종가가 매수가 +t 이상이면 팜, T일 지나면 팜.
  ③ 고점 공매도(Max Euphoria): k일 넘게 연속 상승 마감하며 그동안 +g 이상 -> 첫 하락 마감 날 -> 다음 날 시가 공매도.
     환매: 종가 <= 매수가 x (1-t) 또는 H일. 손절: 종가 > 연속 상승의 최고 종가. 손실 난 공매도에 더 얹지 않음(한 번에 한 건).
  첫 급등 하나당 ①·②는 250일까지만 봄. ②가 한 번 나오면 그 급등은 끝.

자금: 한 매매에 10%, 동시에 10건까지, 남는 돈은 현금(단기금리). 순수 주식만.
비용: 인기주 편도 0.3%(소형주 호가 차), 대형주 0.1%. 공매도 대여료 인기주 연 30%, 대형주 연 0.5% (빌릴 수 있다고 가정).
종목 모음: 인기·급등주(지금 남아 있는 이름을 나중에 고른 것 -> 생존 편향 큼), 대형주(나스닥100 현재 구성).
같은 네 기준
  1 값은 2000~2014 학습 숫자로만 고름 (학습 칼마 1등, 학습 낙폭 -35% 안 CAGR 1등, 학습 매매 15번 이상)
  2 2015~ CAGR > QQQ 보유, MDD도 더 얕음
  3 다른 종목 모음(인기주 <-> 대형주)에 같은 값을 써서 2000~ 칼마 > 그 모음 동일비중 보유
  4 2015~ 칼마 > 같은 매매 수·보유 기간을 무작위 종목·날짜에 둔 300개의 95% 선
"""
import os
import sys
import numpy as np
import pandas as pd

FAKE = "--fake" in sys.argv
OUT = "results_kellogg19"
os.makedirs(OUT, exist_ok=True)
IS0, IS1, OOS0 = "2000-01-03", "2014-12-31", "2015-01-01"
K = 10
HOT = """TSLA NFLX AMD NVDA PLUG FCEL BLDP SPWR FSLR NVAX SIRI GRPN YELP DDD SSYS CRUS MU NOK BB ZNGA ANGI ARWR SRPT ICPT INO
ACAD OPK GERN NKTR MNKD AMRN JKS CSIQ DQ SOL YY KNDI GPRO MARA RIOT GME AMC SPCE BYND ZM MRNA OCGN CLOV SNDL TLRY CGC ACB KOSS
PLTR UPST AFRM RBLX COIN HOOD DKNG LCID RIVN SOFI IONQ RGTI QBTS SMCI CVNA APP HIMS SOUN ASTS RKLB OKLO SMR ACHR JOBY NIO XPEV LI
WKHS FUBO OPEN CHPT BLNK QS VXRT CODX NNDM MVIS CELH ENPH ROKU TTD SHOP NET SNOW U DJT MSTR BITF HUT CLSK CIFR IREN WULF CRWV CRCL
ALAB TEM RDDT ARM BBAI LUNR RXRX SERV NBIS SAVA CRSP EDIT NTLA BEAM PTON W OSTK BYRN UAA GE CAR VKTX IOVA AXSM SRRK""".split()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
NDX = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "AVGO", "TSLA", "COST", "NFLX", "AMD", "PEP", "ADBE", "CSCO",
       "TMUS", "QCOM", "INTU", "TXN", "AMGN", "ISRG", "CMCSA", "BKNG", "HON", "AMAT", "VRTX", "ADP", "PANW", "SBUX",
       "GILD", "MU", "ADI", "LRCX", "MDLZ", "REGN", "INTC", "KLAC", "SNPS", "CDNS", "MAR", "PYPL", "CTAS", "ORLY",
       "MRVL", "CSX", "NXPI", "ROP", "ADSK", "PCAR", "MNST", "FTNT", "CPRT", "PAYX", "ROST", "ODFL", "KDP", "AEP",
       "FAST", "EA", "CHTR", "KHC", "EXC", "VRSK", "CTSH", "XEL", "IDXX", "BIIB", "DLTR", "MCHP", "ANSS", "ON",
       "LULU", "CSGP", "TTWO", "WBD", "ILMN", "EBAY", "ZS", "TEAM", "DDOG", "CRWD", "MELI", "ASML", "ABNB", "WDAY",
       "GEHC", "FANG", "BKR", "CEG", "DXCM", "MRNA", "SIRI", "LIN", "AZN", "PDD", "GFS", "CCEP", "TTD", "MDB", "ARM",
       "DASH"]
UNI = {"인기주": dict(tick=HOT, cost=0.003, borrow=0.30), "대형주": dict(tick=NDX, cost=0.001, borrow=0.005)}


def fetch():
    if FAKE:
        idx = pd.bdate_range("1999-06-01", "2026-12-15")
        rng = np.random.default_rng(3)
        D = {}
        for t in HOT[:30] + NDX[:30]:
            n = len(idx)
            st = int(rng.integers(0, n // 2))
            r = rng.normal(0.0005, 0.04 if t in HOT else 0.02, n)
            jumps = rng.random(n) < 0.004
            r[jumps] += rng.normal(0.15, 0.1, jumps.sum())
            c = 10 * np.exp(np.cumsum(r))
            o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.01, n))
            v = np.exp(rng.normal(13, 0.5, n)) * (1 + 5 * jumps)
            d = pd.DataFrame({"Open": o, "Close": c, "Volume": v}, idx).iloc[st:]
            D[t] = d
        q = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.013, len(idx)))), idx)
        return D, q, pd.Series(0.02, idx)
    import yfinance as yf
    D = {}
    for t in sorted(set(HOT + NDX)):
        try:
            d = yf.download(t, start="1999-06-01", auto_adjust=True, progress=False)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            d = d[["Open", "Close", "Volume"]].dropna()
            d = d[(d["Close"] > 0) & (d["Open"] > 0)]
            if len(d) > 120:
                D[t] = d
        except Exception as e:  # noqa: BLE001
            print("  못 받음", t, e)
    print(f"  받은 종목 {len(D)}개 / {len(set(HOT + NDX))}")
    q = yf.download("QQQ", start="1999-06-01", auto_adjust=True, progress=False)["Close"]
    q = q.iloc[:, 0] if isinstance(q, pd.DataFrame) else q
    irx = yf.download("^IRX", start="1999-06-01", auto_adjust=False, progress=False)["Close"]
    irx = irx.iloc[:, 0] if isinstance(irx, pd.DataFrame) else irx
    return D, q, irx / 100


def spikes(c, v, G):
    """첫 급등 시작일 목록."""
    r10 = c / np.r_[np.full(10, np.nan), c[:-10]] - 1
    va = pd.Series(v).rolling(50).mean().shift(1).values
    big = v > 3 * va
    bigwin = pd.Series(big.astype(float)).rolling(10).max().values > 0
    out, last = [], -10 ** 9
    for t in range(60, len(c)):
        if r10[t] >= G and bigwin[t] and t - last > 120:
            out.append(t)
            last = t
    return out, va


def pat_swing(c, v, sp, va, pull, R, W, near):
    tr = []
    n = len(c)
    v20 = pd.Series(v).rolling(20).mean().values
    busy = -1
    for s in sp:
        base_v = va[s - 9] if s >= 9 and not np.isnan(va[s - 9]) else va[s]
        P, cs = c[s], None
        end = min(n - 2, s + 250)
        t = s
        while t <= end:
            if cs is None:
                P = max(P, c[t])
                if c[t] <= P * (1 - pull):
                    cs = t
                t += 1
                continue
            if t - cs >= R and t > busy:
                lo, hi = c[t - R + 1:t + 1].min(), c[t - R + 1:t + 1].max()
                if (hi - lo) / lo <= W and v20[t] >= 1.5 * base_v and c[t] <= lo * (1 + near):
                    e = t + 1
                    x = None
                    for u in range(e, min(n - 1, e + 60)):
                        if c[u] < lo * 0.97:
                            x, why = u + 1, "하단 이탈"
                            break
                        if c[u] >= hi:
                            x, why = u + 1, "횡보 상단"
                            break
                    if x is None:
                        x, why = min(n - 1, e + 60), "60일"
                    tr.append((e, x, 1, why))
                    busy = x
                    t = x
                    continue
            t += 1
    return tr


def pat_break(c, v, sp, pull, vf, tgt, T):
    tr = []
    n = len(c)
    busy = -1
    for s in sp:
        P, PV, cs = c[s], v[max(0, s - 9):s + 1].max(), None
        end = min(n - 2, s + 250)
        for t in range(s, end + 1):
            if cs is None:
                if c[t] > P:
                    P = c[t]
                PV = max(PV, v[t])
                if c[t] <= P * (1 - pull):
                    cs = t
                continue
            if c[t] > P and v[t] > PV * vf and t > busy:
                e = t + 1
                x = None
                for u in range(e, min(n - 1, e + T)):
                    if c[u] < P:
                        x, why = u + 1, "이전 고점 아래"
                        break
                    if tgt is not None and c[u] >= c[e - 1] * (1 + tgt):
                        x, why = u + 1, "목표"
                        break
                if x is None:
                    x, why = min(n - 1, e + T), f"{T}일"
                tr.append((e, x, 1, why))
                busy = x
                break
    return tr


def pat_short(c, o, k, g, tgt, H):
    tr = []
    n = len(c)
    up = np.r_[False, c[1:] > c[:-1]]
    run = 0
    t = 1
    while t < n - 2:
        if up[t]:
            run += 1
            t += 1
            continue
        if run >= k and c[t - 1] / c[t - 1 - run] - 1 >= g:
            pk = c[t - 1]
            e = t + 1
            x = None
            for u in range(e, min(n - 1, e + H)):
                if c[u] > pk:
                    x, why = u + 1, "고점 위"
                    break
                if c[u] <= o[e] * (1 - tgt):
                    x, why = u + 1, "목표"
                    break
            if x is None:
                x, why = min(n - 1, e + H), f"{H}일"
            tr.append((e, x, -1, why))
            run = 0
            t = x
            continue
        run = 0
        t += 1
    return tr


class Book:
    def __init__(self, D, ticks, idx):
        self.t = [x for x in ticks if x in D]
        self.idx = idx
        T = len(idx)
        self.O = np.full((len(self.t), T), np.nan)
        self.C = np.full((len(self.t), T), np.nan)
        self.V = np.full((len(self.t), T), np.nan)
        for i, x in enumerate(self.t):
            d = D[x].reindex(idx)
            self.O[i], self.C[i], self.V[i] = d["Open"].values, d["Close"].values, d["Volume"].values
        self.first = np.array([np.argmax(~np.isnan(r)) for r in self.C])
        self._sp = {}

    def series(self, i):
        f = self.first[i]
        c, o, v = self.C[i, f:], self.O[i, f:], self.V[i, f:]
        c = pd.Series(c).ffill().values
        o = np.where(np.isnan(o), c, o)
        v = np.nan_to_num(v)
        return f, c, o, v

    def trades(self, pat, p):
        out = []
        for i in range(len(self.t)):
            f, c, o, v = self.series(i)
            if len(c) < 120:
                continue
            if pat in ("횡보", "돌파"):
                key = (i, p["G"])
                if key not in self._sp:
                    self._sp[key] = spikes(c, v, p["G"])
                sp, va = self._sp[key]
                tr = pat_swing(c, v, sp, va, p["pull"], p["R"], p["W"], p["near"]) if pat == "횡보" else \
                    pat_break(c, v, sp, p["pull"], p["vf"], p["tgt"], p["T"])
            else:
                tr = pat_short(c, o, p["k"], p["g"], p["tgt"], p["H"])
            out += [(i, e + f, x + f, d, w) for e, x, d, w in tr]
        out.sort(key=lambda z: z[1])
        return out


def port(B, trades, rf, cost, borrow, k=K):
    """한 매매 10%, 동시 k건. 날마다 남는 돈은 단기금리."""
    T = len(B.idx)
    contrib = np.zeros(T)
    used = np.zeros(T)
    active = []
    acc = []
    for (i, e, x, d, w) in trades:
        if e >= T or x <= e:
            continue
        active = [a for a in active if a > e]
        if len(active) >= k:
            continue
        active.append(x)
        c, o = B.C[i], B.O[i]
        r = np.zeros(x - e + 1)
        # e일: 시가 -> 종가, 중간: 종가 -> 종가, x일: 전일 종가 -> 시가
        r[0] = c[e] / o[e] - 1
        if x - e > 1:
            r[1:x - e] = c[e + 1:x] / c[e:x - 1] - 1
        r[-1] = o[x] / c[x - 1] - 1
        r = np.nan_to_num(r)
        if d < 0:
            r = -r - borrow / 252
            r[-1] += borrow / 252
        r[0] -= cost
        r[-1] -= cost
        contrib[e:x + 1] += r / k
        used[e:x] += 1.0 / k
        tot = (1 + r).prod() - 1
        acc.append((i, e, x, d, w, tot))
    ret = contrib + (1 - used) * rf
    return pd.Series(ret, B.idx), acc


def stats(ret, a, b=None):
    x = ret.loc[a:b] if b else ret.loc[a:]
    e = (1 + x).cumprod()
    yrs = len(x) / 252
    cagr = e.iloc[-1] ** (1 / yrs) - 1
    mdd = (e / e.cummax() - 1).min()
    return cagr, mdd, cagr / abs(mdd) if mdd < 0 else np.nan


def ew_hold(B):
    r = np.nanmean(np.where(np.isnan(B.C[:, :-1]), np.nan, B.C[:, 1:] / B.C[:, :-1] - 1), axis=0)
    return pd.Series(np.r_[0, np.nan_to_num(r)], B.idx)


def rand_p95(B, acc, rf, cost, borrow, seed, n=300):
    rng = np.random.default_rng(seed)
    k0 = int(np.searchsorted(B.idx, pd.Timestamp(OOS0)))
    L = [(x - e, d) for (i, e, x, d, w, t) in acc if e >= k0]
    if len(L) < 3:
        return np.nan
    T = len(B.idx)
    out = []
    for _ in range(n):
        tr = []
        for h, d in L:
            for _try in range(20):
                e = int(rng.integers(k0, T - h - 1))
                i = int(rng.integers(0, len(B.t)))
                if B.first[i] < e and not np.isnan(B.C[i, e + h]):
                    tr.append((i, e, e + h, d, "무작위"))
                    break
        tr.sort(key=lambda z: z[1])
        r, _ = port(B, tr, rf, cost, borrow)
        out.append(stats(r, OOS0)[2])
    return float(np.nanpercentile(out, 95))


GRID = {
    "횡보": [dict(G=G, pull=pl, R=R, W=W, near=nr) for G in (0.5, 1.0) for pl in (0.2, 0.35) for R in (10, 20, 40)
             for W in (0.3, 0.6) for nr in (0.03, 0.08)],
    "돌파": [dict(G=G, pull=pl, vf=vf, tgt=tg, T=T) for G in (0.5, 1.0) for pl in (0.2, 0.35) for vf in (0.7, 1.0, 1.5)
             for tg, T in ((0.1, 5), (0.2, 10), (None, 20))],
    "공매도": [dict(k=k, g=g, tgt=tg, H=H) for k in (3, 4, 5) for g in (0.3, 0.5, 1.0) for tg in (0.15, 0.3) for H in (5, 20)],
}


def pname(pat, p):
    if pat == "횡보":
        return f"급등{p['G']:.0%} 눌림{p['pull']:.0%} 횡보{p['R']}일 폭{p['W']:.0%} 하단+{p['near']:.0%}"
    if pat == "돌파":
        return f"급등{p['G']:.0%} 눌림{p['pull']:.0%} 거래량x{p['vf']} " + (f"+{p['tgt']:.0%} 또는 {p['T']}일" if p["tgt"] else f"{p['T']}일 보유")
    return f"{p['k']}일 연속 +{p['g']:.0%} 뒤 첫 음봉, -{p['tgt']:.0%} 환매 또는 {p['H']}일"


def main():
    print(__doc__)
    D, q, irx = fetch()
    idx = q.loc["2000-01-03":].index
    rf = (irx.reindex(idx).ffill().fillna(0.0) / 252).values
    qr = q.reindex(idx).pct_change().fillna(0)
    qh_oos, qh_is = stats(qr, OOS0), stats(qr, IS0, IS1)
    print(f"QQQ 보유: 학습 {qh_is[0]:.1%}/{qh_is[1]:.1%}  검증 {qh_oos[0]:.1%}/{qh_oos[1]:.1%} 칼마 {qh_oos[2]:.2f}")
    BK = {u: Book(D, v["tick"], idx) for u, v in UNI.items()}
    EW = {}
    for u, B in BK.items():
        ew = ew_hold(B)
        EW[u] = stats(ew, IS0)
        n15 = int((B.first <= np.searchsorted(idx, pd.Timestamp(IS1))).sum())
        print(f"{u} {len(B.t)}종목 (2014년 전 상장 {n15}), 동일비중 보유 2000~: {EW[u][0]:.1%}/{EW[u][1]:.1%} 칼마 {EW[u][2]:.2f}, "
              f"검증 {stats(ew, OOS0)[0]:.1%}/{stats(ew, OOS0)[1]:.1%}")
    rows = []
    TR = {}
    for u, B in BK.items():
        cfg = UNI[u]
        for pat, G in GRID.items():
            for gi, p in enumerate(G):
                tr = B.trades(pat, p)
                r, acc = port(B, tr, rf, cfg["cost"], cfg["borrow"])
                a, b = stats(r, IS0, IS1), stats(r, OOS0)
                k0 = np.searchsorted(idx, pd.Timestamp(OOS0))
                tis = [z for z in acc if z[1] < k0]
                toos = [z for z in acc if z[1] >= k0]
                wr = lambda z: np.mean([w[5] > 0 for w in z]) if z else np.nan  # noqa: E731
                av = lambda z: np.mean([w[5] for w in z]) if z else np.nan  # noqa: E731
                rows.append(dict(모음=u, 구간=pat, gi=gi, 설정=pname(pat, p), 학습CAGR=a[0], 학습MDD=a[1], 학습칼마=a[2],
                                 검증CAGR=b[0], 검증MDD=b[1], 검증칼마=b[2], 학습매매=len(tis), 검증매매=len(toos),
                                 학습승률=wr(tis), 검증승률=wr(toos), 학습평균=av(tis), 검증평균=av(toos), 전체칼마=stats(r, IS0)[2]))
                TR[(u, pat, gi)] = (r, acc)
            s_ = pd.DataFrame([x for x in rows if x["모음"] == u and x["구간"] == pat])
            print(f"  {u} {pat} {len(s_)}개: 학습 칼마 중앙값 {s_['학습칼마'].median():.2f}, 검증 CAGR 중앙값 {s_['검증CAGR'].median():.1%}, "
                  f"최고 {s_['검증CAGR'].max():.1%}, 검증 매매 중앙값 {s_['검증매매'].median():.0f}번, 검증 승률 중앙값 {s_['검증승률'].median():.0%}")
    A = pd.DataFrame(rows)
    A.to_csv(f"{OUT}/all.csv", index=False)
    A["둘다"] = (A["검증CAGR"] > qh_oos[0]) & (A["검증MDD"] > qh_oos[1])
    print(f"전체 {len(A)}개, 2015~ QQQ를 수익·낙폭 둘 다 넘음 {int(A['둘다'].sum())}개")
    if A["둘다"].any():
        print(A[A["둘다"]][["모음", "구간", "설정", "학습CAGR", "학습MDD", "검증CAGR", "검증MDD", "학습칼마"]].to_string())

    print("=== 후보 판정 (각 모음·구간에서 학습 숫자로만 고름)")
    C = []
    pick = {}
    for u in UNI:
        other = [x for x in UNI if x != u][0]
        for pat in GRID:
            s_ = A[(A["모음"] == u) & (A["구간"] == pat) & (A["학습매매"] >= 15)]
            if not len(s_):
                s_ = A[(A["모음"] == u) & (A["구간"] == pat) & (A["학습매매"] >= 5)]
                print(f"  {u} {pat}: 학습 매매 15번 넘는 설정 없음 -> 5번 이상으로 낮춤 ({len(s_)}개)")
            if not len(s_):
                continue
            cands = {}
            cands.setdefault(s_["학습칼마"].idxmax(), []).append("학습 칼마 1등")
            s2 = s_[s_["학습MDD"] >= -0.35]
            if len(s2):
                cands.setdefault(s2["학습CAGR"].idxmax(), []).append("학습 낙폭 -35% 안 CAGR 1등")
            pick[(u, pat)] = int(A.loc[s_["학습칼마"].idxmax(), "gi"])
            for kk, why in cands.items():
                row = A.loc[kk]
                gi = int(row["gi"])
                r, acc = TR[(u, pat, gi)]
                ro, _ = TR[(other, pat, gi)]
                oc = stats(ro, IS0)[2]
                c3 = oc > EW[other][2]
                p95 = rand_p95(BK[u], acc, rf, UNI[u]["cost"], UNI[u]["borrow"], 11)
                c2 = bool(row["둘다"])
                c4 = row["검증칼마"] > p95
                npass = 1 + int(c2) + int(c3) + int(c4)
                print(f"  [{npass}/4] {u} {pat}: {row['설정']} ({' / '.join(why)})")
                print(f"      학습 {row['학습CAGR']:.1%}/{row['학습MDD']:.1%} 매매 {row['학습매매']}번 승률 {row['학습승률']:.0%}  "
                      f"검증 {row['검증CAGR']:.1%}/{row['검증MDD']:.1%} 칼마 {row['검증칼마']:.2f} (무작위 95%선 {p95:.2f}) 매매 {row['검증매매']}번 "
                      f"승률 {row['검증승률']:.0%} 평균 {row['검증평균']:.1%}  {other}에서 칼마 {oc:.2f} vs 보유 {EW[other][2]:.2f}")
                C.append(dict(모음=u, 구간=pat, 설정=row["설정"], 고른이유=" / ".join(why), 학습CAGR=row["학습CAGR"], 학습MDD=row["학습MDD"],
                              검증CAGR=row["검증CAGR"], 검증MDD=row["검증MDD"], 검증칼마=row["검증칼마"], 무작위95=p95,
                              다른모음=f"{oc:.2f}/{EW[other][2]:.2f}", 검증매매=row["검증매매"], 검증승률=row["검증승률"], 통과수=npass))
    # 합친 판
    print("=== 세 구간 합친 판 (각 구간 학습 칼마 1등 설정, 10칸 함께 씀)")
    for u, B in BK.items():
        tr = []
        for pat in GRID:
            if (u, pat) in pick:
                tr += B.trades(pat, GRID[pat][pick[(u, pat)]])
        tr.sort(key=lambda z: z[1])
        for nm, br in (("대여료 반영", UNI[u]["borrow"]), ("대여료 0", 0.0)):
            r, acc = port(B, tr, rf, UNI[u]["cost"], br)
            a, b = stats(r, IS0, IS1), stats(r, OOS0)
            p95 = rand_p95(B, acc, rf, UNI[u]["cost"], br, 13) if nm == "대여료 반영" else np.nan
            print(f"  {u} 합친 판({nm}): 학습 {a[0]:.1%}/{a[1]:.1%}  검증 {b[0]:.1%}/{b[1]:.1%} 칼마 {b[2]:.2f}"
                  + (f" (무작위 95%선 {p95:.2f})" if nm == "대여료 반영" else "") + f"  매매 {len(acc)}번")
            if nm == "대여료 반영":
                C.append(dict(모음=u, 구간="합침", 설정="세 구간 학습 1등 합침", 고른이유="학습 칼마 1등 셋", 학습CAGR=a[0], 학습MDD=a[1],
                              검증CAGR=b[0], 검증MDD=b[1], 검증칼마=b[2], 무작위95=p95, 다른모음="-",
                              검증매매=sum(1 for z in acc if z[1] >= np.searchsorted(idx, pd.Timestamp(OOS0))),
                              검증승률=np.nan, 통과수=1 + int(b[0] > qh_oos[0] and b[1] > qh_oos[1]) + int(b[2] > p95)))
                pd.DataFrame([(B.t[i], B.idx[e].date(), B.idx[min(x, len(B.idx) - 1)].date(), "매수" if d > 0 else "공매도", w, t)
                              for i, e, x, d, w, t in acc], columns=["종목", "진입", "청산", "방향", "이유", "수익"]).to_csv(f"{OUT}/trades_{u}.csv", index=False)
                pd.DataFrame({"합친판": (1 + r).cumprod(), "동일비중보유": (1 + ew_hold(B)).cumprod(), "QQQ": (1 + qr).cumprod()}).to_csv(f"{OUT}/curve_{u}.csv")
    # 공매도 대여료 민감도
    print("=== 공매도: 대여료에 따라 (인기주, 학습 칼마 1등 설정)")
    if ("인기주", "공매도") in pick:
        B = BK["인기주"]
        tr = B.trades("공매도", GRID["공매도"][pick[("인기주", "공매도")]])
        for br in (0.0, 0.1, 0.3, 0.6, 1.0):
            r, acc = port(B, tr, rf, UNI["인기주"]["cost"], br)
            b = stats(r, OOS0)
            print(f"  대여료 연 {br:.0%}: 검증 {b[0]:.1%}/{b[1]:.1%}")
    pd.DataFrame(C).to_csv(f"{OUT}/candidates.csv", index=False)
    print(">>> 통과 있음." if any(c["통과수"] == 4 for c in C) else ">>> 네 기준 다 통과한 것 없음.")

    # 스페이스X
    print("=== 스페이스X 지금 위치")
    if not FAKE:
        try:
            import yfinance as yf
            res = yf.Search("SpaceX", max_results=8).quotes
            print("  검색:", [(z.get("symbol"), z.get("shortname"), z.get("exchange")) for z in res])
            sym = None
            for z in res:
                if "SPACE" in str(z.get("shortname", "")).upper() and z.get("quoteType") == "EQUITY":
                    sym = z.get("symbol")
                    break
            if sym:
                d = yf.download(sym, start="2026-01-01", auto_adjust=True, progress=False)
                if isinstance(d.columns, pd.MultiIndex):
                    d.columns = d.columns.get_level_values(0)
                d = d.dropna()
                print(f"  {sym} {len(d)}일, 첫날 {d.index[0].date()} 마지막 {d.index[-1].date()} 종가 {d['Close'].iloc[-1]:.2f}")
                print(f"  상장 뒤 최고 종가 {d['Close'].max():.2f} ({d['Close'].idxmax().date()}), 최저 종가 {d['Close'].min():.2f} ({d['Close'].idxmin().date()})")
                for R in (20, 40, 60):
                    if len(d) > R:
                        lo, hi = d["Close"].iloc[-R:].min(), d["Close"].iloc[-R:].max()
                        print(f"  최근 {R}일 종가 범위 {lo:.2f}~{hi:.2f} (폭 {(hi - lo) / lo:.0%}), 지금 하단에서 +{d['Close'].iloc[-1] / lo - 1:.0%}")
                print(f"  최근 20일 평균 거래량 / 상장 뒤 최대 거래량: {d['Volume'].iloc[-20:].mean():,.0f} / {d['Volume'].max():,.0f} ({d['Volume'].idxmax().date()})")
                d.to_csv(f"{OUT}/spacex.csv")
        except Exception as e:  # noqa: BLE001
            print("  스페이스X 자료 못 받음:", e)
    print("저장:", OUT)


if __name__ == "__main__":
    main()
