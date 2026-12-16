"""hunt12: QQQ 보유를 넘는 판 찾기, 통과 기준을 먼저 정해 둔 라운드 (연구용 백테스트, 증권사 연결·실거래 없음).

[미리 정한 통과 기준] 이 네 가지를 모두 넘어야 '찾았다'고 한다. 돌리기 전에 정했고 결과를 보고 바꾸지 않는다.
  1. 학습(2000-01-03 ~ 2014-12-31) 성적만으로 고른 후보일 것. 고르는 규칙은 아래 [후보 고르는 규칙]에 고정.
  2. 검증(2015-01-01 ~ 끝)에서 연수익(CAGR)이 QQQ 보유보다 높고, 최대 낙폭(MDD)도 QQQ 보유보다 얕을 것.
  3. 다른 시장 4곳(SPY, IWM, EWJ, EWG) 중 3곳 이상에서 2000~ 전체 칼마(CAGR/|MDD|)가 그 시장 보유보다 높을 것.
     로테이션·위험균형은 QQQ 자리에 그 시장을 넣어 같은 규칙으로 돌림. 섹터 로테이션은 미국 섹터뿐이라 확인 불가 = 미통과.
  4. 검증 칼마가 '같은 모양의 무작위 규칙' 300개의 95% 선보다 높을 것.
     - 한 종목 규칙: 무작위로 들락날락(평균 보유 60일, 쉼 26일), 평균 투자 비중과 쉬는 자산(현금/중기채)을 후보와 같게.
     - 여러 자산 규칙: 매달 같은 자산 묶음에서 같은 개수를 무작위로 고름(같은 배수).

[후보 고르는 규칙] (학습 구간 숫자만 씀)
  a. 전체 중 학습 MDD가 -25%, -30%, -35%보다 얕은 것 가운데 학습 CAGR 1등 (3개)
  b. 묶음별로 학습 MDD -30%보다 얕은 것 가운데 학습 CAGR 1등
  c. 전체 중 학습 칼마 1등
  겹치면 하나로 침.

[시험하는 묶음]
  A 폭락 회피 신호 × 배수(1.0~2.0) × 쉬는 자산(현금/중기 국채 VFITX)
  F 신호 2~3개를 나눠 담기 × 배수 × 쉬는 자산
  B 목표 변동성(10~30%) × 상한 × 추세 필터 × 리밸런싱(월/주) × 쉬는 자산
  C 자산 로테이션(QQQ·중기채·장기채·금) 모멘텀 × 1~2개 × 배수
  D 위험 균형(QQQ·장기채·금, 60일 변동성 역수) × 200일선 필터 × 배수
  E 섹터 로테이션 상위 2~3개 × 추세 필터 × 배수
  종목 단위 모멘텀은 '그 당시' 나스닥100 구성 종목 자료가 없어 뺌(지금 종목만 쓰면 생존 편향).

비용 편도 0.1%, 쉬는 돈은 3개월 국채 금리, 빌린 돈은 금리+0.4%, 1배 넘는 부분에 연 0.95% 보수(2배에서 상한).
판단은 그날 종가, 체결은 다음 날 종가(IBS 규칙만 출처처럼 그날 종가). 비중은 매일 목표치로 맞춘다고 봄.
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import library10 as L  # noqa: E402
from library10 import sma, vol, latch, at_me, month_end, F, START, IS_END, OOS_START, COST, SPREAD  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_hunt12")
FAKE = "--fake" in sys.argv
NRAND = 60 if FAKE else 300

L.FUNDS = ["VFITX", "VUSTX", "VBMFX"]
L.IDX = ["^NDX", "^RUT", "^GSPC", "^IRX", "^TNX", "^VIX", "^VIX3M", "GC=F"]
L.NDX = []
MKTS = ["SPY", "IWM", "EWJ", "EWG"]


# ================================================================ 엔진
def sim(W, R, rfv, idx):
    """W: 날짜×자산 목표 비중(이미 체결 시점으로 밀어 둔 것). 그날 비중으로 다음 날 수익을 받음."""
    cols = list(W.columns)
    P = W.reindex(idx).ffill().fillna(0.0).values
    PP = np.vstack([np.zeros((1, len(cols))), P[:-1]])
    r = R.reindex(index=idx, columns=cols).fillna(0.0).values
    gross = PP.sum(1)
    cash = 1 - gross
    cr = np.where(cash >= 0, rfv, rfv + SPREAD) / 252
    fee = 0.0095 * np.clip(gross - 1, 0, 1) / 252
    ret = (PP * r).sum(1) + cash * cr - fee - COST * np.abs(P - PP).sum(1)
    return pd.Series(np.cumprod(1 + ret), idx), P


def st(E):
    E = E / E.iloc[0]
    yrs = (E.index[-1] - E.index[0]).days / 365.25
    cagr = E.iloc[-1] ** (1 / yrs) - 1
    mdd = (E / E.cummax() - 1).min()
    return cagr, mdd, (cagr / abs(mdd) if mdd < 0 else np.nan)


def segs(E):
    out = {}
    for lab, a, b in (("학습", START, IS_END), ("검증", OOS_START, None), ("전체", START, None)):
        c, m, k = st(E.loc[a:b])
        out[f"{lab} CAGR"], out[f"{lab} MDD"], out[f"{lab} 칼마"] = c, m, k
    return out


# ================================================================ 신호 (모두 '체결 시점' 기준으로 밀어 둠)
def signals(b):
    c = b.c
    g = F(sma(c, 50) > sma(c, 200))
    both = F((vol(c) < 0.20) & (c >= c.rolling(252).max() * 0.85))
    faber = at_me(F(c > c.where(month_end(c.index)).dropna().rolling(10).mean().reindex(c.index).ffill()))
    m12 = at_me(F(c / c.shift(252) - 1 > 0))
    ibs = (c - b.l) / (b.h - b.l).replace(0, np.nan)
    gibs = g * latch(ibs < 0.2, ibs > 0.8)
    s = {
        "골든크로스": g.shift(1),
        "둘다": both.shift(1),
        "200일선±3%띠": latch(c > sma(c, 200) * 1.03, c < sma(c, 200) * 0.97).shift(1),
        "Faber10개월": faber.shift(1),
        "52주고점-15%안": F(c >= c.rolling(252).max() * 0.85).shift(1),
        "변동성<25%": F(vol(c) < 0.25).shift(1),
        "골든+IBS": gibs,   # 그날 종가 체결
        "투표5": ((F(c > sma(c, 200)) + g + faber + m12 + F(vol(c) < 0.20)) / 5).shift(1),
    }
    s["반반(골든+둘다)"] = 0.5 * s["골든크로스"] + 0.5 * s["둘다"]
    return {k: v.fillna(0.0) for k, v in s.items()}


def W_single(mk, pos, Lx, idle):
    d = {mk: pos * Lx}
    if idle:
        d["VFITX"] = (1 - pos).clip(lower=0)
    return pd.DataFrame(d)


def W_voltgt(b, mk, sg, cap, trend, reb, idle, sigs):
    v = vol(b.c)
    w = (sg / v).clip(upper=cap)
    if reb == "월":
        w = at_me(w)
    else:
        w = w.where(b.c.index.weekday == 4).ffill()
    w = w.shift(1).fillna(0.0)
    if trend:
        w = w * sigs["골든크로스"]
    d = {mk: w}
    if idle:
        d["VFITX"] = (1 - w).clip(lower=0)
    return pd.DataFrame(d)


def mom_score(C, kind):
    if kind == "13612W":
        return 12 * (C / C.shift(21) - 1) + 4 * (C / C.shift(63) - 1) + 2 * (C / C.shift(126) - 1) + (C / C.shift(252) - 1)
    n = int(kind)
    return C / C.shift(n) - 1


def W_rot(C, uni, kind, k, Lx):
    sc = mom_score(C[uni], kind)
    me = month_end(C.index)
    W = pd.DataFrame(np.nan, C.index, uni)
    for d in C.index[me]:
        x = sc.loc[d].dropna()
        x = x[x > 0].sort_values(ascending=False)
        row = pd.Series(0.0, uni)
        for t in x.index[:k]:
            row[t] = Lx / k
        W.loc[d] = row.values
    return W.ffill().shift(1).fillna(0.0)


def W_rp(C, uni, filt, Lx):
    v = C[uni].pct_change().rolling(60).std()
    tr = C[uni] > C[uni].rolling(200).mean()
    me = month_end(C.index)
    W = pd.DataFrame(np.nan, C.index, uni)
    for d in C.index[me]:
        iv = (1 / v.loc[d]).replace([np.inf], np.nan).dropna()
        if len(iv) == 0:
            W.loc[d] = 0.0
            continue
        w = iv / iv.sum()
        row = pd.Series(0.0, uni)
        for t in w.index:
            row[t] = w[t] * Lx * (1.0 if (not filt or bool(tr.at[d, t])) else 0.0)
        W.loc[d] = row.values
    return W.ffill().shift(1).fillna(0.0)


def W_sect(C, n, trend, Lx):
    cols = [t for t in L.SECT if t in C]
    sc = sum(C[cols] / C[cols].shift(k) - 1 for k in (63, 126, 252)) / 3
    spy_ok = C["SPY"] > C["SPY"].rolling(200).mean()
    me = month_end(C.index)
    W = pd.DataFrame(np.nan, C.index, cols)
    for d in C.index[me]:
        row = pd.Series(0.0, cols)
        x = sc.loc[d].dropna()
        if len(x) >= n and (not trend or bool(spy_ok.at[d])):
            for t in x.sort_values(ascending=False).index[:n]:
                row[t] = Lx / n
        W.loc[d] = row.values
    return W.ffill().shift(1).fillna(0.0)


# ================================================================ 설정 목록
LS_A = (1.0, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 2.0)
LS_F = (1.3, 1.5, 2.0)
UNIS = {"QQQ·중기채·금": ["QQQ", "VFITX", "GC=F"], "QQQ·장기채·금": ["QQQ", "VUSTX", "GC=F"],
        "QQQ·장기채·중기채·금": ["QQQ", "VUSTX", "VFITX", "GC=F"]}


def configs(sig_names):
    cf = []
    for s in sig_names:
        for Lx in LS_A:
            for idle in (False, True):
                cf.append(dict(fam="A 신호×배수", name=f"{s} ×{Lx} 쉴때 {'중기채' if idle else '현금'}",
                               kind="single", sig=(s,), L=Lx, idle=idle))
    base = [s for s in sig_names if s not in ("반반(골든+둘다)",)]
    for n in (2, 3):
        for combo in itertools.combinations(base, n):
            for Lx in LS_F:
                for idle in (False, True):
                    cf.append(dict(fam="F 규칙 나눠 담기", name=f"{'+'.join(combo)} ×{Lx} 쉴때 {'중기채' if idle else '현금'}",
                                   kind="single", sig=combo, L=Lx, idle=idle))
    for sg in (0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30):
        for cap in (1.5, 2.0, 2.5):
            for trend in (False, True):
                for reb in ("월", "주"):
                    for idle in (False, True):
                        cf.append(dict(fam="B 목표 변동성", name=f"목표변동성 {sg*100:g}% 상한{cap} {'골든필터 ' if trend else ''}{reb} "
                                       f"쉴때 {'중기채' if idle else '현금'}", kind="vt", sg=sg, cap=cap, trend=trend,
                                       reb=reb, idle=idle))
    for un in UNIS:
        for kind in ("63", "126", "252", "13612W"):
            for k in (1, 2):
                for Lx in (1.0, 1.3, 1.5, 2.0):
                    cf.append(dict(fam="C 자산 로테이션", name=f"{un} 모멘텀{kind} 상위{k} ×{Lx}", kind="rot", uni=un,
                                   mk=kind, k=k, L=Lx))
    for filt in (False, True):
        for Lx in (1.0, 1.5, 2.0, 2.5, 3.0):
            cf.append(dict(fam="D 위험 균형", name=f"위험균형 QQQ·장기채·금 {'200일선필터 ' if filt else ''}×{Lx}", kind="rp",
                           filt=filt, L=Lx))
    for n in (2, 3):
        for trend in (False, True):
            for Lx in (1.0, 1.5, 2.0):
                cf.append(dict(fam="E 섹터 로테이션", name=f"섹터 상위{n} {'SPY 200일선필터 ' if trend else ''}×{Lx}",
                               kind="sect", n=n, trend=trend, L=Lx))
    return cf


def build(cfg, mk, C, bars, sigcache):
    """mk = 신호를 계산하고 사는 시장(QQQ 또는 다른 시장)."""
    if cfg["kind"] == "single":
        sg = sigcache[mk]
        pos = sum(sg[s] for s in cfg["sig"]) / len(cfg["sig"])
        return W_single(mk, pos, cfg["L"], cfg["idle"])
    if cfg["kind"] == "vt":
        return W_voltgt(bars[mk], mk, cfg["sg"], cfg["cap"], cfg["trend"], cfg["reb"], cfg["idle"], sigcache[mk])
    if cfg["kind"] == "rot":
        uni = [mk if t == "QQQ" else t for t in UNIS[cfg["uni"]]]
        return W_rot(C, uni, cfg["mk"], cfg["k"], cfg["L"])
    if cfg["kind"] == "rp":
        uni = [mk, "VUSTX", "GC=F"]
        return W_rp(C, uni, cfg["filt"], cfg["L"])
    if cfg["kind"] == "sect":
        return W_sect(C, cfg["n"], cfg["trend"], cfg["L"]) if mk == "QQQ" else None
    raise ValueError(cfg["kind"])


# ================================================================ 무작위 기준선
def rand_single(rng, idx, R, rfv, mean_pos, idle):
    n = len(idx)
    out = []
    for _ in range(NRAND):
        s = np.empty(n)
        cur = rng.random() < 0.7
        i = 0
        while i < n:
            dur = int(rng.geometric(1 / (60 if cur else 26)))
            s[i:i + dur] = 1.0 if cur else 0.0
            i += dur
            cur = not cur
        c = mean_pos / max(s.mean(), 1e-6)
        d = {"QQQ": pd.Series(s * c, idx)}
        if idle:
            d["VFITX"] = pd.Series(1 - s, idx)
        E, _ = sim(pd.DataFrame(d), R, rfv, idx)
        out.append(st(E.loc[OOS_START:])[2])
    return np.array(out)


def rand_multi(rng, idx, C, R, rfv, uni, k, Lx, dirichlet=False):
    me = month_end(C.index)
    days = C.index[me]
    avail = C[uni].notna()
    out = []
    for _ in range(NRAND):
        W = pd.DataFrame(np.nan, C.index, uni)
        vals = np.zeros((len(days), len(uni)))
        for j, d in enumerate(days):
            ok = [i for i, t in enumerate(uni) if avail.at[d, t]]
            if not ok:
                continue
            if dirichlet:
                w = rng.dirichlet(np.ones(len(ok)))
                vals[j, ok] = w * Lx
            else:
                pick = rng.choice(ok, size=min(k, len(ok)), replace=False)
                vals[j, pick] = Lx / k
        W.loc[days] = vals
        W = W.ffill().shift(1).fillna(0.0)
        E, _ = sim(W, R, rfv, idx)
        out.append(st(E.loc[OOS_START:])[2])
    return np.array(out)


# ================================================================ 본체
def main():
    os.makedirs(OUT, exist_ok=True)
    print(__doc__)
    C, R, rf, bars, _, _ = L.prep()
    idx = C.loc[START:].index
    rfv = rf.reindex(idx).fillna(0.0).values
    print(f"자료: {idx[0].date()} ~ {idx[-1].date()}, {len(idx)}일. 금 선물 시작 {C['GC=F'].first_valid_index()}")
    sigcache = {mk: signals(bars[mk]) for mk in ["QQQ"] + MKTS if mk in bars}
    hold = {}
    for mk in ["QQQ"] + MKTS:
        if mk in bars:
            E, _ = sim(pd.DataFrame({mk: pd.Series(1.0, idx)}), R, rfv, idx)
            hold[mk] = (E, segs(E))
    qh = hold["QQQ"][1]
    print(f"QQQ 보유: 학습 {qh['학습 CAGR']*100:.1f}%/{qh['학습 MDD']*100:.1f}%, 검증 {qh['검증 CAGR']*100:.1f}%/"
          f"{qh['검증 MDD']*100:.1f}% (칼마 {qh['검증 칼마']:.2f}), 전체 {qh['전체 CAGR']*100:.1f}%/{qh['전체 MDD']*100:.1f}%")

    cfs = configs(list(sigcache["QQQ"].keys()))
    print(f"\n시험할 설정 {len(cfs)}개")
    rows, curves, Ws = [], {}, {}
    for i, cfg in enumerate(cfs):
        W = build(cfg, "QQQ", C, bars, sigcache)
        E, P = sim(W, R, rfv, idx)
        s = segs(E)
        qcol = list(W.columns).index("QQQ") if "QQQ" in W.columns else None
        s["평균 QQQ 비중"] = P[:, qcol].mean() if qcol is not None else np.nan
        s["평균 총비중"] = P.sum(1).mean()
        rows.append({"묶음": cfg["fam"], "설정": cfg["name"], **s})
        curves[cfg["name"]] = E
        Ws[cfg["name"]] = (cfg, P)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}개 완료")
    T = pd.DataFrame(rows)
    T["검증 둘다넘음"] = (T["검증 CAGR"] > qh["검증 CAGR"]) & (T["검증 MDD"] > qh["검증 MDD"])
    T["학습 순위(CAGR)"] = T["학습 CAGR"].rank(ascending=False).astype(int)
    T["학습 순위(칼마)"] = T["학습 칼마"].rank(ascending=False).astype(int)
    T.to_csv(os.path.join(OUT, "all.csv"), index=False)

    # ---- 미리 정한 규칙으로 후보 고르기 (학습 숫자만)
    picks = []

    def best(sub, why):
        sub = sub.dropna(subset=["학습 CAGR"])
        if len(sub):
            picks.append((sub.sort_values("학습 CAGR", ascending=False).iloc[0]["설정"], why))

    for th in (-0.25, -0.30, -0.35):
        best(T[T["학습 MDD"] >= th], f"전체·학습낙폭 {int(th*100)}% 안 CAGR 1등")
    for fam in T["묶음"].unique():
        best(T[(T["묶음"] == fam) & (T["학습 MDD"] >= -0.30)], f"{fam[:1]}묶음·학습낙폭 -30% 안 CAGR 1등")
    picks.append((T.sort_values("학습 칼마", ascending=False).iloc[0]["설정"], "전체·학습 칼마 1등"))
    seen, cand = set(), []
    for nm, why in picks:
        if nm in seen:
            for c in cand:
                if c[0] == nm:
                    c[1].append(why)
            continue
        seen.add(nm)
        cand.append([nm, [why]])
    print(f"\n미리 정한 규칙으로 고른 후보 {len(cand)}개")

    # ---- 후보 판정
    rng = np.random.default_rng(12)
    res = []
    for nm, whys in cand:
        cfg, P = Ws[nm]
        r = T[T["설정"] == nm].iloc[0]
        c2 = bool(r["검증 둘다넘음"])
        mk_ok, mk_txt = 0, []
        for mk in MKTS:
            if mk not in bars:
                continue
            W = build(cfg, mk, C, bars, sigcache)
            if W is None:
                mk_txt.append(f"{mk} 확인불가")
                continue
            E, _ = sim(W, R, rfv, idx)
            k = st(E)[2]
            win = k > hold[mk][1]["전체 칼마"]
            mk_ok += int(win)
            mk_txt.append(f"{mk} {k:.2f}/{hold[mk][1]['전체 칼마']:.2f}{'○' if win else '×'}")
        c3 = mk_ok >= 3
        if cfg["kind"] in ("single", "vt"):
            rc = rand_single(rng, idx, R, rfv, r["평균 QQQ 비중"], cfg.get("idle", False))
        elif cfg["kind"] == "rot":
            rc = rand_multi(rng, idx, C, R, rfv, UNIS[cfg["uni"]], cfg["k"], cfg["L"])
        elif cfg["kind"] == "rp":
            rc = rand_multi(rng, idx, C, R, rfv, ["QQQ", "VUSTX", "GC=F"], 3, cfg["L"], dirichlet=True)
        else:
            rc = rand_multi(rng, idx, C, R, rfv, [t for t in L.SECT if t in C], cfg["n"], cfg["L"])
        p95 = np.nanquantile(rc, 0.95)
        c4 = r["검증 칼마"] > p95
        n_ok = 1 + int(c2) + int(c3) + int(c4)
        res.append({"설정": nm, "묶음": cfg["fam"], "고른 이유": " / ".join(whys),
                    "학습 CAGR": r["학습 CAGR"], "학습 MDD": r["학습 MDD"],
                    "검증 CAGR": r["검증 CAGR"], "검증 MDD": r["검증 MDD"], "검증 칼마": r["검증 칼마"],
                    "전체 CAGR": r["전체 CAGR"], "전체 MDD": r["전체 MDD"],
                    "기준2 검증 둘다": c2, "기준3 다른시장": f"{mk_ok}/4", "기준3": c3,
                    "무작위 95%선": p95, "기준4": c4, "통과 기준 수": n_ok, "통과": n_ok == 4,
                    "다른시장 상세": "; ".join(mk_txt)})
    Rz = pd.DataFrame(res)
    Rz.to_csv(os.path.join(OUT, "candidates.csv"), index=False)

    print("\n=== 후보 판정 (기준1은 고르는 방식이라 모두 통과)")
    for _, x in Rz.iterrows():
        print(f"  [{'통과' if x['통과'] else str(x['통과 기준 수']) + '/4'}] {x['설정']}  ({x['고른 이유']})")
        print(f"      학습 {x['학습 CAGR']*100:.1f}%/{x['학습 MDD']*100:.1f}%  검증 {x['검증 CAGR']*100:.1f}%/"
              f"{x['검증 MDD']*100:.1f}% 칼마 {x['검증 칼마']:.2f} (무작위 95%선 {x['무작위 95%선']:.2f})  "
              f"다른시장 {x['기준3 다른시장']}: {x['다른시장 상세']}")

    # ---- 결과를 보고 고른 경우(참고용)
    hind = T[T["검증 둘다넘음"]].sort_values("검증 칼마", ascending=False)
    print(f"\n=== 참고: 결과를 보고 고르면 검증에서 수익·낙폭 둘 다 QQQ를 넘은 설정 {len(hind)}개 / {len(T)}개 "
          f"({len(hind)/len(T)*100:.1f}%)")
    for fam, g in T.groupby("묶음"):
        print(f"  {fam}: {int(g['검증 둘다넘음'].sum())}/{len(g)}")
    for _, x in hind.head(15).iterrows():
        print(f"  {x['설정']}: 검증 {x['검증 CAGR']*100:.1f}%/{x['검증 MDD']*100:.1f}%  학습 {x['학습 CAGR']*100:.1f}%/"
              f"{x['학습 MDD']*100:.1f}%  학습 CAGR 순위 {x['학습 순위(CAGR)']}/{len(T)}")
    rho = T["학습 칼마"].rank().corr(T["검증 칼마"].rank())
    print(f"\n학습 칼마 순위와 검증 칼마 순위 상관 {rho:.2f}")
    # 학습 낙폭 -30% 안 묶음에서 학습 CAGR 상위 20개의 검증 성적
    top = T[T["학습 MDD"] >= -0.30].sort_values("학습 CAGR", ascending=False).head(20)
    print("학습 낙폭 -30% 안에서 학습 CAGR 상위 20개 중 검증 둘 다 넘은 것:", int(top["검증 둘다넘음"].sum()))

    passed = Rz[Rz["통과"]]
    if len(passed):
        print("\n>>> 통과:", passed["설정"].tolist())
    else:
        best_c = Rz.sort_values(["통과 기준 수", "검증 칼마"], ascending=False).iloc[0]
        print(f"\n>>> 통과 없음. 가장 가까운 후보: {best_c['설정']} ({best_c['통과 기준 수']}/4)")

    cv = {"QQQ 계속 보유": hold["QQQ"][0]}
    for nm in Rz["설정"]:
        cv[nm] = curves[nm]
    for nm in hind["설정"].head(3):
        cv["[결과보고 고름] " + nm] = curves[nm]
    pd.DataFrame({k: v / v.iloc[0] for k, v in cv.items()}).to_csv(os.path.join(OUT, "curves.csv"))
    print("\n저장:", OUT)


if __name__ == "__main__":
    main()
