"""trend17: 추세선 겹침 매매에 '판 뒤 다시 사는 규칙'을 더한 라운드 (연구용 백테스트, 증권사 연결·실거래 없음).

사용자 조건: 주식만(QQQ 등), 쉬는 날은 현금(3개월 국채 금리). 채권·금 쓰지 않음.
사용자 선택(12-17): trend16에서 손해가 '판 뒤 세 선이 다시 겹치지 않아 다시 못 사는 것'에서 나와서, 다시 사는 규칙을 바꿔 시험.

기본 매수·매도·손절은 trend16과 같음(겹침 매수, 저항선 도달 매도, 지지선 3% 아래 또는 -8% 손절, 60일).
더한 것: 판 뒤 세 선이 겹치지 않아도 다시 사는 신호 (골든크로스 필터가 켜진 설정은 여기에도 적용)
  새저점: 판 뒤 새 저점 꼭지점이 확인되고, 최근 두 저점을 이은 지지선이 올라가는 선이며, 종가가 그 선 위 (판 뒤 새 상승 추세선 위)
  채널돌파1%: 판 날 쓰던 저항선(기울기 그대로 연장)을 종가가 1% 넘음
  이평재돌파20/50: 종가가 20일선/50일선을 아래에서 위로 넘음
  눌림반등3%/5%: 판 뒤 고점에서 3%/5% 이상 눌린 뒤 전날보다 오른 날, 50일선 위
  신고가20/60: 종가가 20일/60일 최고
  기간10/20: 판 뒤 10/20일 지나고 50일선 위
  범위: 상단에서 판 뒤만 / 모든 매도(손절 포함) 뒤
  보유 방식: 기본(상단에서 팜) / trend16 돌파 변형(돌파 0.5%면 새 꼭지점으로 다시 그은 선에서 팜, 돌파 때 60일 다시 셈)
  2차(복기 뒤): 1차 학습 칼마 상위 10개에 추세 필터(200일선 위/골든크로스), 재진입한 매수는 50일선 2% 아래까지 보유

통과 기준(hunt12~trend16과 같음, 돌리기 전에 고정)
  1. 학습(2000~2014)만으로 고름: 학습 MDD -25/-30/-35% 안 학습 CAGR 1등, 학습 칼마 1등
  2. 검증(2015~) CAGR > QQQ 보유, MDD도 더 얕음
  3. SPY·IWM·EWJ·EWG 중 3곳 이상에서 2000~ 칼마 > 그 시장 보유
  4. 검증 칼마 > 같은 평균 비중·평균 보유 기간의 무작위 보유 300개의 95% 선
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trend16 as T  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_trend17")
os.makedirs(OUT, exist_ok=True)
T.FAKE = "--fake" in sys.argv
IS0, IS1, OOS0 = T.IS0, T.IS1, T.OOS0
HOLDV = (0.005, "새꼭지점", "돌파때다시")


def run2(c, tol, m, N, w, filt, var=None, re=None, log=False):
    """re=(재진입 신호, 범위): 판 뒤 겹침 없이 다시 사는 규칙. 나머지는 trend16.run과 같음."""
    T.W_NOW = w
    v = c.values.astype(float)
    n = len(v)
    sup, res, sa, sb, ra, rb, lastH = T.tl_lines(c, w)
    cnt = T.conf_count(c, tol, N)
    gold = (T.sma(c, 50) > T.sma(c, 200)).values if filt else np.ones(n, bool)
    armed, ex_i, ex_up, ex_slope, pk, trough = False, -1, np.nan, 0.0, 0.0, 0.0
    if re is not None:
        m20, m50, m200 = T.sma(c, 20).values, T.sma(c, 50).values, T.sma(c, 200).values
        h20, h60 = c.rolling(20).max().values, c.rolling(60).max().values
        f2 = {"없음": np.ones(n, bool), "200일선": v > np.nan_to_num(m200, nan=np.inf),
              "골든": np.nan_to_num(m50) > np.nan_to_num(m200, nan=np.inf)}[re.get("f2", "없음")]
    trend_mode = False
    pos = np.zeros(n)
    trades = []
    on = False
    for i in range(n):
        if np.isnan(v[i]):
            continue
        if on and trend_mode:
            days += 1
            reason = None
            if v[i] < m50[i] * 0.98:
                reason = "50일선 아래(추세 보유 끝)"
            elif v[i] < ent * 0.92:
                reason = "매수가 -8%"
            if reason:
                on, trend_mode = False, False
                ex_i, ex_up, ex_slope = i, np.nan, 0.0
                armed, pk, trough = re["scope"] == "모든매도뒤", v[i], v[i]
                if log:
                    trades.append(dict(판단_매수=i_ent, 판단_매도=i, 이유=reason, 돌파횟수=nbrk, 사건=list(events), 매수종류=etype))
            pos[i] = 1.0 if on else 0.0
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
                if mode == "orig":
                    sl = (v[rb[i]] - v[ra[i]]) / (rb[i] - ra[i]) if ra[i] >= 0 else 0.0
                elif mode == "par":
                    sl = p_slope
                else:
                    sl = (v[rb[i]] - v[ra[i]]) / (rb[i] - ra[i]) if ra[i] >= 0 else 0.0
                ex_i, ex_up, ex_slope = i, up, sl
                armed = re is not None and (re["scope"] == "모든매도뒤" or reason == "상단 도달")
                pk = trough = v[i]
                if log:
                    trades.append(dict(판단_매수=i_ent, 판단_매도=i, 이유=reason, 돌파횟수=nbrk, 사건=list(events), 매수종류=etype))
        else:
            ok_sup = np.isnan(sup[i]) or v[i] >= sup[i] * (1 - tol)
            etype = None
            if cnt[i] >= m and ok_sup and gold[i]:
                etype = "겹침"
            elif armed:
                if v[i] > pk:
                    pk = trough = v[i]
                else:
                    trough = min(trough, v[i])
                k = i - ex_i
                tg, pr = re["trig"], re.get("p")
                hit = False
                if tg == "새저점":
                    hit = sb[i] > ex_i and sa[i] >= 0 and v[sb[i]] > v[sa[i]] and v[i] >= sup[i]
                elif tg == "채널돌파":
                    hit = (not np.isnan(ex_up)) and v[i] > (ex_up + ex_slope * k) * (1 + pr)
                elif tg == "이평재돌파":
                    mm = m20 if pr == 20 else m50
                    hit = i > 0 and v[i] > mm[i] and v[i - 1] <= mm[i - 1]
                elif tg == "눌림반등":
                    hit = trough <= pk * (1 - pr) and v[i] > v[i - 1] and v[i] > np.nan_to_num(m50[i], nan=np.inf)
                elif tg == "신고가":
                    hh = h20 if pr == 20 else h60
                    hit = v[i] >= hh[i]
                elif tg == "기간":
                    hit = k >= pr and v[i] > np.nan_to_num(m50[i], nan=np.inf)
                if hit and gold[i] and f2[i]:
                    etype = "재진입"
            if etype:
                on, ent, days, i_ent, mode, nbrk, events = True, v[i], 0, i, "orig", 0, []
                waiting = False
                armed = False
                trend_mode = etype == "재진입" and re.get("x") == "추세"
        pos[i] = 1.0 if on else 0.0
    if on and log:
        trades.append(dict(판단_매수=i_ent, 판단_매도=None, 이유="보유 중", 돌파횟수=nbrk, 사건=list(events), 매수종류=etype))
    return pos, trades



TRIGS = [("새저점", None), ("채널돌파", 0.01), ("이평재돌파", 20), ("이평재돌파", 50), ("눌림반등", 0.03), ("눌림반등", 0.05),
         ("신고가", 20), ("신고가", 60), ("기간", 10), ("기간", 20)]


def rname(re, hv):
    if re is None:
        return "재진입 없음(trend16 기본)"
    p = re.get("p")
    pp = "" if p is None else (f"{p:.0%}" if isinstance(p, float) else f"{p}")
    t = f"{re['trig']}{pp} {re['scope']}"
    if re.get("f2", "없음") != "없음":
        t += f" +{re['f2']} 필터"
    if re.get("x") == "추세":
        t += " +재진입 뒤 50일선까지 보유"
    return t + (" · 돌파 보유" if hv else "")


def main():
    print(__doc__)
    print("이번 판(사용자 요청: 다시 사는 규칙을 여러 개 찾아 시행착오로 만들기)")
    print("  1차 재진입 신호 10가지: 새 상승 추세선(새저점), 옛 채널 1% 위 돌파, 20·50일선 재돌파, 판 뒤 고점에서 3·5% 눌린 뒤 반등(50일선 위),")
    print("     20·60일 신고가, 판 뒤 10·20일 지나고 50일선 위 × 범위(상단 뒤만/모든 매도 뒤) × 보유(상단에서 팜/돌파 보유) × 기본 96 = 3,840")
    print("  복기: 1차에서 학습 칼마 상위 10개 조합의 학습 구간 재진입 매매를 보고 약점 확인")
    print("  2차: 그 10개에 추세 필터(200일선 위/골든크로스)와 '재진입 뒤엔 50일선 아래(2%)로 내려갈 때까지 보유'를 붙임 (10 × 5 = 50)")
    print("  후보는 1·2차 전체에서 학습 숫자로만 고름")
    C, rf = T.fetch()
    C = C.loc["1999-01-01":]
    rf = rf.reindex(C.index).ffill().fillna(0.0)
    R = C.pct_change(fill_method=None)
    q = C["QQQ"].dropna()
    q.name = "QQQ"
    q.to_frame("QQQ").to_csv(f"{OUT}/qqq.csv")
    rq, rfq = R["QQQ"].reindex(q.index), rf.reindex(q.index)
    hold = {t: T.stats(R[t].dropna(), "2000-01-03") for t in T.TICK}
    qh_oos, qh_is = T.stats(rq, OOS0), T.stats(rq, IS0, IS1)
    print(f"QQQ 보유: 학습 {qh_is[0]:.1%}/{qh_is[1]:.1%}  검증 {qh_oos[0]:.1%}/{qh_oos[1]:.1%} (칼마 {qh_oos[2]:.2f})")
    base = [(tol, m, N, w, filt, L) for tol in (0.01, 0.02) for m in (2, 3) for N in (63, 126, 252)
            for w in (5, 10) for filt in (False, True) for L in (1.0, 2.0)]
    rows = []

    def one(cfg, hv, re, stage):
        pos, _ = run2(q, *cfg[:5], hv, re)
        ret = T.sim(rq, rfq, pos, cfg[5])
        a, b_ = T.stats(ret, IS0, IS1), T.stats(ret, OOS0)
        tol, m, N, w, filt, L = cfg
        nm = f"합류 ±{tol:.0%} {m}선 피보{N} 꼭지점{w}{' 골든필터' if filt else ''} ×{L:.1f}"
        rows.append(dict(묶음=stage, 설정=nm, 변형=rname(re, hv), cfg=cfg, hv=hv, re=re,
                         **{"학습 CAGR": a[0], "학습 MDD": a[1], "학습 칼마": a[2], "검증 CAGR": b_[0], "검증 MDD": b_[1],
                            "검증 칼마": b_[2], "보유 비중": pos[q.index >= OOS0].mean(), "학습 보유": pos[(q.index >= IS0) & (q.index <= IS1)].mean()}))

    for cfg in base:
        one(cfg, None, None, "기본")
        for hv in (None, HOLDV):
            for tg, p in TRIGS:
                for sc in ("상단뒤만", "모든매도뒤"):
                    one(cfg, hv, dict(trig=tg, p=p, scope=sc), "1차")
    A = pd.DataFrame(rows)
    print(f"1차 {int((A['묶음']=='1차').sum())}개")
    S1 = A[A["묶음"] == "1차"].copy()
    S1["신호"] = S1["re"].apply(lambda r: f"{r['trig']}{'' if r.get('p') is None else r['p']}")
    print("1차 신호별 (학습 칼마 중앙값 / 학습 보유 / 검증 CAGR 중앙값은 참고)")
    for g, x in S1.groupby("신호"):
        print(f"  {g}: 학습 칼마 {x['학습 칼마'].median():.2f}, 학습 CAGR {x['학습 CAGR'].median():.1%}, 학습 보유 {x['학습 보유'].mean():.0%} | 검증 CAGR {x['검증 CAGR'].median():.1%}")
    top = S1.sort_values("학습 칼마", ascending=False).head(10)

    # 복기: 학습 구간 재진입 매매
    print("=== 복기 (학습 구간 2000~2014, 1차 학습 칼마 상위 10개의 매매)")
    agg = []
    for _, r in top.iterrows():
        _, tr = run2(q, *r["cfg"][:5], r["hv"], r["re"], log=True)
        for t in tr:
            if t["판단_매도"] is None or q.index[t["판단_매수"]] > pd.Timestamp(IS1):
                continue
            i, j = t["판단_매수"], t["판단_매도"]
            v = q.values
            nxt = [u["판단_매수"] for u in tr if u["판단_매수"] > j]
            nx = nxt[0] if nxt else len(v) - 1
            agg.append(dict(종류=t["매수종류"], 수익=v[min(j + 1, len(v) - 1)] / v[i + 1] - 1, 이유=t["이유"],
                            보유=j - i, 판뒤=v[min(nx + 1, len(v) - 1)] / v[min(j + 1, len(v) - 1)] - 1,
                            m200=bool(v[i] > q.rolling(200).mean().values[i])))
    G = pd.DataFrame(agg)
    for k, x in G.groupby("종류"):
        print(f"  {k} 매수 {len(x)}번: 승률 {(x['수익']>0).mean():.0%}, 평균 {x['수익'].mean():.2%}, 평균 보유 {x['보유'].mean():.0f}일, "
              f"200일선 아래에서 산 비율 {(~x['m200']).mean():.0%}(그때 평균 {x.loc[~x['m200'],'수익'].mean():.2%}), "
              f"판 뒤 다음 매수까지 QQQ 평균 {x['판뒤'].mean():+.1%}, 이유 {x['이유'].value_counts().to_dict()}")
    G.to_csv(f"{OUT}/review_is.csv", index=False)

    # 2차: 복기로 고친 것
    for _, r in top.iterrows():
        for f2 in ("없음", "200일선", "골든"):
            for x in (None, "추세"):
                if f2 == "없음" and x is None:
                    continue
                re = dict(r["re"], f2=f2)
                if x:
                    re["x"] = x
                one(r["cfg"], r["hv"], re, "2차")
    A = pd.DataFrame(rows)
    A["검증 둘다넘음"] = (A["검증 CAGR"] > qh_oos[0]) & (A["검증 MDD"] > qh_oos[1])
    print(f"2차 {int((A['묶음']=='2차').sum())}개.  재진입 전체 {int(A['묶음'].isin(['1차','2차']).sum())}개")
    S2 = A[A["묶음"] == "2차"]
    for f2 in ("없음", "200일선", "골든"):
        for x in (None, "추세"):
            sel = S2[S2["re"].apply(lambda r: r.get("f2") == f2 and r.get("x") == x)]
            if len(sel):
                print(f"  2차 {f2} 필터 {'+ 50일선까지 보유' if x else ''}: 학습 칼마 평균 {sel['학습 칼마'].mean():.2f} (1차 같은 조합 {top['학습 칼마'].mean():.2f}), 검증 CAGR 평균 {sel['검증 CAGR'].mean():.1%} (1차 {top['검증 CAGR'].mean():.1%})")

    def other(cfg, hv, re):
        tol, m, N, w, filt, L = cfg
        ok, det = 0, []
        for t in ["SPY", "IWM", "EWJ", "EWG"]:
            c = C[t].dropna()
            c.name = t
            pos, _ = run2(c, tol, m, N, w, filt, hv, re)
            k = T.stats(T.sim(R[t].reindex(c.index), rf.reindex(c.index), pos, L), "2000-01-03")[2]
            ok += k > hold[t][2]
            det.append(f"{t} {k:.2f}/{hold[t][2]:.2f}{'○' if k > hold[t][2] else '×'}")
        return ok, "; ".join(det)

    V = A[A["묶음"].isin(["1차", "2차"])]
    cands = {}
    for lim in (-0.25, -0.30, -0.35):
        s_ = V[V["학습 MDD"] >= lim]
        if len(s_):
            cands.setdefault(s_["학습 CAGR"].idxmax(), []).append(f"학습 낙폭 {int(lim*100)}% 안 CAGR 1등")
    cands.setdefault(V["학습 칼마"].idxmax(), []).append("학습 칼마 1등")
    out = []
    print("=== 재진입 후보 판정 (학습 숫자로만 고름)")
    for k, why in cands.items():
        r = A.loc[k]
        o, det = other(r["cfg"], r["hv"], r["re"])
        pos, tr = run2(q, *r["cfg"][:5], r["hv"], r["re"], log=True)
        frac = pos[q.index >= OOS0].mean()
        hs = [t["판단_매도"] - t["판단_매수"] for t in tr if t["판단_매도"] is not None]
        p95 = T.rand_hold(rq, rfq, frac, float(np.mean(hs)) if hs else 20, 7)
        c2, c3, c4 = bool(r["검증 둘다넘음"]), o >= 3, r["검증 칼마"] > p95
        npass = 1 + c2 + c3 + c4
        out.append(dict(설정=r["설정"], 변형=r["변형"], 묶음=r["묶음"], 고른이유=" / ".join(why), **{k2: r[k2] for k2 in
                        ["학습 CAGR", "학습 MDD", "검증 CAGR", "검증 MDD", "검증 칼마", "보유 비중"]},
                        다른시장=f"{o}/4", 무작위95=p95, 통과수=npass, 상세=det))
        print(f"  [{npass}/4] {r['설정']} · {r['변형']}  ({r['묶음']}, {' / '.join(why)})")
        print(f"      학습 {r['학습 CAGR']:.1%}/{r['학습 MDD']:.1%}  검증 {r['검증 CAGR']:.1%}/{r['검증 MDD']:.1%} 칼마 {r['검증 칼마']:.2f} "
              f"(무작위 95%선 {p95:.2f})  보유 {r['보유 비중']:.0%}  다른시장 {o}/4: {det}")
    C_ = pd.DataFrame(out)
    C_.to_csv(f"{OUT}/candidates.csv", index=False)
    A.assign(re=A["re"].astype(str), hv=A["hv"].astype(str)).drop(columns=["cfg"]).to_csv(f"{OUT}/all.csv", index=False)
    print(">>> 통과 있음." if (C_["통과수"] == 4).any() else ">>> 통과 없음.")
    for g, s_ in A.groupby("묶음"):
        print(f"  {g}: {len(s_)}개, 검증 둘다 넘음 {int(s_['검증 둘다넘음'].sum())}, 검증 CAGR 최고 {s_['검증 CAGR'].max():.1%}, 중앙값 {s_['검증 CAGR'].median():.1%}, 보유 비중 평균 {s_['보유 비중'].mean():.0%}")
    bb = V[V["검증 둘다넘음"]]
    if len(bb):
        x = bb.sort_values("학습 칼마", ascending=False).iloc[0]
        print(f"  참고(결과 보고 고름): 검증 둘다 넘은 {len(bb)}개 중 학습 칼마 1등 {x['설정']} · {x['변형']} 학습 {x['학습 CAGR']:.1%}/{x['학습 MDD']:.1%} 검증 {x['검증 CAGR']:.1%}/{x['검증 MDD']:.1%} 학습 순위 {int(V['학습 칼마'].rank(ascending=False)[x.name])}/{len(V)}")
    rk = V[["학습 칼마", "검증 칼마"]].rank().corr().iloc[0, 1]
    print(f"학습 칼마·검증 칼마 순위 상관 {rk:.2f}")

    # 매매 기록: 후보 전부 + trend16 예시 설정에 가장 나은(학습 칼마) 재진입
    d, v = q.index, q.values
    logs = []
    ex = V[V["설정"] == "합류 ±1% 3선 피보252 꼭지점5 ×1.0"]
    ex = ex.loc[ex["학습 칼마"].idxmax()] if len(ex) else None
    runs = [(f"후보{n+1}", A.loc[k]) for n, k in enumerate(cands)]
    if ex is not None:
        runs.append(("예시설정", ex))
    for tag, r in runs:
        _, tr = run2(q, *r["cfg"][:5], r["hv"], r["re"], log=True)
        for t in tr:
            i, j = t["판단_매수"], t["판단_매도"]
            ei = min(i + 1, len(v) - 1)
            xj = min(j + 1, len(v) - 1) if j is not None else len(v) - 1
            logs.append(dict(규칙=tag, 설정=r["설정"], 변형=r["변형"], 매수종류=t["매수종류"], 매수판단일=d[i].date(), 매수일=d[ei].date(), 매수가=v[ei],
                             매도판단일=d[j].date() if j is not None else "", 매도일=d[xj].date() if j is not None else "",
                             매도가=v[xj], 이유=t["이유"], 수익=v[xj] / v[ei] - 1, 보유일=xj - ei, 돌파횟수=t["돌파횟수"]))
    Lg = pd.DataFrame(logs)
    Lg.to_csv(f"{OUT}/trades.csv", index=False)
    for tag in Lg["규칙"].unique():
        s_ = Lg[(Lg["규칙"] == tag) & (pd.to_datetime(Lg["매수일"]) >= OOS0)]
        if len(s_):
            print(f"[{tag}] {s_['변형'].iloc[0]}: 2015~ 매매 {len(s_)}번(재진입 {int((s_['매수종류']=='재진입').sum())}), 승률 {(s_['수익'] > 0).mean():.0%}, 평균 {s_['수익'].mean():.2%}, 평균 보유 {s_['보유일'].mean():.0f}일")
    print("저장:", OUT)


if __name__ == "__main__":
    main()
