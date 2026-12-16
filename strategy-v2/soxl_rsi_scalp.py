"""SOXL 15분봉 RSI 단타 (글 규칙을 기계적으로 옮긴 백테스트). 연구용, 실거래·증권사 연결 없음.

글 규칙
- RSI(14), 15분봉. 70 위로 올라가면 숏, 30 아래로 내려가면 롱. 최대 3번 나눠 진입.
- RSI가 50으로 돌아오면 절반 익절, 남은 물량 손절선을 본절(평단)로 옮김.
- 숏 나머지는 RSI 30(과매도)에서 정리, 롱 나머지는 본절 손절을 걸고 RSI 70까지 들고 감.
- 한 번의 매매 전체 손실 한도를 정하고, 한도 또는 3번 진입 중 먼저 닿는 쪽에서 멈춤. 한도를 맞으면 그날 매매 끝.

옮긴 방식 (글에 숫자가 없는 부분은 고정값으로 정하고 여러 값을 같이 돌림)
- 신호는 봉 종가에서 판단하고 다음 봉 시가에 체결. 손절은 봉 안의 고가·저가로 확인(갭이면 시가 체결).
- 첫 진입: RSI가 70을 위로 뚫거나 30을 아래로 뚫은 봉. 한 단위 = 매매 시작 때 자산의 1/3 (3번 다 채우면 100%).
- 추가 진입: RSI가 여전히 과열 구간이고, 가격이 직전 진입가보다 step% 이상 불리하게 움직였을 때.
- 손실 한도: 매매 시작 때 자산의 loss%. 그 가격에 닿으면 전량 정리하고 그날은 더 안 함.
- 정규장(09:30~16:00 ET)만 사용. 기본은 장 마감 때 남은 물량 정리(단타), 비교로 다음 날까지 들고 가는 판도 돌림.
- 비용: 편도 0.05%(수수료+슬리피지), 숏 대주 수수료 연 5%를 보유 시간만큼. 민감도로 편도 0.1%.
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_soxl")


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def fetch(interval, period):
    import yfinance as yf
    df = yf.download("SOXL", interval=interval, period=period, prepost=False,
                     auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    idx = df.index.tz_convert("America/New_York") if df.index.tz is not None else df.index.tz_localize("UTC").tz_convert("America/New_York")
    df.index = idx
    t = df.index.time
    df = df[(t >= pd.Timestamp("09:30").time()) & (t < pd.Timestamp("16:00").time())]
    return df


def fix_splits(df, name=""):
    """봉 사이 갭이 분할 비율(2~20배)과 맞고 40% 넘게 튀면 주식 분할로 보고 이전 가격을 맞춤."""
    df = df.copy()
    o, c = df["Open"].to_numpy(float), df["Close"].to_numpy(float)
    big = []
    for i in range(1, len(df)):
        r = o[i] / c[i - 1]
        big.append((abs(np.log(r)), i, r))
    big.sort(reverse=True)
    print(f"[{name}] 가장 큰 봉 사이 갭 5개:", [(str(df.index[i]), round(r, 3)) for _, i, r in big[:5]])
    for _, i, r in big:
        if abs(np.log(r)) < np.log(1.4):
            break
        for k in range(2, 21):
            for f in (k, 1 / k):
                if abs(r * f - 1) < 0.06:
                    adj = 1 / f
                    df.iloc[:i, :4] = df.iloc[:i, :4] * adj
                    df.iloc[:i, 4] = df.iloc[:i, 4] / adj
                    print(f"[{name}] {df.index[i]} 갭 {r:.3f} → 분할 {f if f > 1 else '1/' + str(k)} 로 보고 이전 가격 조정")
                    break
            else:
                continue
            break
    return df


def fake(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2025-01-02", periods=n // 26 + 1)
    idx = [pd.Timestamp(d) + pd.Timedelta(hours=9, minutes=30) + pd.Timedelta(minutes=15 * k) for d in days for k in range(26)]
    idx = pd.DatetimeIndex(idx[:n]).tz_localize("America/New_York")
    r = rng.standard_t(4, n) * 0.008
    c = 30 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.001, n))
    h = np.maximum(o, c) * (1 + abs(rng.normal(0, 0.004, n)))
    l = np.minimum(o, c) * (1 - abs(rng.normal(0, 0.004, n)))
    return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": 1e6}, index=idx)


def backtest(df, loss=0.02, step=0.015, overnight=False, cost=0.0005, borrow=0.05,
             hi=70, lo=30, mid=50, max_units=3, sides=(1, -1), allow=None):
    """allow: 봉마다 허용 방향(1 롱만, -1 숏만, 2 둘 다, 0 없음). None이면 둘 다."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    R = rsi(df["Close"]).to_numpy()
    day = df.index.normalize()
    ts = df.index
    last_of_day = np.r_[day[1:] != day[:-1], True]
    n = len(df)

    eq = 1.0                       # 실현 자산
    curve = np.ones(n)
    side = 0
    units = []                     # [(가격, 금액)]
    stage = 0                      # 0: 분할익절 전, 1: 후
    E0 = 1.0
    t_open = None
    trade_pnl = 0.0
    trades = []                    # 매매별 손익(매매 시작 자산 대비)
    locked_day = None
    pending = None                 # ("enter", side) / ("add",) / ("half",) / ("close", reason)
    stats = {"day_lock": 0, "be_stop": 0}

    def notional():
        return sum(u[1] for u in units)

    def unreal(p):
        return sum(a * (p / e - 1) * side for e, a in units)

    def fill(p, frac, reason):
        nonlocal eq, units, side, stage, trade_pnl, t_open
        """frac 비율만큼 청산 (모든 단위에서 같은 비율)."""
        pnl = 0.0
        new = []
        for e, a in units:
            q = a * frac
            pnl += q * (p / e - 1) * side - q * cost
            if a - q > 1e-12:
                new.append((e, a - q))
        eq += pnl
        trade_pnl += pnl
        units = new
        if not units:
            trades.append({"side": side, "pnl": trade_pnl / E0, "reason": reason,
                           "start": t_open, "end": None})
            side, stage, trade_pnl, t_open = 0, 0, 0.0, None

    def charge_borrow(i):
        nonlocal eq, trade_pnl
        if side == -1 and units and i > 0:
            hrs = (ts[i] - ts[i - 1]).total_seconds() / 3600
            fee = notional() * borrow * hrs / (24 * 365)
            eq -= fee
            trade_pnl -= fee

    for i in range(n):
        # 1) 직전 봉 종가에서 낸 주문을 이 봉 시가에 체결
        if i > 0:
            charge_borrow(i)
        if pending is not None:
            kind = pending[0]
            if kind == "enter":
                side, E0, t_open, stage, trade_pnl = pending[1], eq, ts[i], 0, 0.0
                units = [(o[i], E0 / max_units)]
                eq -= E0 / max_units * cost
                trade_pnl -= E0 / max_units * cost
            elif kind == "add" and side != 0:
                units.append((o[i], E0 / max_units))
                eq -= E0 / max_units * cost
                trade_pnl -= E0 / max_units * cost
            elif kind == "half" and side != 0:
                fill(o[i], 0.5, "half")
                stage = 1
            elif kind == "close" and side != 0:
                fill(o[i], 1.0, pending[1])
            pending = None

        # 2) 손절 확인 (봉 안 고가·저가)
        if side != 0:
            N = notional()
            A = sum(a / e for e, a in units)
            # 한도는 이번 매매 전체(이미 실현한 손익 포함) 기준
            limit_p = (N - side * (loss * E0 + trade_pnl)) / A if (loss * E0 + trade_pnl) > 0 else None
            be_p = N / A if stage == 1 else None
            stops = []
            if limit_p is not None:
                stops.append((limit_p, "loss"))
            if be_p is not None:
                stops.append((be_p, "be"))
            if stops:
                # 롱은 가장 높은 손절, 숏은 가장 낮은 손절이 먼저 걸림
                sp, why = (max if side == 1 else min)(stops, key=lambda x: x[0])
                hit = (l[i] <= sp) if side == 1 else (h[i] >= sp)
                if hit:
                    px = min(o[i], sp) if side == 1 else max(o[i], sp)
                    fill(px, 1.0, why)
                    if why == "loss":
                        locked_day = day[i]
                        stats["day_lock"] += 1
                    else:
                        stats["be_stop"] += 1

        # 3) 종가에서 다음 봉 주문 판단
        r, rp = R[i], (R[i - 1] if i > 0 else np.nan)
        if np.isnan(r) or np.isnan(rp):
            curve[i] = eq + (unreal(c[i]) if side else 0)
            continue
        if side != 0 and last_of_day[i] and not overnight:
            fill(c[i], 1.0, "eod")         # 장 마감 정리
        elif side == 1:
            if stage == 0 and r >= mid:
                pending = ("half",)
            elif stage == 1 and r >= hi:
                pending = ("close", "target")
            elif stage == 0 and len(units) < max_units and r < lo and c[i] <= units[-1][0] * (1 - step):
                pending = ("add",)
        elif side == -1:
            if stage == 0 and r <= mid:
                pending = ("half",)
            elif stage == 1 and r <= lo:
                pending = ("close", "target")
            elif stage == 0 and len(units) < max_units and r > hi and c[i] >= units[-1][0] * (1 + step):
                pending = ("add",)
        if side == 0 and pending is None and locked_day != day[i] and not (last_of_day[i] and not overnight):
            al = 2 if allow is None else allow[i]
            if -1 in sides and al in (-1, 2) and rp <= hi < r:
                pending = ("enter", -1)
            elif 1 in sides and al in (1, 2) and rp >= lo > r:
                pending = ("enter", 1)
        # 숏을 RSI 30에서 정리하는 봉이 롱 진입 신호와 겹치면 정리 후 다음 봉에 판단
        curve[i] = eq + (unreal(c[i]) if side else 0)

    if side != 0:
        fill(c[-1], 1.0, "end")
        curve[-1] = eq
    return pd.Series(curve, index=df.index), pd.DataFrame(trades), stats


def summarize(curve, tr, stats, df):
    days = (df.index[-1] - df.index[0]).days or 1
    total = curve.iloc[-1] - 1
    cagr = (curve.iloc[-1]) ** (365 / days) - 1 if curve.iloc[-1] > 0 else -1
    mdd = (curve / curve.cummax() - 1).min()
    ntr = len(tr)
    wins = (tr["pnl"] > 0).mean() if ntr else np.nan
    sessions = df.index.normalize().nunique()
    out = {
        "매매수": ntr, "승률": wins, "누적": total, "연환산": cagr, "MDD": mdd,
        "평균이익": tr.loc[tr.pnl > 0, "pnl"].mean() if ntr else np.nan,
        "평균손실": tr.loc[tr.pnl <= 0, "pnl"].mean() if ntr else np.nan,
        "손익비": (tr.loc[tr.pnl > 0, "pnl"].mean() / -tr.loc[tr.pnl <= 0, "pnl"].mean()) if ntr and (tr.pnl > 0).any() and (tr.pnl <= 0).any() else np.nan,
        "이익팩터": (tr.loc[tr.pnl > 0, "pnl"].sum() / -tr.loc[tr.pnl <= 0, "pnl"].sum()) if ntr and (tr.pnl > 0).any() and (tr.pnl <= 0).any() else np.nan,
        "하루매매": ntr / sessions,
        "롱손익합": tr.loc[tr.side == 1, "pnl"].sum() if ntr else 0,
        "숏손익합": tr.loc[tr.side == -1, "pnl"].sum() if ntr else 0,
        "롱승률": (tr.loc[tr.side == 1, "pnl"] > 0).mean() if ntr else np.nan,
        "숏승률": (tr.loc[tr.side == -1, "pnl"] > 0).mean() if ntr else np.nan,
        "한도손절": stats["day_lock"], "본절손절": stats["be_stop"],
    }
    return out


def fmt(d):
    s = {}
    for k, v in d.items():
        if k in ("매매수", "한도손절", "본절손절"):
            s[k] = int(v)
        elif k in ("하루매매", "손익비", "이익팩터"):
            s[k] = f"{v:.2f}"
        elif isinstance(v, float) and not np.isnan(v):
            s[k] = f"{v*100:.1f}%"
        else:
            s[k] = v
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    sets = {}
    if a.selftest:
        sets["가짜 15분봉"] = fake()
    else:
        sets["15분봉(최근 60일)"] = fix_splits(fetch("15m", "60d"), "15분봉")
        sets["1시간봉(최근 2년)"] = fix_splits(fetch("1h", "730d"), "1시간봉")

    rows = []
    for name, df in sets.items():
        bh = df["Close"].iloc[-1] / df["Open"].iloc[0] - 1
        days = (df.index[-1] - df.index[0]).days or 1
        mdd_bh = (df["Close"] / df["Close"].cummax() - 1).min()
        print(f"\n=== {name}: {df.index[0]} ~ {df.index[-1]}, 봉 {len(df)}개, 거래일 {df.index.normalize().nunique()}일")
        print(f"SOXL 그냥 보유: 누적 {bh*100:.1f}%, 연환산 {((1+bh)**(365/days)-1)*100:.1f}%, MDD {mdd_bh*100:.1f}%")
        rows.append({"데이터": name, "판": "SOXL 보유(비교)", "누적": f"{bh*100:.1f}%",
                     "연환산": f"{((1+bh)**(365/days)-1)*100:.1f}%", "MDD": f"{mdd_bh*100:.1f}%"})

        base = dict(loss=0.02, step=0.015, overnight=False, cost=0.0005)
        variants = [
            ("기본(손실한도 2%, 장마감 정리)", base),
            ("비용 편도 0.1%", {**base, "cost": 0.001}),
            ("다음 날까지 보유", {**base, "overnight": True}),
            ("롱만", {**base, "sides": (1,)}),
            ("숏만", {**base, "sides": (-1,)}),
        ]
        for vname, kw in variants:
            cv, tr, st = backtest(df, **kw)
            s = summarize(cv, tr, st, df)
            print(vname, fmt(s))
            rows.append({"데이터": name, "판": vname, **fmt(s)})
            if vname.startswith("기본"):
                tr.to_csv(os.path.join(OUT, f"trades_{name[:3]}.csv"), index=False)

        # 글에 숫자가 없는 값들(손실 한도, 추가 진입 간격, 보유 방식)을 넓게 돌려 결과가 얼마나 흔들리는지
        grid = []
        for loss, step, ov in itertools.product((0.01, 0.02, 0.04, 1.0), (0.01, 0.02, 0.03), (False, True)):
            cv, tr, st = backtest(df, loss=loss, step=step, overnight=ov, cost=0.0005)
            s = summarize(cv, tr, st, df)
            grid.append({"loss": loss, "step": step, "overnight": ov, **s})
        g = pd.DataFrame(grid)
        g.to_csv(os.path.join(OUT, f"grid_{name[:3]}.csv"), index=False)
        print(f"설정 24개 범위: 누적 {g['누적'].min()*100:.1f}% ~ {g['누적'].max()*100:.1f}%, "
              f"승률 {g['승률'].min()*100:.0f}% ~ {g['승률'].max()*100:.0f}%, MDD {g['MDD'].min()*100:.1f}% ~ {g['MDD'].max()*100:.1f}%, "
              f"이익 난 설정 {int((g['누적']>0).sum())}/24")
        best = g.sort_values("누적").iloc[-1]
        print(f"가장 좋은 설정: loss {best['loss']}, step {best['step']}, 보유 {best['overnight']} → 누적 {best['누적']*100:.1f}%, MDD {best['MDD']*100:.1f}%")
        rows.append({"데이터": name, "판": "설정 24개 범위",
                     "누적": f"{g['누적'].min()*100:.1f}% ~ {g['누적'].max()*100:.1f}%",
                     "승률": f"{g['승률'].min()*100:.0f}% ~ {g['승률'].max()*100:.0f}%",
                     "MDD": f"{g['MDD'].min()*100:.1f}% ~ {g['MDD'].max()*100:.1f}%",
                     "매매수": f"이익 {int((g['누적']>0).sum())}/24"})

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "summary.csv"), index=False)
    print("\n저장:", OUT)


if __name__ == "__main__":
    main()
