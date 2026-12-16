"""시안 미리보기 값 → data/preview.json (손으로 돌리는 실행 전용, 매일 실행에는 안 묶여요)

preview.html 이 읽어요. 시안 6가지 중 계산이 필요한 것만 여기서 만들어요.
  1 날짜 맞추기   : 위험 신호를 '늦은 종가 보정(r5_fresh.freshen)'을 거쳐 다시 계산
  3 R5 경계      : QQQ 20일 변동성과 18% / 22% 선, 1년 주간 흐름
  4 과거 검증    : 항목별 좋음·보통·주의였던 주의 QQQ 4·12주 뒤 수익률과 12주 안 최대 하락
  6 아침 알림    : 디스코드로 보낼 글 모양(보내지 않음)

  python scripts/r5_preview.py --out data/preview.json [--bars data/bars]
"""
import argparse, json, math, os, sys, datetime as dt
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5_risk
from r5_risk import r, T, wk, weekly_hist

R5_LO, R5_HI = 18.0, 22.0


def fix_ref():
    """야후 지수(^GSPC)까지 하루 늦을 때가 있어서, 미 재무부 금리표의 마지막 날을 두 번째 기준으로 써요."""
    import r5_fresh
    a = r5_fresh.ref_date()
    b = None
    try:
        nom = r5_risk.treasury('daily_treasury_yield_curve')
        if nom is not None and len(nom):
            b = pd.Timestamp(nom.index[-1].date())
    except Exception as e:
        print('treasury ref fail', e, flush=True)
    if b is not None and (a is None or b.date() > a.date()):
        r5_fresh._REF['d'] = b
    print('ref date: yahoo', a, 'treasury', b, '->', r5_fresh._REF.get('d'), flush=True)


def fresh_risk(bars):
    from r5_fresh import freshen
    fix_ref()
    orig = r5_risk.yahoo

    def y2(tickers, period='2y'):
        D = orig(tickers, period)
        try:
            n = freshen(D)
            print('freshen', n, flush=True)
        except Exception as e:
            print('freshen fail', e, flush=True)
        return D
    r5_risk.yahoo = y2
    try:
        return r5_risk.build(bars)
    finally:
        r5_risk.yahoo = orig


def vol20(close):
    lr = close.pct_change()
    return (lr.rolling(20).std() * math.sqrt(252) * 100).dropna()


def r5_band(qqq):
    v = vol20(qqq)
    last = float(v.iloc[-1])
    zone = 'lo' if last < R5_LO else 'hi' if last > R5_HI else 'mid'
    y = v.tail(252)
    days = dict(lo=int((y < R5_LO).sum()), mid=int(((y >= R5_LO) & (y <= R5_HI)).sum()), hi=int((y > R5_HI).sum()))
    # 마지막으로 구간이 바뀐 날
    z = pd.Series(np.where(v < R5_LO, 'lo', np.where(v > R5_HI, 'hi', 'mid')), index=v.index)
    ch = z[z != z.shift()]
    since = str(ch.index[-1].date()) if len(ch) else None
    return dict(v=r(last, 1), lo=R5_LO, hi=R5_HI, zone=zone, since=since, days=days,
                date=str(v.index[-1].date()), hist=weekly_hist(v, n=52, nd=1))


# ---------- 과거 검증 ----------
def fwd_table(qqq):
    """주간(금요일) 기준 QQQ 4·12주 뒤 수익률과 12주 안 최대 하락(%)."""
    w = wk(qqq)
    f4 = (w.shift(-4) / w - 1) * 100
    f12 = (w.shift(-12) / w - 1) * 100
    dd = []
    q = qqq.dropna()
    for d in w.index:
        seg = q.loc[d:].iloc[:61]
        dd.append((seg.min() / seg.iloc[0] - 1) * 100 if len(seg) >= 61 else np.nan)
    return pd.DataFrame(dict(f4=f4, f12=f12, dd=pd.Series(dd, index=w.index)))


def stats(F, mask):
    s = F[mask.reindex(F.index).fillna(False).astype(bool)].dropna()
    if not len(s):
        return dict(n=0)
    return dict(n=int(len(s)), r4=r(s.f4.mean(), 1), r12=r(s.f12.mean(), 1),
                up12=r((s.f12 > 0).mean() * 100, 0), dd=r(s.dd.mean(), 1))


def verdict(res):
    b, g, w = res['base'], res['st'].get('good', {}), res['st'].get('warn', {})
    if w.get('n', 0) < 20:
        return 'thin', '주의였던 주가 적어서 판단하기 일러요.'
    gap = (w.get('r12') or 0) - b['r12']
    ddgap = (w.get('dd') or 0) - b['dd']
    if gap <= -1.0 or ddgap <= -1.5:
        return 'ok', '주의일 때 뒤 수익이 낮거나 하락이 깊어서, 기준이 위험을 잘 가른 편이에요.'
    if gap >= 1.0:
        return 'rev', '주의일 때 오히려 뒤 수익이 더 좋았어요. 기준을 다시 볼 만해요.'
    return 'flat', '주의와 평소의 차이가 작아요. 이 줄 하나로 판단하기는 어려워요.'


def weekly_state(daily_state, w_index):
    """일별 상태를 주간 날짜에 맞춰요."""
    return daily_state.reindex(w_index, method='ffill')


def backtests(px):
    q = px['QQQ']
    F = fwd_table(q)
    wi = F.index
    out = {}

    def pack(k, st_w, rule):
        st_w = st_w.dropna()
        F2 = F.loc[st_w.index]
        res = dict(rule=rule, since=str(st_w.index[0].date()), base=stats(F2, pd.Series(True, index=F2.index)),
                   st={s: stats(F2, st_w == s) for s in ('good', 'mid', 'warn')})
        res['ok'], res['say'] = verdict(res)
        out[k] = res

    if 'HYG' in px and 'IEF' in px:
        a = (px['HYG'] / px['IEF']).dropna()
        m50 = a.rolling(50).mean()
        aw = wk(a)
        ch = aw.pct_change(4) * 100
        above = (a >= m50).reindex(aw.index, method='ffill')
        st = pd.Series('mid', index=aw.index)
        st[(ch < T['credit_warn']) & ~above] = 'warn'
        st[(ch >= 0) & above] = 'good'
        st[ch.isna() | m50.reindex(aw.index, method='ffill').isna()] = np.nan
        pack('credit', weekly_state(st, wi), '4주 변화 −1% 아래이고 50일 평균 아래면 주의')

    if '^MOVE' in px:
        m = wk(px['^MOVE'])
        ch = m.pct_change(4) * 100
        st = pd.Series('mid', index=m.index)
        st[(m < T['move_good']) & (ch <= 0)] = 'good'
        st[(m > T['move_warn']) | (ch > 20)] = 'warn'
        st[ch.isna()] = np.nan
        pack('move', weekly_state(st, wi), '120 넘거나 4주에 20% 넘게 오르면 주의')

    if '^TNX' in px and '^IRX' in px:
        s = (px['^TNX'] - px['^IRX']).dropna()
        inv = (s < 0).astype(float)
        un = (inv.rolling(130).max() > 0) & (s > 0)
        st = pd.Series('mid', index=s.index)
        st[s > 0.25] = 'good'
        st[(s < 0) | un] = 'warn'
        st.iloc[:130] = np.nan
        pack('curve', weekly_state(st, wi), '10년−3개월이 뒤집혔거나 6개월 안에 풀렸으면 주의')

    if 'QQEW' in px:
        c = (px['QQEW'] / q).dropna()
        cw = wk(c)
        ch = cw.pct_change(13) * 100
        st = pd.Series('mid', index=cw.index)
        st[ch > 0] = 'good'
        st[ch < T['conc_warn']] = 'warn'
        st[ch.isna()] = np.nan
        pack('conc', weekly_state(st, wi), '13주 동안 QQQ보다 3% 넘게 뒤지면 주의')

    v = vol20(q)
    st = pd.Series('mid', index=v.index)
    st[v < T['vol_good']] = 'good'
    st[v > T['vol_warn']] = 'warn'
    pack('decay', weekly_state(st, wi), 'QQQ 20일 변동성 18% 아래 좋음, 28% 위 주의')

    st = pd.Series('mid', index=v.index)
    st[v < R5_LO] = 'good'
    st[v > R5_HI] = 'warn'
    pack('r5', weekly_state(st, wi), 'QQQ 20일 변동성 18% 아래, 18~22%, 22% 위')
    return out


# ---------- 아침 알림 ----------
def alert_text(risk, band, market):
    ST = dict(good='좋음', mid='보통', warn='주의')
    lines = []
    asof = (market or {}).get('vol', {}).get('date') or risk.get('asof')
    try:
        d = dt.date.fromisoformat(asof)
        lines.append(f'[아침 시장 요약] {d.month}월 {d.day}일 미국 마감 기준')
    except Exception:
        lines.append('[아침 시장 요약]')
    V = (market or {}).get('vol') or {}
    G = (market or {}).get('fg') or {}
    parts = []
    if V.get('v') is not None:
        x = V['v']
        parts.append(f"VIX {x:.1f}({'안정' if x < 15 else '보통' if x < 20 else '경계' if x < 30 else '공포'})")
    if G.get('score') is not None:
        s = G['score']
        lab = '극도의 공포' if s < 25 else '공포' if s < 45 else '중립' if s < 55 else '탐욕' if s < 75 else '극도의 탐욕'
        parts.append(f'공포탐욕 {s:.0f}({lab})')
    if V.get('dd') is not None:
        parts.append(f"S&P 500 고점 대비 {V['dd']:+.1f}%".replace('+-', '−').replace('-', '−'))
    if parts:
        lines.append(' · '.join(parts))
    g = risk['regime']
    rt = '위험 선호 쪽' if g['st'] == 'on' else '위험 회피 쪽' if g['st'] == 'off' else '신호가 엇갈림'
    lines.append(f"위험 신호: {rt} (좋음 {g['good']} · 주의 {g['warn']} / {g['n']}개)")
    warn = [i['name'] for i in risk['items'] if i['st'] == 'warn']
    if warn:
        lines.append('주의: ' + ', '.join(warn))
    if band:
        z = '18% 아래' if band['zone'] == 'lo' else '22% 위' if band['zone'] == 'hi' else '18~22% 경계 구간'
        lines.append(f"R5 변동성: QQQ 20일 {band['v']:.1f}% ({z})")
    lines.append('대시보드: 홈 화면 위젯을 누르면 열려요')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/preview.json')
    ap.add_argument('--bars', default=None)
    a = ap.parse_args()

    risk = fresh_risk(a.bars)
    print('fresh risk:', [(i['k'], i['st'], i.get('date')) for i in risk['items']], flush=True)

    px = r5_risk.yahoo(['HYG', 'IEF', 'QQEW', 'QQQ', '^MOVE', '^TNX', '^IRX'], period='max')
    print('max history:', {k: str(v.index[0].date()) for k, v in px.items()}, flush=True)
    band = bt = None
    if 'QQQ' in px:
        from r5_fresh import freshen
        try:
            freshen(px)
        except Exception:
            pass
        band = r5_band(px['QQQ'])
        bt = backtests(px)
        print('band', {k: band[k] for k in ('v', 'zone', 'since', 'days')}, flush=True)
        for k, v in bt.items():
            print('bt', k, v['since'], v['base'], v['st'], v['ok'], flush=True)

    market = None
    try:
        with open('data/market.json', encoding='utf-8') as f:
            market = json.load(f)
    except Exception:
        pass
    out = dict(kind='preview', v=1, made=dt.datetime.now().strftime('%Y-%m-%d %H:%M'),
               risk=risk, band=band, bt=bt, alert=alert_text(risk, band, market))
    print(out['alert'], flush=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, separators=(',', ':'))


if __name__ == '__main__':
    main()
