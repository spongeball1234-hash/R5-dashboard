"""위험 신호 9가지 계산 → data/risk.json (평일 아침 자동 실행)

흐름 탭 맨 위 '위험 신호' 카드가 이 파일을 읽어요.
  1 신용 스프레드(HYG÷IEF)   2 순유동성(연준 자산 − 재무부 계좌 − 역레포)
  3 MOVE(채권 변동성)          4 장단기 금리차(10년−2년, 10년−3개월)
  5 10년 실질금리·기대 인플레  6 동일가중 대비(QQEW÷QQQ)
  7 TQQQ 변동성 비용           8 2단계 종목 비율(나스닥 100 + S&P 500)
  9 위험 체제 한 줄 판단(1~8을 합친 것)
받지 못한 값은 sample=True 로 예시 값을 넣어요.

  python scripts/r5_risk.py --out data/risk.json [--bars data/bars]
"""
import argparse, io, json, math, os, sys, datetime as dt
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 판단 기준. 숫자는 여기서 바꿔요
T = dict(
    credit_warn=-1.0,     # HYG÷IEF 4주 변화(%)가 이보다 낮고 50일 평균 아래면 주의
    move_warn=120, move_good=90,
    real_warn=2.0, real_step=0.20,   # 실질금리가 2% 넘고 4주에 0.2%p 넘게 오르면 주의
    conc_warn=-3.0,       # QQEW÷QQQ 13주 변화(%)가 이보다 낮으면 쏠림 주의
    vol_good=18.0, vol_warn=28.0,    # QQQ 20일 변동성(연율 %)
    s2_good=40.0, s2_warn=25.0, s2_drop=5.0,
    liq_warn=-2.0,        # 순유동성 13주 변화(%)
)

def r(x, n=2):
    return None if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) else round(float(x), n)

def yahoo(tickers, period='2y'):
    import yfinance as yf
    out = {}
    try:
        df = yf.download(tickers, period=period, interval='1d', auto_adjust=True, group_by='ticker', progress=False, threads=True)
        for t in tickers:
            try:
                s = df[t]['Close'].dropna()
                if len(s) > 30:
                    out[t] = s
            except Exception:
                pass
    except Exception as e:
        print('yahoo fail', e, flush=True)
    for t in [t for t in tickers if t not in out]:
        try:
            s = yf.download(t, period=period, interval='1d', auto_adjust=True, progress=False, threads=False, multi_level_index=False)['Close'].dropna()
            if len(s) > 30:
                out[t] = s
        except Exception:
            pass
    return out

def wk(s):
    s = s.dropna()
    w = s.resample('W-FRI').last().dropna()
    if len(w) and len(s):
        w.index = [min(i, s.index[-1]) for i in w.index]   # 이번 주는 마지막 거래일로
    return w

def weekly_hist(s, n=52, nd=2):
    w = wk(s).tail(n)
    return [[str(i.date()), r(v, nd)] for i, v in w.items()]

def wchg(s, weeks):
    w = wk(s)
    if len(w) <= weeks:
        return None
    return w.iloc[-1], w.iloc[-1 - weeks]

# ---------- 금리: 미 재무부 일별 금리표 ----------
def treasury(kind):
    """kind: daily_treasury_yield_curve 또는 daily_treasury_real_yield_curve"""
    import requests
    y = dt.date.today().year
    frames = []
    for yr in (y - 1, y):
        url = ('https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/'
               f'{yr}/all?type={kind}&field_tdr_date_value={yr}&page&_format=csv')
        try:
            t = requests.get(url, timeout=40, headers={'User-Agent': 'r5-dashboard'})
            if t.ok and t.text.startswith('Date'):
                frames.append(pd.read_csv(io.StringIO(t.text)))
        except Exception as e:
            print('treasury fail', kind, yr, e, flush=True)
    if not frames:
        return None
    d = pd.concat(frames)
    d['Date'] = pd.to_datetime(d['Date'])
    return d.set_index('Date').sort_index()

# ---------- 순유동성: 연준 H.4.1 총자산 − 재무부 계좌(TGA) − 역레포 ----------
UA = {'User-Agent': 'Mozilla/5.0 (r5-dashboard)'}

def fed_total_assets():
    """연준 자료 내려받기(H.4.1)에서 연준 전체 총자산 수요일 값(백만 달러)."""
    import requests, zipfile
    import xml.etree.ElementTree as ET
    t = requests.get('https://www.federalreserve.gov/datadownload/Output.aspx', params={'rel': 'H41', 'filetype': 'zip'},
                     headers=UA, timeout=90)
    t.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(t.content))
    best = None
    for ev, el in ET.iterparse(z.open('H41_data.xml'), events=('end',)):
        if el.tag.split('}')[-1] != 'Series':
            continue
        at = el.attrib
        name = at.get('SERIES_NAME', '')
        exact = name.split('.')[-2:] == ['RESPPA_N', 'WW'] or name in ('RESPPA_N.WW', 'H0.RESPPA_N.WW')
        attr = (at.get('CATEGORY') == 'ASSET' and at.get('SUBCATEGORY') == 'TA' and at.get('COMPONENT') == 'TA'
                and at.get('DISTRIBUTION') in ('TOT', 'TOTAL', '0') and name.endswith('.WW'))
        if exact or (attr and best is None):
            obs = [(o.attrib.get('TIME_PERIOD'), o.attrib.get('OBS_VALUE')) for o in el if o.tag.split('}')[-1] == 'Obs']
            ser = pd.Series({pd.Timestamp(d): float(v) for d, v in obs if v not in (None, '', 'NaN')}).sort_index()
            best = (name, ser)
            if exact:
                el.clear()
                break
        el.clear()
    if best is None:
        return None
    print('fed total assets series', best[0], best[1].tail(2).to_dict(), flush=True)
    ser = best[1]
    if ser.empty or not (4e6 < ser.iloc[-1] < 1.2e7):   # 4조~12조 달러가 아니면 다른 계열로 봄
        print('fed total assets out of range', flush=True)
        return None
    return ser

def tga_balance(start):
    """재무부 일일 보고(DTS)의 TGA 마감 잔액(백만 달러)."""
    import requests
    t = requests.get('https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/operating_cash_balance',
                     params={'filter': f'record_date:gte:{start}', 'sort': 'record_date', 'page[size]': '10000'}, headers=UA, timeout=40)
    t.raise_for_status()
    out = {}
    for x in t.json()['data']:
        at = x.get('account_type', '')
        if 'Closing Balance' in at and ('TGA' in at or 'Treasury General Account' in at):
            for k in ('close_today_bal', 'open_today_bal'):
                v = x.get(k)
                if v not in (None, '', 'null'):
                    out[pd.Timestamp(x['record_date'])] = float(v)
                    break
    return pd.Series(out).sort_index() if out else None

def rrp_balance(start):
    """뉴욕 연준 역레포 하루 받아들인 금액(백만 달러)."""
    import requests
    end = dt.date.today().isoformat()
    t = requests.get('https://markets.newyorkfed.org/api/rp/reverserepo/propositions/search.json',
                     params={'startDate': start, 'endDate': end}, headers=UA, timeout=40)
    t.raise_for_status()
    out = {}
    for o in t.json()['repo']['operations']:
        if o.get('operationType', 'Reverse Repo') == 'Reverse Repo' and o.get('totalAmtAccepted') is not None:
            d = pd.Timestamp(o['operationDate'])
            out[d] = out.get(d, 0) + float(o['totalAmtAccepted']) / 1e6
    return pd.Series(out).sort_index() if out else None

def net_liquidity():
    start = (dt.date.today() - dt.timedelta(days=430)).isoformat()
    try:
        ta = fed_total_assets()
        tga = tga_balance(start)
        rrp = rrp_balance(start)
    except Exception as e:
        print('liquidity fail', type(e).__name__, e, flush=True)
        return None
    if ta is None or tga is None or rrp is None:
        print('liquidity missing', ta is None, tga is None, rrp is None, flush=True)
        return None
    ta = ta[ta.index >= pd.Timestamp(start)]
    days = pd.date_range(min(tga.index[0], rrp.index[0]), max(ta.index[-1], tga.index[-1], rrp.index[-1]), freq='D')
    tga_d = tga.reindex(days).ffill()
    rrp_d = rrp.reindex(days).ffill().fillna(0)
    nl = (ta - tga_d.reindex(ta.index) - rrp_d.reindex(ta.index)).dropna() / 1e6   # 조 달러
    print('net liquidity', nl.tail(3).round(3).to_dict(), flush=True)
    return nl

# ---------- 2단계 종목 비율 ----------
LASTD = [None]

def stage2_hist(closes, weeks=26):
    from r5_screener import stage_of
    rows = []
    LASTD[0] = max(c.index[-1] for c in closes.values())
    W = {t: c.resample('W-FRI').last().dropna() for t, c in closes.items()}
    W = {t: w for t, w in W.items() if len(w) >= 60}
    if len(W) < 100:
        return None, 0
    ends = sorted(set().union(*[set(w.index[-weeks:]) for w in W.values()]))[-weeks:]
    for e in ends:
        n2 = n = 0
        for w in W.values():
            ww = w[w.index <= e]
            if len(ww) < 55:
                continue
            ma = ww.rolling(30).mean()
            st = stage_of(pd.DataFrame({'Close': ww}), ma)
            if st is None:
                continue
            n += 1
            n2 += st == 2
        if n:
            rows.append([str(min(e, LASTD[0]).date()), r(n2 / n * 100, 1)])
    return rows, len(W)

def bars_closes(folder):
    out = {}
    try:
        idx = json.load(open(os.path.join(folder, 'index.json'), encoding='utf-8'))['list']
    except Exception:
        return out
    for t in idx:
        if t.endswith(('.KS', '.KQ')) or t.startswith('^'):
            continue
        try:
            o = json.load(open(os.path.join(folder, t.replace('/', '_') + '.json'), encoding='utf-8'))
            out[t] = pd.Series(o['c'], index=pd.to_datetime(o['d']), dtype=float).dropna()
        except Exception:
            pass
    return out

# ---------- 예시 값 ----------
def sample_hist(base, drift, noise, n=52, seed=1):
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(dt.date.today()) - pd.offsets.Week(weekday=4)
    idx = pd.date_range(end=end, periods=n, freq='W-FRI')
    v = base + np.cumsum(rng.normal(drift, noise, n))
    v = v - v[-1] + base
    return [[str(i.date()), r(x, 2)] for i, x in zip(idx, v)]

def item(k, name, **kw):
    d = dict(k=k, name=name, sample=False)
    d.update(kw)
    return d

def build(bars=None):
    items = []
    px = yahoo(['HYG', 'IEF', 'QQEW', 'QQQ', 'TQQQ', '^MOVE', '^TNX', '^IRX'])
    print('야후:', sorted(px), flush=True)

    # 1 신용
    if 'HYG' in px and 'IEF' in px:
        a = (px['HYG'] / px['IEF']).dropna()
        m50 = a.rolling(50).mean().iloc[-1]
        c4 = wchg(a, 4)
        ch = (c4[0] / c4[1] - 1) * 100 if c4 else None
        st = 'warn' if (ch is not None and ch < T['credit_warn'] and a.iloc[-1] < m50) else 'good' if (ch is not None and ch >= 0 and a.iloc[-1] >= m50) else 'mid'
        items.append(item('credit', '신용 스프레드', v=r(a.iloc[-1], 4), unit='HYG÷IEF', chg=r(ch, 2), chg_unit='%', above50=bool(a.iloc[-1] >= m50),
                          st=st, hist=weekly_hist(a, nd=4), date=str(a.index[-1].date())))

    # 2 순유동성
    nl = net_liquidity()
    if nl is not None and len(nl) > 20:
        c13 = (nl.iloc[-1] / nl.iloc[-14] - 1) * 100
        st = 'warn' if c13 < T['liq_warn'] else 'good' if c13 > 0 else 'mid'
        items.append(item('liq', '순유동성', v=r(nl.iloc[-1], 2), unit='조 달러', chg=r(c13, 1), chg_unit='%', st=st,
                          hist=[[str(i.date()), r(v, 3)] for i, v in nl.tail(52).items()], date=str(nl.index[-1].date())))
    else:
        h = sample_hist(5.85, -0.004, 0.03, seed=2)
        items.append(item('liq', '순유동성', v=5.85, unit='조 달러', chg=-1.2, chg_unit='%', st='mid', hist=h, date=h[-1][0], sample=True))

    # 3 MOVE
    if '^MOVE' in px:
        m = px['^MOVE']
        c4 = wchg(m, 4)
        ch = (c4[0] / c4[1] - 1) * 100 if c4 else None
        v = m.iloc[-1]
        st = 'warn' if (v > T['move_warn'] or (ch or 0) > 20) else 'good' if (v < T['move_good'] and (ch or 0) <= 0) else 'mid'
        items.append(item('move', 'MOVE 지수', v=r(v, 1), unit='', chg=r(ch, 1), chg_unit='%', st=st, hist=weekly_hist(m, nd=1), date=str(m.index[-1].date())))

    # 4 금리차, 5 실질금리
    nom = treasury('daily_treasury_yield_curve')
    real = treasury('daily_treasury_real_yield_curve')
    s102 = s103 = None
    if nom is not None and {'10 Yr', '2 Yr', '3 Mo'} <= set(nom.columns):
        s102 = (nom['10 Yr'] - nom['2 Yr']).dropna()
        s103 = (nom['10 Yr'] - nom['3 Mo']).dropna()
        src = '미 재무부'
    elif '^TNX' in px and '^IRX' in px:
        s103 = (px['^TNX'] - px['^IRX']).dropna()
        src = '야후'
    if s103 is not None and len(s103) > 60:
        last = s103.iloc[-1]
        inv = (s103 < 0)
        recent_un = bool(inv.iloc[-130:].any() and last > 0)
        neg = last < 0 or (s102 is not None and s102.iloc[-1] < 0)
        st = 'warn' if (neg or recent_un) else 'good' if (last > 0.25 and (s102 is None or s102.iloc[-1] > 0.25)) else 'mid'
        items.append(item('curve', '장단기 금리차', v=r(s102.iloc[-1] if s102 is not None else last, 2), unit='%p',
                          v2=r(last, 2), inv=bool(neg), unin=recent_un, has102=s102 is not None, st=st,
                          hist=weekly_hist(s102 if s102 is not None else s103), date=str(s103.index[-1].date()), src=src))
    if real is not None and '10 YR' in [c.upper() for c in real.columns] and nom is not None and '10 Yr' in nom.columns:
        rc = [c for c in real.columns if c.upper() == '10 YR'][0]
        ry = real[rc].dropna()
        be = (nom['10 Yr'] - real[rc]).dropna()
        c4 = wchg(ry, 4)
        ch = c4[0] - c4[1] if c4 else None
        st = 'warn' if (ry.iloc[-1] > T['real_warn'] and (ch or 0) > T['real_step']) else 'good' if (ch is not None and ch < -T['real_step']) else 'mid'
        items.append(item('real', '10년 실질금리', v=r(ry.iloc[-1], 2), unit='%', chg=r(ch, 2), chg_unit='%p', be=r(be.iloc[-1], 2),
                          st=st, hist=weekly_hist(ry), date=str(ry.index[-1].date())))
    else:
        h = sample_hist(1.85, 0.002, 0.04, seed=5)
        items.append(item('real', '10년 실질금리', v=1.85, unit='%', chg=0.06, chg_unit='%p', be=2.35, st='mid', hist=h, date=h[-1][0], sample=True))

    # 6 쏠림
    if 'QQEW' in px and 'QQQ' in px:
        q = (px['QQEW'] / px['QQQ']).dropna()
        c13 = wchg(q, 13)
        ch = (c13[0] / c13[1] - 1) * 100 if c13 else None
        qc = wchg(px['QQQ'], 13)
        qch = (qc[0] / qc[1] - 1) * 100 if qc else None
        st = 'warn' if (ch is not None and ch < T['conc_warn']) else 'good' if (ch is not None and ch > 0) else 'mid'
        items.append(item('conc', '동일가중 대비', v=r(q.iloc[-1], 4), unit='QQEW÷QQQ', chg=r(ch, 1), chg_unit='%', qqq=r(qch, 1),
                          st=st, hist=weekly_hist(q, nd=4), date=str(q.index[-1].date())))

    # 7 TQQQ 변동성 비용
    if 'QQQ' in px:
        lr = px['QQQ'].pct_change().dropna()
        s20 = lr.tail(20).std() * math.sqrt(252)
        s60 = lr.tail(60).std() * math.sqrt(252)
        cost = 3 * s20 ** 2 * 100        # 3배: N(N−1)/2 × σ² × 252
        roll = (lr.rolling(20).std() * math.sqrt(252)).dropna()
        act = th = None
        if 'TQQQ' in px:
            a, b = px['TQQQ'].dropna(), px['QQQ'].dropna()
            j = a.index.intersection(b.index)[-252:]
            if len(j) > 200:
                act = (a[j[-1]] / a[j[0]] - 1) * 100
                th = (b[j[-1]] / b[j[0]] - 1) * 300
        st = 'good' if s20 * 100 < T['vol_good'] else 'warn' if s20 * 100 > T['vol_warn'] else 'mid'
        items.append(item('decay', 'TQQQ 변동성 비용', v=r(cost, 1), unit='%/년', vol20=r(s20 * 100, 1), vol60=r(s60 * 100, 1),
                          act1y=r(act, 1), th1y=r(th, 1), st=st, hist=[[d, r(3 * (x / 100) ** 2 * 100, 1)] for d, x in weekly_hist(roll * 100, nd=2)],
                          date=str(lr.index[-1].date())))

    # 8 2단계 비율
    closes = {}
    try:
        from r5_screener import nasdaq100, sp500, load
        u = sorted(set(nasdaq100()) | set(sp500()))
        data = load(u) if u else {}
        closes = {t: d['Close'] for t, d in data.items()}
    except Exception as e:
        print('universe fail', e, flush=True)
    if len(closes) < 100 and bars:
        closes = bars_closes(bars)
    hist, n = stage2_hist(closes) if closes else (None, 0)
    if hist and len(hist) >= 2:
        v = hist[-1][1]
        d4 = v - hist[-5][1] if len(hist) >= 5 else None
        st = 'warn' if (v < T['s2_warn'] or (d4 is not None and d4 < -T['s2_drop'])) else 'good' if (v >= T['s2_good'] and (d4 or 0) >= 0) else 'mid'
        items.append(item('s2', '2단계 종목 비율', v=v, unit='%', chg=r(d4, 1), chg_unit='%p', count=n, st=st, hist=hist, date=hist[-1][0]))

    # 9 위험 체제
    sc = [i for i in items]
    g = sum(i['st'] == 'good' for i in sc)
    w = sum(i['st'] == 'warn' for i in sc)
    reg = 'off' if w >= 4 else 'on' if (g >= 5 and w <= 1) else 'mixed'
    return dict(kind='risk', v=1, made=dt.datetime.now().strftime('%Y-%m-%d %H:%M'),
                asof=max(i['date'] for i in items) if items else None,
                regime=dict(st=reg, good=g, warn=w, n=len(sc), sample=[i['k'] for i in sc if i['sample']]),
                items=items, rules=T)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/risk.json')
    ap.add_argument('--bars', default=None)
    a = ap.parse_args()
    res = build(a.bars)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, separators=(',', ':'))
    print('위험 신호:', [(i['k'], i['st'], i['sample']) for i in res['items']], res['regime'], flush=True)
