# -*- coding: utf-8 -*-
"""R5 대시보드 검색기
나스닥 100과 S&P 500(또는 내 종목 목록)을 훑어서 조건에 맞는 종목을 scan.json 으로 저장해요.
--bars 폴더를 주면 종목마다 최근 300거래일 봉도 저장해요. 전문가 탭이 이걸 읽어서 바로 분석해요.
대시보드 '검색' 탭의 [결과 불러오기]에서 이 파일을 고르면 카드로 보여요.

설치:  pip install yfinance pandas lxml
실행:  python r5_screener.py                 # 나스닥 100
       python r5_screener.py --tickers my.txt  # 한 줄에 한 종목
선택:  환경변수 DISCORD_WEBHOOK_URL 이 있으면 결과 요약과 scan.json 을 디스코드로도 보내요.
"""
import argparse, json, math, os, sys, datetime as dt
import pandas as pd

# ---------- 조건 숫자 (여기만 바꾸면 돼요) ----------
P = dict(
    base_weeks=12,        # 횡보를 볼 기간(주)
    base_near=0.08,       # 주봉 종가가 30주선 ±8% 안
    base_min_in=10,       # 그 안에 든 주가 12주 중 10주 이상
    base_flat=0.05,       # 30주선 기울기: 12주 동안 ±5% 이내면 '평평'
    base_range=0.28,      # 횡보 구간 고가/저가 폭 28% 이하
    cross_days=3,         # 최근 3거래일 안에 200일선을 위로 뚫음
    s12_weeks=12,         # 1단계(바닥 횡보)로 볼 최소 기간(주)
    s12_flat=0.06,        # 그동안 30주선 변화가 ±6% 이내면 '평평'
    s12_near=0.10,        # 주봉 종가가 30주선 ±10% 안에 머문 주가
    s12_near_min=0.75,    #   전체의 75% 이상
    s12_below=2,          # 30주선 아래로 내려간 주가 2주 이상(위아래로 오가는 바닥)
    s12_range=0.35,       # 횡보 구간 고가/저가 폭 35% 이하
    s12_recent=3,         # 돌파가 최근 3주 안
    s12_vol=1.5,          # 돌파 주 하루 평균 거래량이 횡보 구간의 1.5배 이상(2배면 '강함')
    s12_ext=0.15,         # 지금 가격이 횡보 고점보다 15% 넘게 오르면 뺌(너무 늦음)
    pre2_gap=0.05,        # 2단계 직전: 횡보 고점 아래 5% 안까지 올라옴
    gc_days=5,            # 골든크로스: 최근 5거래일 안
    spark_days=160,       # 카드 차트에 넣을 일수
    # 하락 끝 200일선 전환 (K-GEUN Stage Transition 스크리너를 보고 비슷하게 만든 조건)
    tr_look=126,          # 하락 비율을 볼 기간(거래일, 약 6개월)
    tr_bear=0.80,         # 그 기간 중 50일선이 200일선 아래였던 날이 80% 이상
    tr_cross=20,          # 최근 20거래일 안에 종가가 200일선을 위로 넘음
    tr_hold=3,            # 확정: 최근 3거래일 연속 200일선 위
    tr_slope=-0.01,       # 확정: 200일선 20일 기울기가 −1%보다 완만(내려가다 멈춤)
    tr_far=0.15,          # 200일선보다 15% 넘게 위면 늦어서 뺌
    tr_near=0.05,         # 초기: 200일선 아래 5% 안까지 올라옴
    tr_dv=5.0,            # 하루 평균 거래대금 500만 달러 이상(20일 평균)
)
PRESETS = {
    'stage12': {'name': '1→2단계 돌파',
                'desc': '30주선이 평평한 바닥(1단계)을 12주 넘게 다지다가, 최근 3주 안에 횡보 고점과 30주선을 거래량을 싣고 넘은 종목'},
    'pre2':    {'name': '2단계 직전',
                'desc': '1단계 바닥을 다지는 중인데 횡보 고점 5% 아래까지 올라왔고, 30주선이 고개를 들고, 시장보다 힘이 세지는 종목'},
    'base200': {'name': '횡보 후 200일선 돌파',
                'desc': '30주선 근처에서 12주 넘게 옆으로 가다가, 최근 3거래일 안에 200일선을 위로 뚫은 종목'},
    'trans':   {'name': '하락 끝 전환 확정',
                'desc': '반년 가까이 하락 배열이던 종목이 최근 200일선 위로 올라와 3일 넘게 버티고, 짧은 이동평균선이 정배열로 선 종목'},
    'trans_e': {'name': '하락 끝 전환 초기',
                'desc': '반년 가까이 하락 배열이던 종목이 200일선 바로 아래까지 올라왔거나 막 넘었고, 짧은 이동평균선이 위를 향하는 종목'},
    'golden':  {'name': '골든크로스',
                'desc': '최근 5거래일 안에 50일선이 200일선을 위로 넘은 종목'},
}

def nasdaq100():
    try:
        import requests
        html = requests.get('https://en.wikipedia.org/wiki/Nasdaq-100',
                            headers={'User-Agent': 'r5-screener'}, timeout=20).text
        import io
        for t in pd.read_html(io.StringIO(html)):
            tk = [c for c in t.columns if 'Ticker' in str(c) or 'Symbol' in str(c)]
            if tk and 90 <= len(t) <= 110:
                co = [c for c in t.columns if 'Company' in str(c)]
                names = t[co[0]] if co else t[tk[0]]
                return dict(zip(t[tk[0]].astype(str).str.replace('.', '-'), names.astype(str)))
        print('나스닥 100 표를 못 찾았어요. 저장된 목록을 써요.', file=sys.stderr)
    except Exception as e:
        print('나스닥 100 목록을 못 받아왔어요. 저장된 목록을 써요:', e, file=sys.stderr)
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from r5_flow import NDX_FALLBACK
        return {t: t for t in NDX_FALLBACK}
    except Exception:
        return {}

SPX_NAME = 'S&P 500'

def sp500():
    try:
        import requests, io
        html = requests.get('https://en.wikipedia.org/wiki/List_of_S%26P_500_companies',
                            headers={'User-Agent': 'r5-screener'}, timeout=20).text
        for t in pd.read_html(io.StringIO(html)):
            if 'Symbol' in t.columns and 480 <= len(t) <= 520:
                nm = t['Security'] if 'Security' in t.columns else t['Symbol']
                return dict(zip(t['Symbol'].astype(str).str.replace('.', '-'), nm.astype(str)))
        print('S&P 500 표를 못 찾았어요.', file=sys.stderr)
    except Exception as e:
        print('S&P 500 목록을 못 받아왔어요:', e, file=sys.stderr)
    return {}

def extra_list():
    """저장소 맨 위 tickers.txt 에 적은 종목(한 줄에 하나, # 뒤는 메모)"""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tickers.txt')
    out = {}
    try:
        for l in open(p, encoding='utf-8'):
            l = l.split('#')[0].strip().upper()
            if l and len(l) <= 12 and all(ch.isalnum() or ch in '.-^=' for ch in l):
                out[l] = ''
    except FileNotFoundError:
        pass
    return out

def load(tickers):
    import yfinance as yf
    df = yf.download(tickers, period='2y', interval='1d', auto_adjust=True,
                     group_by='ticker', progress=False, threads=True)
    out = {}
    def take(t, d):
        try:
            d = d.dropna(subset=['Close'])
            if len(d) > 60:
                out[t] = d[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
        except Exception:
            pass
    for t in tickers:
        try:
            take(t, df[t] if len(tickers) > 1 else df)
        except Exception:
            pass
    # 한꺼번에 받다가 빠진 종목은 하나씩 다시 받아요
    for t in [t for t in tickers if t not in out]:
        try:
            take(t, yf.download(t, period='2y', interval='1d', auto_adjust=True, progress=False, threads=False, multi_level_index=False))
        except Exception:
            pass
    # 마지막 날 봉이 늦게 올라오는 종목은 어제 하루치를 채워요
    try:
        from r5_fresh import freshen_ohlcv
        freshen_ohlcv(out)
    except Exception as e:
        print('freshen fail', e, flush=True)
    return out

def r(x, n=2):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)

def weekly(d):
    w = d.resample('W-FRI').agg({'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'mean'}).dropna()
    w['D'] = pd.Series(d.index, index=d.index).resample('W-FRI').last().reindex(w.index)
    return w

def stage_of(w, ma):
    """지금 몇 단계인지: 30주선 기울기(4주)와 가격 위치로 정해요"""
    m = ma.dropna()
    if len(m) < 25:
        return None
    s = m.iloc[-1] / m.iloc[-5] - 1
    p = w['Close'].iloc[-1]
    if s > 0.005:
        return 2 if p > m.iloc[-1] else 3
    if s < -0.005:
        return 4 if p < m.iloc[-1] else 1
    return 3 if m.iloc[-1] > m.iloc[-21] * 1.05 else 1

def stage_info(w, ma, rs):
    out = {'stage': stage_of(w, ma)}
    if rs is not None and len(rs.dropna()) > 14:
        out['rs'] = r(rs.iloc[-1] * 100, 1)
        out['rs_up'] = bool(rs.iloc[-1] > rs.iloc[-14])
    return out

def base_ok(bw, bm):
    """1단계 바닥인지: 30주선 평평, 그 근처를 오가고, 폭이 좁음"""
    n = len(bw)
    if n < P['s12_weeks'] or bm.isna().any():
        return None
    flat = bm.iloc[-1] / bm.iloc[0] - 1
    dev = bw['Close'] / bm - 1
    near = int((dev.abs() <= P['s12_near']).sum())
    below = int((dev < 0).sum())
    rng = bw['High'].max() / bw['Low'].min() - 1
    if abs(flat) <= P['s12_flat'] and near >= P['s12_near_min'] * n and below >= P['s12_below'] and rng <= P['s12_range']:
        return dict(base_in=near, base_flat=r(flat * 100, 1), base_range=r(rng * 100, 1),
                    base_lo=r(bw['Low'].min()), base_hi=r(bw['High'].max()), base_top=r(bw['Close'].max()),
                    base_from=str(bw['D'].iloc[0].date() - dt.timedelta(days=4)), base_weeks=n)
    return None

def stage12(w, ma, rs, c):
    nb = P['s12_weeks']
    for j in range(1, P['s12_recent'] + 1):
        k = len(w) - j
        if k - nb < 30:
            break
        b = base_ok(w.iloc[k - nb:k], ma.iloc[k - nb:k])
        if not b:
            continue
        wc, m = w['Close'].iloc[k], ma.iloc[k]
        top = w['Close'].iloc[k - nb:k].max()
        if not (wc > top and wc > m):
            continue
        if ma.iloc[k] < ma.iloc[k - 4] * 0.995:
            continue
        vx = w['Volume'].iloc[k] / w['Volume'].iloc[k - nb:k].mean()
        if vx < P['s12_vol']:
            continue
        rs_up = rs is not None and not math.isnan(rs.iloc[k]) and rs.iloc[k] > rs.iloc[k - 13]
        if not rs_up:
            continue
        last = c.iloc[-1]
        if last > top * (1 + P['s12_ext']) or last < ma.iloc[-1]:
            continue
        b.update(s12_week=str(w['D'].iloc[k].date()), s12_vol=r(vx, 1), s12_ma=('up' if ma.iloc[k] > ma.iloc[k - 4] * 1.005 else 'flat'),
                 s12_over=r((last / top - 1) * 100, 1))
        return b
    return None

def pre2(w, ma, rs, c):
    nb = P['s12_weeks']
    k = len(w) - 1
    b = base_ok(w.iloc[k - nb:k], ma.iloc[k - nb:k])
    if not b:
        return None
    top = w['Close'].iloc[k - nb:k].max()
    last = c.iloc[-1]
    if not (top * (1 - P['pre2_gap']) <= last <= top and last > ma.iloc[k]):
        return None
    if ma.iloc[k] < ma.iloc[k - 4] * 0.995:
        return None
    if rs is None or math.isnan(rs.iloc[k]) or not rs.iloc[k] > rs.iloc[k - 13]:
        return None
    b.update(pre_gap=r((top / last - 1) * 100, 1))
    return b

def transition(d, c, s50, s200):
    """긴 하락 배열 뒤 200일선 위로 올라오며 이동평균선이 정배열되는지"""
    L = P['tr_look']
    if len(c) < 200 + L + 25:
        return None
    bear = float((s50.iloc[-L:] < s200.iloc[-L:]).mean())
    if bear < P['tr_bear']:
        return None
    dv = float((c * d['Volume']).iloc[-20:].mean()) / 1e6
    if dv < P['tr_dv']:
        return None
    e10 = c.ewm(span=10, adjust=False).mean()
    s20 = c.rolling(20).mean()
    last, m200 = c.iloc[-1], s200.iloc[-1]
    dist = last / m200 - 1
    slope = s200.iloc[-1] / s200.iloc[-21] - 1
    up = c > s200
    k = P['tr_cross']
    xs = [i for i in range(1, k + 1) if up.iloc[-i] and not up.iloc[-i - 1]]
    short_up = last > s20.iloc[-1] > s50.iloc[-1] and s20.iloc[-1] > s20.iloc[-6] and s50.iloc[-1] >= s50.iloc[-11]
    out = dict(tr_bear=r(bear * 100, 1), tr_dv=r(dv, 1), tr_dist=r(dist * 100, 1), tr_slope=r(slope * 100, 2),
               tr_x=str(c.index[-xs[-1]].date()) if xs else '')
    if dist > P['tr_far'] or not short_up:
        return None
    hold = bool(up.iloc[-P['tr_hold']:].all())
    if xs and hold and last > e10.iloc[-1] and slope >= P['tr_slope']:
        return dict(kind='trans', **out)
    if (xs and up.iloc[-1]) or (-P['tr_near'] <= dist <= 0):
        return dict(kind='trans_e', **out)
    return None

def check(d, spy_w=None):
    if len(d) < 260:
        return None
    c, v = d['Close'], d['Volume']
    s50, s150, s200 = c.rolling(50).mean(), c.rolling(150).mean(), c.rolling(200).mean()
    vol50 = v.rolling(50).mean()
    w = weekly(d)
    w30 = w['Close'].rolling(30).mean()
    rs = None
    if spy_w is not None:   # 시장(SPY) 대비 힘: (종목/SPY)를 52주 평균과 비교 (맨스필드 RS)
        x = (w['Close'] / spy_w.reindex(w.index)).astype(float)
        rs = x / x.rolling(52).mean() - 1
    hits, info = [], {}

    # 1) 횡보 후 200일선 돌파
    nb = P['base_weeks']
    if len(w) > nb + 31:
        bw = w.iloc[-nb-1:-1]; bm = w30.iloc[-nb-1:-1]
        near = ((bw['Close'] / bm - 1).abs() <= P['base_near']).sum()
        flat = abs(bm.iloc[-1] / bm.iloc[0] - 1)
        rng = bw['High'].max() / bw['Low'].min() - 1
        k = P['cross_days']
        cross = [i for i in range(1, k + 1)
                 if c.iloc[-i] > s200.iloc[-i] and c.iloc[-i-1] <= s200.iloc[-i-1]]
        info.update(base_in=int(near), base_flat=r(flat * 100, 1), base_range=r(rng * 100, 1),
                    base_lo=r(bw['Low'].min()), base_hi=r(bw['High'].max()),
                    base_from=str(bw.index[0].date() - dt.timedelta(days=4)))
        if (near >= P['base_min_in'] and flat <= P['base_flat'] and rng <= P['base_range']
                and cross and c.iloc[-1] > s200.iloc[-1]):
            i = cross[-1]
            hits.append('base200')
            info.update(brk=str(c.index[-i].date()), brk_vol=r(v.iloc[-i] / vol50.iloc[-i], 1))

    # 2) 1→2단계 돌파, 2단계 직전 (주봉, 와인스타인 단계)
    if len(w) > 60:
        info.update(stage_info(w, w30, rs))
        hit12 = stage12(w, w30, rs, c)
        if hit12:
            hits.append('stage12'); info.update(hit12)
        else:
            hp = pre2(w, w30, rs, c)
            if hp:
                hits.append('pre2'); info.update(hp)

    # 3) 하락 끝 200일선 전환 (확정 / 초기)
    tr = transition(d, c, s50, s200)
    if tr:
        hits.append(tr.pop('kind')); info.update(tr)

    # 4) 골든크로스
    for i in range(1, P['gc_days'] + 1):
        if s50.iloc[-i] > s200.iloc[-i] and s50.iloc[-i-1] <= s200.iloc[-i-1]:
            hits.append('golden'); info.update(gc=str(c.index[-i].date())); break

    if not hits:
        return None
    n = P['spark_days']
    return dict(hit=hits, date=str(c.index[-1].date()), close=r(c.iloc[-1]),
                chg=r((c.iloc[-1] / c.iloc[-2] - 1) * 100), s200=r(s200.iloc[-1]),
                over200=r((c.iloc[-1] / s200.iloc[-1] - 1) * 100, 1), w30=r(w30.iloc[-1]),
                vol=r(v.iloc[-1] / vol50.iloc[-1], 1),
                d0=str(c.index[-n].date()),
                c=[r(x) for x in c.iloc[-n:]], m200=[r(x) for x in s200.iloc[-n:]],
                m150=[r(x) for x in s150.iloc[-n:]], **info)

def scan(data, names, universe, only=None):
    hits = []
    bw = weekly(data['SPY'])['Close'] if 'SPY' in data else None
    for t, d in data.items():
        if only is not None and t not in only:
            continue
        try:
            h = check(d, bw)
        except Exception as e:
            print(t, '건너뜀:', e, file=sys.stderr); continue
        if h:
            hits.append(dict(t=t, name=names.get(t, ''), **h))
    order = list(PRESETS)
    hits.sort(key=lambda h: (min(order.index(k) for k in h['hit']), -len(h['hit']), h['t']))
    last = max((str(d.index[-1].date()) for t, d in data.items() if only is None or t in only), default='')
    return dict(v=1, asof=last, made=dt.datetime.now().strftime('%Y-%m-%d %H:%M'),
                universe=universe, count=len(only) if only is not None else len(data), presets=PRESETS, params=P, hits=hits)

def save_bars(data, names, folder, days=300):
    """전문가 탭이 읽을 종목별 봉 파일. 한 종목에 15KB 정도예요"""
    os.makedirs(folder, exist_ok=True)
    idx = {}
    for t, d in data.items():
        d = d.tail(days)
        if len(d) < 60:
            continue
        nd = 0 if d['Close'].iloc[-1] >= 1000 else 2 if d['Close'].iloc[-1] >= 10 else 3
        rr = lambda s: [None if math.isnan(x) else round(float(x), nd) for x in s]
        o = dict(t=t, n=names.get(t, ''), asof=str(d.index[-1].date()), d=[str(x.date()) for x in d.index],
                 o=rr(d['Open']), h=rr(d['High']), l=rr(d['Low']), c=rr(d['Close']),
                 v=[0 if math.isnan(x) else int(x) for x in d['Volume']])
        with open(os.path.join(folder, t.replace('/', '_') + '.json'), 'w', encoding='utf-8') as f:
            json.dump(o, f, ensure_ascii=False, separators=(',', ':'))
        idx[t] = names.get(t, '')
    with open(os.path.join(folder, 'index.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(v=1, made=dt.datetime.now().strftime('%Y-%m-%d %H:%M'), list=idx), f, ensure_ascii=False, separators=(',', ':'))
    return len(idx)

def discord(res, path):
    url = os.environ.get('DISCORD_WEBHOOK_URL')
    if not url:
        return
    import requests
    lines = [f"검색기 {res['asof']} · {res['universe']} {res['count']}종목 중 {len(res['hits'])}개"]
    for h in res['hits'][:15]:
        st = f" · 지금 {h['stage']}단계" if h.get('stage') else ''
        lines.append(f"{h['t']} {', '.join(PRESETS[k]['name'] for k in h['hit'])}{st} · 200일선 대비 {h['over200']:+}%")
    with open(path, 'rb') as f:   # scan.json 을 같이 붙여서, 휴대폰에서 받아 대시보드에 불러올 수 있게
        requests.post(url, data={'content': '\n'.join(lines)[:1900]},
                      files={'file': ('scan.json', f, 'application/json')}, timeout=30)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tickers', help='종목 목록 파일(한 줄에 하나)')
    ap.add_argument('--out', default='scan.json')
    ap.add_argument('--bars', help='종목별 봉을 저장할 폴더(전문가 탭용)')
    a = ap.parse_args()
    if a.tickers:
        names = {l.strip().upper(): '' for l in open(a.tickers, encoding='utf-8') if l.strip()}
        uni = '내 종목 목록'
        scan_set = set(names)
    else:
        ndx, spx = nasdaq100(), sp500()
        names = {**spx, **ndx}
        if not names:
            sys.exit('--tickers 로 종목 목록 파일을 주세요.')
        uni = '나스닥 100 · S&P 500' if spx else '나스닥 100'
        scan_set = set(names)
    allnames = dict(names)
    if a.bars:   # 전문가 탭에서 볼 ETF, 한국 큰 종목, tickers.txt 종목도 같이 받아요
        try:
            from r5_prices import ETF, KR
            for k, v in {**ETF, **KR}.items():
                allnames.setdefault(k, v)
        except Exception as e:
            print('ETF 목록 못 읽음', e, file=sys.stderr)
        for k in extra_list():
            allnames.setdefault(k, '')
    allnames.setdefault('SPY', 'S&P 500')
    data = load(list(allnames))
    res = scan(data, allnames, uni, only=scan_set)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, separators=(',', ':'))
    print(f"{res['asof']} 기준 {res['count']}종목 중 {len(res['hits'])}개 → {a.out}")
    for h in res['hits']:
        print(' ', h['t'], ', '.join(PRESETS[k]['name'] for k in h['hit']), h.get('stage'))
    if a.bars:
        print('봉 파일', save_bars(data, allnames, a.bars), '개 →', a.bars)
    discord(res, a.out)
