# -*- coding: utf-8 -*-
"""R5 대시보드 검색기
나스닥 100(또는 내 종목 목록)을 훑어서 조건에 맞는 종목을 scan.json 으로 저장해요.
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
    st2_vol=1.5,          # 2단계: 돌파 주 거래량이 10주 평균의 1.5배 이상
    gc_days=5,            # 골든크로스: 최근 5거래일 안
    spark_days=160,       # 카드 차트에 넣을 일수
)
PRESETS = {
    'base200': {'name': '횡보 후 200일선 돌파',
                'desc': '30주선 근처에서 12주 넘게 옆으로 가다가, 최근 3거래일 안에 200일선을 위로 뚫은 종목'},
    'stage2':  {'name': '2단계 진입',
                'desc': '주봉이 30주선을 위로 넘고, 30주선이 고개를 들고, 거래량이 1.5배 넘게 붙은 종목'},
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

def load(tickers):
    import yfinance as yf
    df = yf.download(tickers, period='2y', interval='1d', auto_adjust=True,
                     group_by='ticker', progress=False, threads=True)
    out = {}
    def take(t, d):
        try:
            d = d.dropna(subset=['Close'])
            if len(d) > 260:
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

def check(d):
    c, v = d['Close'], d['Volume']
    s50, s150, s200 = c.rolling(50).mean(), c.rolling(150).mean(), c.rolling(200).mean()
    vol50 = v.rolling(50).mean()
    w = d.resample('W-FRI').agg({'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'}).dropna()
    w30 = w['Close'].rolling(30).mean()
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

    # 2) 2단계 진입 (주봉)
    if len(w) > 45:
        for j in (1, 2):
            wc, wp = w['Close'].iloc[-j], w['Close'].iloc[-j-1]
            m, mp = w30.iloc[-j], w30.iloc[-j-1]
            up = w30.iloc[-j] >= w30.iloc[-j-4]
            vx = w['Volume'].iloc[-j] / w['Volume'].iloc[-j-10:-j].mean()
            top = w['Close'].iloc[-j-12:-j].max()
            if wc > m and wp <= mp and up and vx >= P['st2_vol'] and wc > top:
                hits.append('stage2'); info.update(st2_week=str(w.index[-j].date()), st2_vol=r(vx, 1))
                break

    # 3) 골든크로스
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

def scan(data, names, universe):
    hits = []
    for t, d in data.items():
        try:
            h = check(d)
        except Exception as e:
            print(t, '건너뜀:', e, file=sys.stderr); continue
        if h:
            hits.append(dict(t=t, name=names.get(t, ''), **h))
    hits.sort(key=lambda h: (-len(h['hit']), h['t']))
    last = max((str(d.index[-1].date()) for d in data.values()), default='')
    return dict(v=1, asof=last, made=dt.datetime.now().strftime('%Y-%m-%d %H:%M'),
                universe=universe, count=len(data), presets=PRESETS, params=P, hits=hits)

def discord(res, path):
    url = os.environ.get('DISCORD_WEBHOOK_URL')
    if not url:
        return
    import requests
    lines = [f"검색기 {res['asof']} · {res['universe']} {res['count']}종목 중 {len(res['hits'])}개"]
    for h in res['hits'][:15]:
        lines.append(f"{h['t']} {', '.join(PRESETS[k]['name'] for k in h['hit'])} · 200일선 대비 {h['over200']:+}%")
    with open(path, 'rb') as f:   # scan.json 을 같이 붙여서, 휴대폰에서 받아 대시보드에 불러올 수 있게
        requests.post(url, data={'content': '\n'.join(lines)[:1900]},
                      files={'file': ('scan.json', f, 'application/json')}, timeout=30)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tickers', help='종목 목록 파일(한 줄에 하나)')
    ap.add_argument('--out', default='scan.json')
    a = ap.parse_args()
    if a.tickers:
        names = {l.strip().upper(): '' for l in open(a.tickers, encoding='utf-8') if l.strip()}
        uni = '내 종목 목록'
    else:
        names, uni = nasdaq100(), '나스닥 100'
        if not names:
            sys.exit('--tickers 로 종목 목록 파일을 주세요.')
    res = scan(load(list(names)), names, uni)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, separators=(',', ':'))
    print(f"{res['asof']} 기준 {res['count']}종목 중 {len(res['hits'])}개 → {a.out}")
    for h in res['hits']:
        print(' ', h['t'], ', '.join(PRESETS[k]['name'] for k in h['hit']))
    discord(res, a.out)
