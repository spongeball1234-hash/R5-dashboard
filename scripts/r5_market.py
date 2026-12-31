# -*- coding: utf-8 -*-
"""R5 대시보드 '시장' 탭 계산기
VIX·VXN·3개월 VIX, S&P 500 고점 대비, CNN 공포탐욕지수, 지수 선물과 현물,
금리·환율·원자재, 큰 종목 히트맵, QQQ 옵션(풋콜 비율·변동성·예상 폭·맥스페인·감마 구간),
나스닥 100 많이 오르고 내린 종목을 market.json 으로 저장해요.
한 부분이 실패해도 나머지는 저장해요. 실패한 부분은 null 이라 대시보드가 원래 값을 그대로 보여 줘요.

설치:  pip install yfinance pandas numpy requests
실행:  python r5_market.py --out data/market.json
"""
import argparse, json, math, sys, os, datetime as dt
import numpy as np, pandas as pd

FUT = [('나스닥 100 선물', 'NQ=F'), ('S&P 500 선물', 'ES=F')]
SPOT = [('QQQ', 'QQQ', '$'), ('SPY', 'SPY', '$'), ('다우', '^DJI', ''), ('SOXX', 'SOXX', '$'),
        ('S&P 500', '^GSPC', ''), ('나스닥', '^IXIC', ''), ('나스닥 100', '^NDX', ''), ('러셀 2000', '^RUT', ''),
        ('코스피', '^KS11', ''), ('코스닥', '^KQ11', '')]
TILES = [('미 10년물 금리', '^TNX'), ('원·달러', 'KRW=X'), ('WTI 유가', 'CL=F'), ('금', 'GC=F'), ('비트코인', 'BTC-USD')]
HEAT = [('NVDA', '엔비디아'), ('MSFT', '마이크로소프트'), ('AAPL', '애플'), ('AMZN', '아마존'), ('GOOGL', '알파벳'),
        ('META', '메타'), ('TSLA', '테슬라'), ('NFLX', '넷플릭스'), ('AMD', 'AMD')]
VOL = ['^VIX', '^VXN', '^VIX3M']

def log(*a):
    print(*a, file=sys.stderr, flush=True)

def rn(x, n=2):
    try:
        x = float(x)
    except Exception:
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, n)

def load(tickers, period='1y'):
    import yfinance as yf
    out = {}
    try:
        df = yf.download(tickers, period=period, interval='1d', auto_adjust=True,
                         group_by='ticker', progress=False, threads=True)
        for t in tickers:
            try:
                s = (df[t] if len(tickers) > 1 else df)['Close'].dropna()
                if len(s) >= 2:
                    out[t] = s
            except Exception:
                pass
    except Exception as e:
        log('batch fail', e)
    for t in [t for t in tickers if t not in out]:
        try:
            s = yf.download(t, period=period, interval='1d', auto_adjust=True, progress=False,
                            threads=False, multi_level_index=False)['Close'].dropna()
            if len(s) >= 2:
                out[t] = s
        except Exception as e:
            log('one fail', t, e)
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from r5_fresh import freshen
        freshen(out)
    except Exception as e:
        log('freshen fail', e)
    return out

def last2(s):
    """마지막 값, 그 전날 종가, 날짜"""
    s = s.dropna()
    return float(s.iloc[-1]), float(s.iloc[-2]), s.index[-1].strftime('%Y-%m-%d')

def live(t):
    """선물처럼 밤에도 거래되는 것: 지금 값과 전날 정산가
    2026-12 말부터 야후가 선물의 previousClose 와 짧은 기간 봉을 안 줘서,
    한 달 일봉의 마지막 두 개(오늘 세션, 전날 정산)를 함께 써요."""
    import yfinance as yf
    tk = yf.Ticker(t)
    lp = pc = None
    try:
        fi = tk.fast_info
        lp = float(fi['lastPrice'])
        v = fi['previousClose']
        pc = float(v) if v is not None else None
    except Exception as e:
        log('fast_info fail', t, e)
    if not (pc and pc > 0) or not (lp and lp > 0):
        try:
            s = tk.history(period='1mo', interval='1d')['Close'].dropna()
            if len(s) >= 2:
                if not (lp and lp > 0):
                    lp = float(s.iloc[-1])
                pc = float(s.iloc[-2])
        except Exception as e:
            log('history fail', t, e)
    if lp and pc and lp > 0 and pc > 0 and abs(lp / pc - 1) < 0.2:
        return lp, pc
    log('live fail', t, lp, pc)
    return None

# ---------- 공포탐욕 ----------
def fear_greed():
    import requests
    try:
        r = requests.get('https://production.dataviz.cnn.io/index/fearandgreed/graphdata',
                         headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                                  '(KHTML, like Gecko) Chrome/124.0 Safari/537.36',
                                  'Accept': 'application/json', 'Referer': 'https://edition.cnn.com/'},
                         timeout=20)
        r.raise_for_status()
        f = r.json()['fear_and_greed']
        ok = lambda v: rn(v, 1) if v is not None and 0 <= float(v) <= 100 else None
        sc = ok(f.get('score'))
        if sc is None:
            return None
        ts = str(f.get('timestamp') or '')[:10]
        return dict(score=sc, prev=ok(f.get('previous_close')), week=ok(f.get('previous_1_week')),
                    month=ok(f.get('previous_1_month')), year=ok(f.get('previous_1_year')), date=ts)
    except Exception as e:
        log('fear&greed fail', e)
        return None

# ---------- 옵션 ----------
def bs_gamma(S, K, T, iv):
    if T <= 0 or iv <= 0 or S <= 0 or K <= 0:
        return 0.0
    d1 = (math.log(S / K) + 0.5 * iv * iv * T) / (iv * math.sqrt(T))
    return math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) / (S * iv * math.sqrt(T))

def mid(row):
    b, a, l = row.get('bid', 0) or 0, row.get('ask', 0) or 0, row.get('lastPrice', 0) or 0
    return (b + a) / 2 if b > 0 and a > 0 else l

def options(spot):
    import yfinance as yf
    tk = yf.Ticker('QQQ')
    exps = list(tk.options or [])
    if not exps or not spot:
        return None
    today = dt.date.today()
    ed = [(e, dt.date.fromisoformat(e)) for e in exps]
    ed = [(e, d) for e, d in ed if d >= today]
    near = [(e, d) for e, d in ed if (d - today).days <= 45]
    if not near:
        return None
    chains = {}
    for e, d in near:
        try:
            ch = tk.option_chain(e)
            chains[e] = (d, ch.calls.copy(), ch.puts.copy())
        except Exception as ex:
            log('chain fail', e, ex)
    if not chains:
        return None
    # 풋콜 비율(거래량)
    cv = sum(float(c['volume'].fillna(0).sum()) for _, c, _ in chains.values())
    pv = sum(float(p['volume'].fillna(0).sum()) for _, _, p in chains.values())
    pcr = rn(pv / cv, 2) if cv > 0 else None
    # 이번 주 금요일(없으면 가장 가까운) 만기
    fri = [(e, d) for e, d in chains_sorted(chains) if d.weekday() == 4]
    we, wd = fri[0] if fri else chains_sorted(chains)[0]
    _, wc, wp = chains[we]
    k_atm = min(wc['strike'], key=lambda k: abs(k - spot)) if len(wc) else None
    em = None
    if k_atm is not None:
        c = wc[wc['strike'] == k_atm]
        p = wp[wp['strike'] == k_atm]
        if len(c) and len(p):
            st = mid(c.iloc[0]) + mid(p.iloc[0])
            if st > 0:
                em = rn(st / spot * 100, 1)
    # 맥스페인(그 만기)
    mp = None
    ks = sorted(set(wc['strike']).union(set(wp['strike'])))
    ks = [k for k in ks if spot * .8 <= k <= spot * 1.2]
    if ks:
        coi = dict(zip(wc['strike'], wc['openInterest'].fillna(0)))
        poi = dict(zip(wp['strike'], wp['openInterest'].fillna(0)))
        pain = lambda s: sum(coi.get(k, 0) * max(0, s - k) + poi.get(k, 0) * max(0, k - s) for k in ks)
        mp = rn(min(ks, key=pain), 1)
    # 30일쯤 만기의 가운데 내재변동성
    e30 = min(chains, key=lambda e: abs((chains[e][0] - today).days - 30))
    _, c30, p30 = chains[e30]
    iv = None
    if len(c30) and len(p30):
        k = min(c30['strike'], key=lambda k: abs(k - spot))
        vals = [float(x) for x in list(c30[c30['strike'] == k]['impliedVolatility']) +
                list(p30[p30['strike'] == k]['impliedVolatility']) if x and 0.05 < float(x) < 1.5]
        if vals:
            iv = rn(sum(vals) / len(vals) * 100, 1)
    # 콜벽·풋벽: 2주 안 만기의 미결제약정 합, 지금 가격 ±8% 안에서
    wk = [v for v in chains.values() if (v[0] - today).days <= 14] or list(chains.values())
    allc = pd.concat([c for _, c, _ in wk])
    allp = pd.concat([p for _, _, p in wk])
    co = allc.groupby('strike')['openInterest'].sum()
    po = allp.groupby('strike')['openInterest'].sum()
    co = co[(co.index >= spot) & (co.index <= spot * 1.08)]
    po = po[(po.index <= spot) & (po.index >= spot * .92)]
    cw = rn(co.idxmax(), 1) if len(co) and co.max() > 0 else None
    pw = rn(po.idxmax(), 1) if len(po) and po.max() > 0 else None
    # 감마 전환선: 딜러 감마 합이 0이 되는 가격
    flip = None
    try:
        base_iv = (iv or 25) / 100
        legs = []
        for e, (d, c, p) in chains.items():
            T = max((d - today).days, 0.5) / 365
            for df_, sg in ((c, 1), (p, -1)):
                for _, r in df_.iterrows():
                    oi = r.get('openInterest') or 0
                    if not oi or math.isnan(oi) or not (spot * .7 <= r['strike'] <= spot * 1.3):
                        continue
                    v = r.get('impliedVolatility') or 0
                    v = v if 0.05 < v < 1.5 else base_iv
                    legs.append((r['strike'], T, v, oi * sg))
        grid = np.linspace(spot * .88, spot * 1.12, 97)
        gex = [sum(sg * bs_gamma(S, K, T, v) * S * S for K, T, v, sg in legs) for S in grid]
        cross = [(grid[i] + grid[i + 1]) / 2 for i in range(len(grid) - 1) if gex[i] * gex[i + 1] < 0]
        if cross:
            flip = rn(min(cross, key=lambda x: abs(x - spot)), 1)
    except Exception as e:
        log('gamma fail', e)
    return dict(pcr=pcr, iv=iv, em=em, mp=mp, spot=rn(spot, 2), flip=flip, cw=cw, pw=pw,
                exp=we, exp30=e30)

def chains_sorted(chains):
    return sorted(((e, v[0]) for e, v in chains.items()), key=lambda x: x[1])

# ---------- 많이 오르고 내린 종목 ----------
def movers():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from r5_flow import ndx_members
        tick = ndx_members()
    except Exception as e:
        log('members fail', e)
        from r5_flow import NDX_FALLBACK
        tick = list(NDX_FALLBACK)
    data = load(tick, '10d')
    # 모든 종목을 같은 날 기준으로 비교해요(마지막 날이 늦은 종목은 빼요)
    top = max((s.index[-1] for s in data.values() if len(s)), default=None)
    data = {t: s for t, s in data.items() if len(s) and s.index[-1] == top}
    ch = {}
    for t, s in data.items():
        try:
            a, b, _ = last2(s)
            if b > 0:
                ch[t] = (a / b - 1) * 100
        except Exception:
            pass
    if len(ch) < 50:
        return None, ch
    srt = sorted(ch.items(), key=lambda x: x[1])
    import yfinance as yf
    def pick(items):
        # 목록이 오래돼서 다른 상품(ETF 등)으로 바뀐 기호는 건너뛰어요
        got = []
        for t, v in items:
            if len(got) >= 5:
                break
            try:
                inf = yf.Ticker(t).info
                if str(inf.get('quoteType', 'EQUITY')).upper() != 'EQUITY':
                    log('skip not equity', t)
                    continue
                name = str(inf.get('shortName') or t)[:24]
            except Exception:
                name = t
            got.append([name, t, rn(v, 2), reason(t, name)])
        return got
    up = pick([(t, v) for t, v in srt[::-1][:12] if v > 0])
    dn = pick([(t, v) for t, v in srt[:12] if v < 0])
    return dict(adv=sum(1 for v in ch.values() if v > 0), dec=sum(1 for v in ch.values() if v < 0),
                n=len(ch), up=up, dn=dn), ch


# ---------- 이번 주 경제 일정 ----------
KST = dt.timezone(dt.timedelta(hours=9))
WD = '월화수목금토일'
EV_KO = {
 'CPI m/m': '소비자물가(CPI)', 'CPI y/y': '소비자물가(CPI) 1년 전 대비', 'Core CPI m/m': '근원 소비자물가',
 'PPI m/m': '생산자물가(PPI)', 'Core PPI m/m': '근원 생산자물가', 'Retail Sales m/m': '소매판매',
 'Core Retail Sales m/m': '근원 소매판매', 'Non-Farm Employment Change': '비농업 고용', 'Unemployment Rate': '실업률',
 'Average Hourly Earnings m/m': '평균 시간당 임금', 'Federal Funds Rate': '연준 기준금리 결정', 'FOMC Statement': 'FOMC 성명',
 'FOMC Press Conference': '연준 의장 기자회견', 'FOMC Meeting Minutes': 'FOMC 의사록', 'Advance GDP q/q': 'GDP 속보치',
 'Prelim GDP q/q': 'GDP 잠정치', 'Final GDP q/q': 'GDP 확정치', 'Core PCE Price Index m/m': '근원 PCE 물가',
 'ISM Manufacturing PMI': 'ISM 제조업 지수', 'ISM Services PMI': 'ISM 서비스업 지수',
 'Flash Manufacturing PMI': '제조업 PMI 속보치', 'Flash Services PMI': '서비스업 PMI 속보치',
 'Unemployment Claims': '신규 실업수당 청구', 'JOLTS Job Openings': '구인 건수(JOLTS)', 'CB Consumer Confidence': '소비자신뢰지수',
 'Prelim UoM Consumer Sentiment': '미시간대 소비자심리 속보치', 'Revised UoM Consumer Sentiment': '미시간대 소비자심리 확정치',
 'Durable Goods Orders m/m': '내구재 주문', 'Core Durable Goods Orders m/m': '근원 내구재 주문', 'Building Permits': '건축 허가',
 'Housing Starts': '주택 착공', 'Existing Home Sales': '기존 주택 판매', 'New Home Sales': '신규 주택 판매',
 'Empire State Manufacturing Index': '뉴욕 제조업 지수', 'Philly Fed Manufacturing Index': '필라델피아 제조업 지수',
 'ADP Non-Farm Employment Change': 'ADP 민간 고용', 'Main Refinancing Rate': '유럽중앙은행 금리 결정',
 'Official Bank Rate': '영란은행 금리 결정', 'BOJ Policy Rate': '일본은행 금리 결정', 'Cash Rate': '호주 금리 결정',
 'Overnight Rate': '캐나다 금리 결정', 'Trade Balance': '무역수지', 'Industrial Production m/m': '산업생산',
 'Pending Home Sales m/m': '미결 주택 판매', 'Treasury Currency Report': '재무부 환율 보고서',
}
EV_KO.update({
 'Prelim UoM Inflation Expectations': '미시간대 기대인플레이션 속보치',
 'Revised UoM Inflation Expectations': '미시간대 기대인플레이션 확정치',
 'Core PCE Price Index y/y': '근원 PCE 물가 1년 전 대비', 'Personal Spending m/m': '개인소비',
 'Personal Income m/m': '개인소득', 'Final GDP Price Index q/q': 'GDP 물가 확정치',
 '1-Year Loan Prime Rate': '중국 대출우대금리(LPR) 1년',
})
RATE = {'Federal Funds Rate', 'Main Refinancing Rate', 'Official Bank Rate', 'BOJ Policy Rate', 'Cash Rate',
        'Overnight Rate', '1-Year Loan Prime Rate'}
CTRY = {'USD': '미국', 'EUR': '유럽', 'GBP': '영국', 'JPY': '일본', 'CNY': '중국', 'CAD': '캐나다', 'AUD': '호주'}

def calendar():
    import requests
    try:
        r = requests.get('https://nfs.faireconomy.media/ff_calendar_thisweek.json',
                         headers={'User-Agent': 'Mozilla/5.0'}, timeout=20)
        r.raise_for_status()
        ev = r.json()
    except Exception as e:
        log('calendar fail', e)
        return None
    rows = []
    for e in ev:
        c, imp, ti = e.get('country'), e.get('impact'), str(e.get('title') or '')
        rate = ti in RATE or ti.startswith('FOMC')
        if not ((c == 'USD' and imp in ('High', 'Medium')) or (rate and c in CTRY)):
            continue
        try:
            t = dt.datetime.fromisoformat(str(e['date'])).astimezone(KST)
        except Exception:
            continue
        name = EV_KO.get(ti)
        if not name:
            if c != 'USD' or imp != 'High':
                continue
            name = ti
        if c != 'USD' and not name.startswith(('유럽', '영란', '일본', '호주', '캐나다', '중국')):
            name = CTRY.get(c, c) + ' ' + name
        elif c == 'USD' and not name.startswith(('연준', 'FOMC', '재무부')):
            name = '미국 ' + name
        sub = ' · '.join(x for x in [('예상 ' + str(e['forecast'])) if e.get('forecast') else '',
                                     ('이전 ' + str(e['previous'])) if e.get('previous') else ''] if x)
        rows.append([t.strftime('%Y-%m-%d'), f'{t.day}일({WD[t.weekday()]})', t.strftime('%H:%M'), name, sub,
                     '금리' if rate else '경제', 1 if imp == 'High' else 0])
    rows.sort(key=lambda x: (x[0], x[2]))
    # 같은 시각에 같은 이름이 겹치면 하나만
    seen, out = set(), []
    for x in rows:
        k = (x[0], x[2], x[3])
        if k not in seen:
            seen.add(k); out.append(x)
    return out

# ---------- 실적 일정 ----------
BIG = [('NVDA', '엔비디아'), ('AAPL', '애플'), ('MSFT', '마이크로소프트'), ('AMZN', '아마존'), ('GOOGL', '알파벳'),
       ('META', '메타'), ('AVGO', '브로드컴'), ('TSLA', '테슬라'), ('COST', '코스트코'), ('NFLX', '넷플릭스'),
       ('AMD', 'AMD'), ('MU', '마이크론'), ('ORCL', '오라클'), ('ADBE', '어도비')]

def earnings():
    import yfinance as yf
    px = load([t for t, _ in BIG], '6mo')
    now = pd.Timestamp.now(tz='America/New_York')
    up, done = [], []
    for t, n in BIG:
        try:
            df = yf.Ticker(t).get_earnings_dates(limit=8)
        except Exception as e:
            log('earn fail', t, e)
            continue
        if df is None or not len(df):
            continue
        df = df.sort_index()
        fut = df[df.index >= now - pd.Timedelta(hours=12)]
        fut = fut[fut['Reported EPS'].isna()] if 'Reported EPS' in fut else fut
        if len(fut):
            d = fut.index[0]
            h = d.tz_convert('America/New_York').hour
            est = fut.iloc[0].get('EPS Estimate')
            up.append([d.strftime('%Y-%m-%d'), 'bmo' if h < 12 else ('amc' if h >= 15 else None), n, t,
                       rn(est, 2) if est is not None and not pd.isna(est) else None, ''])
        past = df[(df.index < now) & df['Reported EPS'].notna()] if 'Reported EPS' in df else df.iloc[0:0]
        if len(past):
            d = past.index[-1]
            if (now - d).days <= 45:
                sp = past.iloc[-1].get('Surprise(%)')
                sp = None if sp is None or pd.isna(sp) else float(sp)
                res = 'inline' if sp is None or abs(sp) < 2 else ('beat' if sp > 0 else 'miss')
                mv = None
                s = px.get(t)
                if s is not None:
                    s = s.copy(); s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
                    day = pd.Timestamp(d.tz_convert('America/New_York').date())
                    h = d.tz_convert('America/New_York').hour
                    try:
                        if h < 12:   # 개장 전: 전날 종가 → 그날 종가
                            i = s.index.searchsorted(day)
                            if 0 < i < len(s): mv = (s.iloc[i] / s.iloc[i - 1] - 1) * 100
                        else:        # 마감 뒤: 그날 종가 → 다음 날 종가
                            i = s.index.searchsorted(day, side='right')
                            if 0 < i < len(s): mv = (s.iloc[i] / s.iloc[i - 1] - 1) * 100
                    except Exception:
                        pass
                done.append((d, [n, t, res, rn(mv, 1)]))
    up.sort(key=lambda x: x[0])
    done = [x[1] for x in sorted(done, key=lambda x: x[0], reverse=True)]
    if not up and not done:
        return None
    return dict(up=up[:8], done=done[:4])

# ---------- 뉴스 ----------
NEWS_Q = [('미국', '뉴욕증시'), ('반도체', '반도체 주가'), ('금리', '연준 금리'), ('한국', '코스피'), ('빅테크', '나스닥 빅테크')]

def news():
    import requests, xml.etree.ElementTree as ET, urllib.parse, email.utils
    out, seen = [], set()
    now = dt.datetime.now(dt.timezone.utc)
    for cat, q in NEWS_Q:
        try:
            u = 'https://news.google.com/rss/search?q=' + urllib.parse.quote(q + ' when:1d') + '&hl=ko&gl=KR&ceid=KR:ko'
            r = requests.get(u, headers={'User-Agent': 'Mozilla/5.0'}, timeout=20)
            r.raise_for_status()
            items = ET.fromstring(r.content).findall('./channel/item')
        except Exception as e:
            log('news fail', q, e)
            continue
        got = 0
        for it in items:
            title = (it.findtext('title') or '').strip()
            src = (it.findtext('source') or '').strip()
            if src and title.endswith(' - ' + src):
                title = title[: -len(' - ' + src)]
            key = title[:18]
            if not title or key in seen:
                continue
            try:
                t = email.utils.parsedate_to_datetime(it.findtext('pubDate'))
            except Exception:
                continue
            if (now - t).total_seconds() > 36 * 3600:
                continue
            seen.add(key)
            k = t.astimezone(KST)
            out.append([cat, title[:70], '', f'{src[:20]} · {k.day}일 {k.hour}시'.strip(' ·')])
            got += 1
            if got >= (2 if cat in ('미국', '반도체') else 1):
                break
    return out or None

def reason(t, name=''):
    """그 종목 이름이나 티커가 제목에 들어간 최근 3일 안 기사 제목. 없으면 빈칸."""
    import yfinance as yf, re
    try:
        items = yf.Ticker(t).news or []
    except Exception:
        return ''
    words = {t.lower()}
    w0 = re.split(r'[ ,.]', str(name).strip())[0].lower()
    if len(w0) >= 3 and w0 not in ('the', 'inc', 'first', 'american', 'united', 'global'):
        words.add(w0)
    now = dt.datetime.now(dt.timezone.utc)
    for it in items[:12]:
        c = it.get('content') or it
        ti = str(c.get('title') or '').strip()
        ts = c.get('pubDate') or c.get('providerPublishTime')
        try:
            when = dt.datetime.fromtimestamp(ts, dt.timezone.utc) if isinstance(ts, (int, float)) else \
                dt.datetime.fromisoformat(str(ts).replace('Z', '+00:00'))
        except Exception:
            when = None
        if not ti or (when is not None and (now - when).days > 3):
            continue
        low = ti.lower()
        if not any(re.search(r'(?<![a-z])' + re.escape(w) + r'(?![a-z])', low) for w in words):
            continue
        if re.search(r'what you should know|stock moves -?\d|in a year|over the last month', low):
            continue
        return ti[:90]
    return ''

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='market.json')
    a = ap.parse_args()
    out = dict(kind='r5-market', v=1, made=dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M'))
    tick = [t for _, t, _ in SPOT] + [t for _, t in TILES] + [t for t, _ in HEAT] + VOL
    D = load(tick, '1y')
    log('loaded', len(D), 'of', len(tick), 'missing', [t for t in tick if t not in D])
    asof = None
    if '^GSPC' in D:
        asof = D['^GSPC'].index[-1].strftime('%Y-%m-%d')
    out['asof'] = asof

    # 변동성
    try:
        v, pv, vd = last2(D['^VIX'])
        vol = dict(v=rn(v), c=rn(v - pv), p=rn((v / pv - 1) * 100), date=vd)
        if '^VXN' in D:
            s = D['^VXN']
            vol['vxn'] = rn(s.iloc[-1], 1)
            lo, hi = float(s.tail(252).min()), float(s.tail(252).max())
            vol['vxnRank'] = rn((s.iloc[-1] - lo) / (hi - lo) * 100, 0) if hi > lo else None
        if '^VIX3M' in D:
            vol['ratio'] = rn(v / float(D['^VIX3M'].iloc[-1]), 2)
        if '^GSPC' in D:
            s = D['^GSPC']
            vol['dd'] = rn((s.iloc[-1] / s.tail(252).max() - 1) * 100, 1)
        out['vol'] = vol
    except Exception as e:
        log('vol fail', e)
        out['vol'] = None

    out['fg'] = fear_greed()

    # 지수
    fut = []
    for n, t in FUT:
        x = live(t)
        if x:
            fut.append([n, rn(x[0], 2), rn((x[0] / x[1] - 1) * 100, 2)])
    out['fut'] = fut or None
    ix = []
    for n, t, cur in SPOT:
        if t in D:
            a_, b_, d_ = last2(D[t])
            ix.append([n, rn(a_, 2), rn((a_ / b_ - 1) * 100, 2), cur, d_])
    out['ix'] = ix or None

    # 금리·환율·원자재
    tl = []
    for n, t in TILES:
        if t not in D:
            continue
        a_, b_, d_ = last2(D[t])
        if t == '^TNX':
            if a_ > 20:
                a_, b_ = a_ / 10, b_ / 10
            tl.append([n, rn(a_, 2), rn(a_ - b_, 2), 'bp', d_])
        else:
            tl.append([n, rn(a_, 2), rn((a_ / b_ - 1) * 100, 2), 'pct', d_])
    out['tl'] = tl or None

    # 히트맵
    rows = []
    for t, n in HEAT:
        if t in D:
            a_, b_, _ = last2(D[t])
            rows.append([t, n, rn((a_ / b_ - 1) * 100, 2)])
        else:
            rows.append([t, n, None])
    ndx = None
    if '^NDX' in D:
        a_, b_, _ = last2(D['^NDX'])
        ndx = rn((a_ / b_ - 1) * 100, 2)
    out['hm'] = dict(rows=rows, ndx=ndx) if any(r[2] is not None for r in rows) else None

    # 옵션
    try:
        spot = float(D['QQQ'].iloc[-1]) if 'QQQ' in D else None
        out['opt'] = options(spot)
    except Exception as e:
        log('options fail', e)
        out['opt'] = None

    # 많이 오르고 내린 종목
    try:
        out['mv'], _ = movers()
    except Exception as e:
        log('movers fail', e)
        out['mv'] = None

    for k, f in (('cal', calendar), ('ea', earnings), ('news', news)):
        try:
            out[k] = f()
        except Exception as e:
            log(k, 'fail', e)
            out[k] = None

    # 이번 주 큰 종목 실적도 일정에 넣어요(한국 날짜로)
    try:
        if out.get('ea'):
            today = dt.datetime.now(KST).date()
            end = today + dt.timedelta(days=7)
            add = []
            for iso, tm, n, t, eps, _ in out['ea']['up']:
                d = dt.date.fromisoformat(iso)
                if tm == 'amc':
                    d, when, sub = d + dt.timedelta(days=1), '새벽', f'미국 {d.day}일 장 마감 뒤'
                elif tm == 'bmo':
                    when, sub = '밤', '미국 장 시작 전'
                else:
                    when, sub = '-', '시각 미정'
                if today <= d <= end:
                    add.append([d.isoformat(), f'{d.day}일({WD[d.weekday()]})', when, f'{n} 실적', sub, '실적', 1])
            if add:
                out['cal'] = sorted((out.get('cal') or []) + add, key=lambda x: (x[0], x[2]))
    except Exception as e:
        log('cal earnings fail', e)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, separators=(',', ':'))
    log('saved', a.out, {k: (v is not None) for k, v in out.items()})
    if not out['ix']:
        sys.exit(1)

if __name__ == '__main__':
    main()
