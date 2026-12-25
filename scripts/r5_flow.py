# -*- coding: utf-8 -*-
"""R5 대시보드 '흐름' 탭 계산기
1) 매크로: 나스닥 100과 미 10년물 금리·달러 지수·금·유가를 겹쳐 볼 주봉 자료,
   지금(최근 4주)과 비슷했던 과거에 나스닥 100이 1·4·12주 뒤 어땠는지 기록, 상관관계.
2) 섹터: S&P 500 11개 섹터 ETF와 세부 업종 ETF 32개의 오늘·1주·1달 수익률, S&P 500 대비 강도, 순환 위치,
   섹터별 1년 차트(50·200일선, 52주 신고가 날, 52주·사상 최고가와의 거리). 종가는 배당을 반영한 값이에요.
3) 시장 폭: 나스닥 100 종목 중 200일선·50일선 위 비율, 52주 신고가·신저가 수.
4) 물가: CPI·근원 CPI·PCE·근원 PCE의 전년 대비 상승률, 최근 7달 흐름, 쉬운 한 줄 풀이, 다음 발표일(FRED).
5) 가격대 보드: QQQ·TQQQ의 52주 최고가, 직전 고점·저점, 50·200일선으로 고른 지지·저항.
결과를 flow.json 으로 저장해요. 대시보드 '흐름' 탭의 [결과 불러오기]에서 이 파일을 고르면
흐름 탭과 함께 시장 탭의 '시장 폭', 계산기 탭의 '가격대 보드'도 바뀌어요.

설치:  pip install yfinance pandas numpy lxml
실행:  python r5_flow.py
"""
import argparse, json, math, sys, datetime as dt
import numpy as np, pandas as pd

# ---------- 기준 숫자 (여기만 바꾸면 돼요) ----------
P = dict(
    look=4,            # '지금 상황'을 볼 기간(주)
    ahead=[1, 4, 12],  # 몇 주 뒤 나스닥 100을 볼지
    gap=8,             # 비슷한 때가 이 주 수보다 가까이 붙어 있으면 한 번으로 셈
    corr_weeks=156,    # 같이 움직임(상관)을 볼 기간: 3년
    hist_from='2006-01-01',
    chart_days=260,    # 섹터 차트에 보일 날 수(약 1년)
    # 상승/하락으로 볼 최근 4주 변화 크기. 이보다 작으면 '보합'
    th=dict(rate=0.15, usd=1.0, gold=2.0, oil=5.0),
)
MACRO = [('ndx', '^NDX', '나스닥 100'), ('rate', '^TNX', '미 10년물 금리'),
         ('usd', 'DX-Y.NYB', '달러 지수'), ('gold', 'GC=F', '금'), ('oil', 'CL=F', 'WTI 유가')]
SECTORS = [('XLK', '기술'), ('XLC', '통신서비스'), ('XLY', '경기소비재'), ('XLF', '금융'),
           ('XLI', '산업재'), ('XLV', '헬스케어'), ('XLP', '필수소비재'), ('XLE', '에너지'),
           ('XLB', '소재'), ('XLU', '유틸리티'), ('XLRE', '부동산')]
BENCH = 'SPY'
# 세부 업종: (ETF, 이름, 속한 섹터). 섹터 하나에 딱 맞지 않는 것은 'TH'(테마)
SUBS = [('SOXX', '반도체', 'XLK'), ('SMH', '반도체', 'XLK'), ('IGV', '소프트웨어', 'XLK'), ('CIBR', '사이버보안', 'XLK'),
        ('FDN', '인터넷', 'XLC'), ('IYZ', '통신사', 'XLC'),
        ('XRT', '소매', 'XLY'), ('ITB', '주택건설', 'XLY'), ('XHB', '주택건설', 'XLY'),
        ('KRE', '지역은행', 'XLF'), ('KBE', '은행', 'XLF'), ('KIE', '보험', 'XLF'),
        ('ITA', '항공·방산', 'XLI'), ('IYT', '운송', 'XLI'), ('JETS', '항공사', 'XLI'), ('PAVE', '인프라', 'XLI'),
        ('XBI', '바이오', 'XLV'), ('IBB', '바이오', 'XLV'), ('IHI', '의료기기', 'XLV'), ('IHF', '의료서비스', 'XLV'),
        ('PPH', '제약', 'XLV'),
        ('XOP', '석유·가스 개발', 'XLE'), ('OIH', '유전 서비스', 'XLE'), ('AMLP', '송유관', 'XLE'),
        ('GDX', '금광', 'XLB'), ('SIL', '은광', 'XLB'), ('COPX', '구리', 'XLB'), ('XME', '금속·광산', 'XLB'),
        ('URA', '우라늄', 'TH'), ('NLR', '원전', 'TH'), ('GRID', '전력망', 'TH'), ('TAN', '태양광', 'TH')]

def load(tickers, period):
    import yfinance as yf
    df = yf.download(tickers, period=period, interval='1d', auto_adjust=True,
                     group_by='ticker', progress=False, threads=True)
    out = {}
    for t in tickers:
        try:
            s = (df[t] if len(tickers) > 1 else df)['Close'].dropna()
            if len(s) > 60:
                out[t] = s
        except Exception:
            pass
    # 한꺼번에 받다가 빠진 종목은 하나씩 다시 받아요
    for t in [t for t in tickers if t not in out]:
        try:
            s = yf.download(t, period=period, interval='1d', auto_adjust=True, progress=False,
                            threads=False, multi_level_index=False)['Close'].dropna()
            if len(s) > 60:
                out[t] = s
        except Exception:
            pass
    try:
        import os, sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from r5_fresh import freshen
        freshen(out)
    except Exception as e:
        print('freshen fail', e, flush=True)
    return out

def r(x, n=2):
    if x is None: return None
    x = float(x)
    return None if math.isnan(x) or math.isinf(x) else round(x, n)

def chg(k, s, n):
    """n주 변화: 금리는 %p 차이, 나머지는 % 변화"""
    return s - s.shift(n) if k == 'rate' else (s / s.shift(n) - 1) * 100

def state(k, v):
    t = P['th'][k]
    return None if pd.isna(v) else ('up' if v >= t else 'down' if v <= -t else 'flat')

def episodes(idx):
    """붙어 있는 주들을 한 번으로 묶은 횟수"""
    n, last = 0, None
    for d in idx:
        if last is None or (d - last).days > P['gap'] * 7:
            n += 1
        last = d
    return n

def stats(fw, mask):
    out = {}
    for h in P['ahead']:
        v = fw[h][mask].dropna()
        out[str(h)] = dict(avg=r(v.mean()), med=r(v.median()), up=r((v > 0).mean() * 100, 0) if len(v) else None,
                           n=int(len(v)), ep=episodes(v.index))
    return out

def macro(data):
    w = pd.DataFrame({k: data[t].resample('W-FRI').last() for k, t, _ in MACRO if t in data}).dropna()
    w = w[w.index >= P['hist_from']]
    keys = [k for k, _, _ in MACRO if k != 'ndx' and k in w]
    look = P['look']
    ch = {k: chg(k, w[k], look) for k in keys}
    st = pd.DataFrame({k: ch[k].map(lambda v, k=k: state(k, v)) for k in keys})
    fw = {h: (w['ndx'].shift(-h) / w['ndx'] - 1) * 100 for h in P['ahead']}
    now = st.iloc[-1]
    past = st.index[:-max(P['ahead'])]          # 앞날이 다 나온 주만
    base = pd.Series(True, index=st.index).loc[past]
    all_same = (st.loc[past] == now).all(axis=1)
    res = dict(
        now={k: dict(v=r(ch[k].iloc[-1]), st=now[k]) for k in keys},
        all=dict(match=stats(fw, all_same.reindex(st.index, fill_value=False)),
                 base=stats(fw, base.reindex(st.index, fill_value=False))),
        each={k: stats(fw, (st[k] == now[k]).reindex(st.index, fill_value=False) & st.index.isin(past)) for k in keys},
    )
    # 같이 움직임: 최근 3년 주간 변화끼리 상관 / 앞서 움직임: 이 요인의 4주 변화와 나스닥 '다음' 4주 수익률 상관
    wr = pd.DataFrame({k: chg(k, w[k], 1) if k != 'ndx' else (w[k].pct_change() * 100) for k in ['ndx'] + keys})
    recent = wr.iloc[-P['corr_weeks']:]
    lead = {}
    for k in keys:
        lead[k] = r(pd.concat([ch[k], fw[4]], axis=1).dropna().corr().iloc[0, 1])
    res['corr'] = {k: dict(same=r(recent['ndx'].corr(recent[k])), lead=lead[k]) for k in keys}
    # 겹쳐 보기용 주봉 (최근 10년)
    ov = w.iloc[-521:]
    res['dates'] = [d.strftime('%Y-%m-%d') for d in ov.index]
    res['series'] = {k: [r(v, 4) for v in ov[k].tolist()] for k in ['ndx'] + keys}
    res['last'] = {k: r(w[k].iloc[-1], 2) for k in ['ndx'] + keys}
    return res

def ret(x, n):
    return (x.iloc[-1] / x.iloc[-1 - n] - 1) * 100

def sector(data):
    b = data[BENCH]
    rows = []
    for t, name in SECTORS:
        if t not in data: continue
        s = data[t].reindex(b.index).ffill()
        rs = (s / b).resample('W-FRI').last().dropna()
        ratio = 100 * rs / rs.rolling(13).mean()
        mom = 100 * ratio / ratio.shift(4)
        tail = [[r(x, 2), r(y, 2)] for x, y in zip(ratio.iloc[-5:], mom.iloc[-5:])]
        x, y = ratio.iloc[-1], mom.iloc[-1]
        q = 'lead' if x >= 100 and y >= 100 else 'weak' if x >= 100 else 'lag' if y < 100 else 'impr'
        row = dict(t=t, name=name, d1=r(ret(s, 1)), w1=r(ret(s, 5)), m1=r(ret(s, 21)),
                   rel=r(ret(s, 21) - ret(b, 21)), x=r(x), y=r(y), q=q, tail=tail)
        row.update(chart(data[t], b.index[-P['chart_days']:]))
        rows.append(row)
    n = P['chart_days']
    return dict(subs=industries(data, b), bench=dict(t=BENCH, d1=r(ret(b, 1)), w1=r(ret(b, 5)), m1=r(ret(b, 21))),
                dates=[d.strftime('%Y-%m-%d') for d in b.index[-n:]], rows=rows)

def industries(data, b):
    """세부 업종 ETF: 섹터와 같은 수익률·강도·차트 자료. 못 받은 종목은 빼고,
    S&P 500보다 하루라도 늦은 종목은 수익률을 비워 둬요(다른 날 숫자가 섞이지 않게)."""
    rows = []
    for t, name, parent in SUBS:
        if t not in data: continue
        try:
            s = data[t].reindex(b.index).ffill()
            ok = data[t].index[-1] >= b.index[-1]
            row = dict(t=t, name=name, p=parent, d1=r(ret(s, 1)) if ok else None, w1=r(ret(s, 5)) if ok else None,
                       m1=r(ret(s, 21)) if ok else None, rel=r(ret(s, 21) - ret(b, 21)) if ok else None)
            row.update(chart(data[t], b.index[-P['chart_days']:]))
            rows.append(row)
        except Exception as e:
            print('세부 업종', t, '건너뜀:', e, file=sys.stderr)
    late = [x['t'] for x in rows if x['d1'] is None]
    print(f"세부 업종 {len(rows)}/{len(SUBS)}개, {b.index[-1]:%Y-%m-%d} 종가, 늦은 종목 {late}", flush=True)
    return rows

def chart(raw, days):
    """섹터 한 개의 차트 자료: 최근 1년 종가, 50·200일선, 52주 신고가 표시, 고점과의 거리."""
    s = raw.dropna()
    m50, m200 = s.rolling(50).mean(), s.rolling(200).mean()
    hi52 = s.rolling(252, min_periods=60).max()
    newhi = s >= hi52.shift(1)          # 그날 종가가 직전 52주 최고 종가 이상
    on = lambda x: x.reindex(days).ffill()   # S&P 500과 같은 날짜에 맞춤
    w = on(s)
    nh = [i for i, v in enumerate(on(newhi.astype(float)).tolist()) if v == 1]
    last, h52, ath = s.iloc[-1], hi52.iloc[-1], s.max()
    days_hi = int(np.argmax(s.iloc[-252:].values[::-1]))   # 52주 최고 종가가 며칠 전(거래일)
    a50 = None if pd.isna(m50.iloc[-1]) else bool(last >= m50.iloc[-1])
    a200 = None if pd.isna(m200.iloc[-1]) else bool(last >= m200.iloc[-1])
    return dict(c=[r(v) for v in w], m50=[r(v) for v in on(m50)], m200=[r(v) for v in on(m200)],
                nh=nh, last=r(last), hi52=r(h52), ath=r(ath), dhi=r((last / h52 - 1) * 100),
                dath=r((last / ath - 1) * 100), dhd=days_hi, a50=a50, a200=a200,
                d50=None if a50 is None else r((last / m50.iloc[-1] - 1) * 100),
                d200=None if a200 is None else r((last / m200.iloc[-1] - 1) * 100),
                full=bool(len(s) >= 2520))


# ---------- 시장 폭 (나스닥 100) ----------
# 위키백과 목록을 못 읽으면 아래 목록을 써요. 지수 구성은 바뀌니 가끔 고쳐 주세요.
NDX_FALLBACK = ('AAPL MSFT NVDA AMZN GOOGL GOOG META AVGO TSLA COST NFLX AMD PEP ADBE CSCO TMUS INTU QCOM TXN AMGN '
                'ISRG CMCSA HON BKNG AMAT VRTX ADP PANW GILD SBUX MU ADI LRCX MELI REGN KLAC MDLZ PYPL SNPS CDNS '
                'INTC CRWD MAR CTAS ASML ORLY CEG MRVL FTNT ABNB CSX DASH WDAY PCAR ADSK ROP NXPI MNST CPRT CHTR '
                'AEP PAYX ROST TTD FAST KDP ODFL EA BKR VRSK EXC CTSH XEL GEHC LULU KHC CCEP DDOG FANG IDXX AZN '
                'ON TEAM CSGP ZS DXCM BIIB TTWO MDB WBD ARM APP PLTR SHOP MSTR AXON LIN PDD').split()

def ndx_members():
    try:
        import io, urllib.request
        req = urllib.request.Request('https://en.wikipedia.org/wiki/Nasdaq-100', headers={'User-Agent': 'Mozilla/5.0'})
        html = urllib.request.urlopen(req, timeout=20).read().decode('utf-8')
        for t in pd.read_html(io.StringIO(html)):
            tk = [c for c in t.columns if 'Ticker' in str(c) or 'Symbol' in str(c)]
            if tk and 90 <= len(t) <= 110:
                return [str(x).replace('.', '-') for x in t[tk[0]]]
        print('나스닥 100 표를 못 찾아서 저장된 목록을 써요.', file=sys.stderr)
    except Exception:
        pass
    return NDX_FALLBACK

def breadth(stocks, ndx):
    n = P['chart_days']
    px = pd.DataFrame(stocks).sort_index().ffill(limit=3)
    a200 = (px > px.rolling(200).mean()) & px.rolling(200).mean().notna()
    a50 = (px > px.rolling(50).mean()) & px.rolling(50).mean().notna()
    hi = px >= px.rolling(252, min_periods=200).max()
    lo = px <= px.rolling(252, min_periods=200).min()
    ok200 = px.rolling(200).mean().notna().sum(axis=1).replace(0, np.nan)
    ok50 = px.rolling(50).mean().notna().sum(axis=1).replace(0, np.nan)
    p200 = (a200.sum(axis=1) / ok200 * 100).iloc[-n:]
    p50 = (a50.sum(axis=1) / ok50 * 100).iloc[-n:]
    days = p200.index
    nd = ndx.reindex(days).ffill()
    return dict(dates=[d.strftime('%Y-%m-%d') for d in days], ndx=[r(v) for v in nd],
                p200=[r(v, 1) for v in p200], p50=[r(v, 1) for v in p50],
                nh=[int(v) for v in hi.sum(axis=1).iloc[-n:]], nl=[int(v) for v in lo.sum(axis=1).iloc[-n:]],
                count=int(px.shape[1]))

# ---------- 가격대 보드 (QQQ · TQQQ) ----------
def swings(s, k=5, look=130):
    w = s.iloc[-look:]
    hs, ls = [], []
    for i in range(k, len(w) - k):
        seg = w.iloc[i - k:i + k + 1]
        if w.iloc[i] == seg.max(): hs.append((w.index[i], w.iloc[i]))
        if w.iloc[i] == seg.min(): ls.append((w.index[i], w.iloc[i]))
    return hs, ls

def levels(s):
    s = s.dropna(); last = s.iloc[-1]
    m50, m200 = s.rolling(50).mean().iloc[-1], s.rolling(200).mean().iloc[-1]
    hi52, lo52 = s.iloc[-252:].max(), s.iloc[-252:].min()
    hs, ls = swings(s)
    md = lambda d: f'{d.month}월 {d.day}일'
    cand = [(hi52, '52주 최고가'), (lo52, '52주 최저가'), (m50, '50일선'), (m200, '200일선')]
    cand += [(v, f'직전 고점 ({md(d)})') for d, v in hs] + [(v, f'직전 저점 ({md(d)})') for d, v in ls]
    cand = [(float(v), why) for v, why in cand if not pd.isna(v) and abs(v / last - 1) < 0.25]  # 25% 넘게 먼 선은 빼요
    up = sorted([c for c in cand if c[0] > last * 1.002], key=lambda c: c[0])
    dn = sorted([c for c in cand if c[0] < last * 0.998], key=lambda c: -c[0])
    def thin(lst):   # 1% 안에 붙은 선은 하나로
        out = []
        for v, why in lst:
            if all(abs(v / o[0] - 1) > 0.01 for o in out): out.append((v, why))
        return out
    up, dn = thin(up)[:2], thin(dn)[:3]
    # 50일선·200일선·52주 최고가는 너무 멀지 않으면(25% 안) 꼭 보여 줘요
    for v, why in cand:
        if why in ('50일선', '200일선', '52주 최고가') and abs(v / last - 1) < 0.25:
            lst, n = (up, 2) if v > last * 1.002 else (dn, 3) if v < last * 0.998 else (None, 0)
            if lst is None or any(w == why for _, w in lst): continue
            near = [i for i, (o, w) in enumerate(lst) if abs(o / v - 1) <= 0.01]
            if near: lst[near[0]] = (v, why)
            elif len(lst) < n: lst.append((v, why))
            else:
                j = max((i for i, (_, w) in enumerate(lst) if w not in ('50일선', '200일선', '52주 최고가')), default=None)
                if j is not None: lst[j] = (v, why)
                else:   # 꼭 보여 줄 선끼리 자리가 모자라면 지금 가격에서 가장 먼 선을 빼요
                    far = max(range(len(lst)), key=lambda i: abs(lst[i][0] / last - 1))
                    if abs(v / last - 1) < abs(lst[far][0] / last - 1): lst[far] = (v, why)
    up.sort(key=lambda c: c[0]); dn.sort(key=lambda c: -c[0])
    # 가격대 차트용: 최근 130거래일 종가와 50·200일선
    N = 130; a50, a200 = s.rolling(50).mean(), s.rolling(200).mean()
    rr = lambda x: None if pd.isna(x) else r(x)
    hist = dict(dates=[d.strftime('%Y-%m-%d') for d in s.index[-N:]], c=[rr(v) for v in s.iloc[-N:]],
                m50=[rr(v) for v in a50.iloc[-N:]], m200=[rr(v) for v in a200.iloc[-N:]])
    return dict(hist=hist, last=r(last), chg=r((last / s.iloc[-2] - 1) * 100), ma50=r(m50), ma200=r(m200), hi52=r(hi52),
                res=[dict(v=r(v), why=w) for v, w in up], sup=[dict(v=r(v), why=w) for v, w in dn],
                date=s.index[-1].strftime('%Y-%m-%d'))


# ---------- 물가 (FRED, 키 없이 받는 CSV) ----------
INFL = [('cpi', 'CPIAUCSL', 'CPI', 10, ('CPI y/y', 'CPI m/m')),
        ('ccpi', 'CPILFESL', '근원 CPI', 10, ('Core CPI y/y', 'Core CPI m/m')),
        ('pce', 'PCEPI', 'PCE 물가', 54, ('PCE Price Index y/y', 'PCE Price Index m/m')),
        ('cpce', 'PCEPILFE', '근원 PCE', 54, ('Core PCE Price Index y/y', 'Core PCE Price Index m/m'))]
UA = {'User-Agent': 'Mozilla/5.0 (r5-dashboard)'}
MON = {m: i + 1 for i, m in enumerate(['January', 'February', 'March', 'April', 'May', 'June', 'July',
                                         'August', 'September', 'October', 'November', 'December'])}

BLS = {'CPIAUCSL': 'CUSR0000SA0', 'CPILFESL': 'CUSR0000SA0L1E'}
DBN = {'PCEPI': ('BEA/NIPA-T20804/DPCERG-M', 'BEA/NIPA-T20804/DPCERG'),
       'PCEPILFE': ('BEA/NIPA-T20804/DPCCRG-M', 'BEA/NIPA-T20804/DPCCRG')}
FRED_DOWN = [False]

def monthly(pairs):
    s = pd.Series({pd.Timestamp(d): v for d, v in pairs}, dtype=float).sort_index().dropna()
    s = s[~s.index.duplicated()]
    return s.asfreq('MS')   # 빠진 달은 빈칸으로 두어 12달 전과 정확히 맞춰요

def fred_all(ids):
    """FRED CSV를 한 번에 받아요. 느리면 한 번 더 기다려요"""
    import requests, io
    last = None
    for wait in (40,):   # 깃허브 서버에서는 FRED가 자주 멈춰서 한 번만 기다려요
        try:
            t = requests.get(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={",".join(ids)}&cosd=2017-01-01',
                             headers=UA, timeout=wait).text
            df = pd.read_csv(io.StringIO(t))
            out = {}
            for sid in ids:
                if sid in df.columns:
                    v = pd.to_numeric(df[sid], errors='coerce')
                    out[sid] = monthly(zip(df[df.columns[0]], v))
            return out
        except Exception as e:
            last = e
    FRED_DOWN[0] = True
    print('FRED 못 받음:', last, file=sys.stderr)
    return {}

def bls_all(ids):
    """미국 노동통계국(BLS) 공개 API로 CPI를 받아요(키 없이 하루 25번)"""
    import requests
    want = {BLS[i]: i for i in ids if i in BLS}
    if not want: return {}
    y = dt.date.today().year
    try:
        r = requests.post('https://api.bls.gov/publicAPI/v1/timeseries/data/', timeout=40, headers=UA,
                          json={'seriesid': list(want), 'startyear': str(y - 9), 'endyear': str(y)})
        j = r.json()
    except Exception as e:
        print('BLS 못 받음:', e, file=sys.stderr); return {}
    out = {}
    for ser in (j.get('Results') or {}).get('series') or []:
        sid = want.get(ser.get('seriesID'))
        pairs = [(f"{o['year']}-{o['period'][1:]}-01", float(o['value'])) for o in ser.get('data') or []
                 if str(o.get('period', '')).startswith('M') and o.get('period') != 'M13' and o.get('value') not in (None, '-')]
        if sid and pairs: out[sid] = monthly(pairs)
    if not out: print('BLS 응답에 자료가 없어요:', str(j.get('message'))[:200], file=sys.stderr)
    return out

def dbn_all(ids):
    """DBnomics에 올라온 미국 경제분석국(BEA) PCE 물가"""
    import requests
    out = {}
    for sid in ids:
        for code in DBN.get(sid, ()):
            try:
                j = requests.get(f'https://api.db.nomics.world/v22/series/{code}?observations=1&format=json', headers=UA, timeout=40).json()
                docs = ((j.get('series') or {}).get('docs')) or []
                if not docs: continue
                dd = docs[0]
                pairs = [(str(p)[:7] + '-01', v) for p, v in zip(dd.get('period') or [], dd.get('value') or []) if isinstance(v, (int, float))]
                if len(pairs) > 24: out[sid] = monthly(pairs); break
            except Exception as e:
                print('DBnomics 못 받음', code, e, file=sys.stderr)
    return out

def infl_data():
    ids = [x[1] for x in INFL]
    got = fred_all(ids); src = {k: 'FRED' for k in got}
    miss = [i for i in ids if i not in got]
    if miss:
        for name, fn in (('BLS', bls_all), ('DBnomics', dbn_all)):
            g = fn(miss); got.update(g); src.update({k: name for k in g})
            miss = [i for i in ids if i not in got]
            if not miss: break
    print('물가 자료:', src, '못 받음:', miss, file=sys.stderr)
    return got

def next_release(rid):
    """FRED 발표 일정 페이지에서 오늘 이후 첫 날짜. 못 찾으면 None"""
    import requests, re
    today = dt.date.today()
    found = []
    if FRED_DOWN[0]: return None
    for y in (today.year, today.year + 1):
        try:
            h = requests.get(f'https://fred.stlouisfed.org/releases/calendar?rid={rid}&y={y}', headers=UA, timeout=20).text
        except Exception as e:
            print('발표 일정 못 받음', rid, e, file=sys.stderr); continue
        for m in re.finditer(r'(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2}),\s*(20\d\d)', h):
            try: found.append(dt.date(int(m.group(3)), MON[m.group(1)], int(m.group(2))))
            except ValueError: pass
        for m in re.finditer(r'(20\d\d)-(\d\d)-(\d\d)', h):
            try: found.append(dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
            except ValueError: pass
        if any(d >= today for d in found):
            break
    fut = sorted(d for d in found if today <= d <= today + dt.timedelta(days=75))
    return fut[0] if fut else None

def ff_forecasts():
    """이번 주(와 다음 주) 경제 일정에 물가 발표가 있으면 시장 예상치"""
    import requests
    out = {}
    for u in ('https://nfs.faireconomy.media/ff_calendar_thisweek.json', 'https://nfs.faireconomy.media/ff_calendar_nextweek.json'):
        try:
            r = requests.get(u, headers=UA, timeout=20)
            if r.status_code != 200: continue
            for e in r.json():
                if e.get('country') == 'USD' and e.get('title'):
                    out[str(e['title'])] = e
        except Exception:
            pass
    return out

def kst_release(d):
    """미국 동부 8:30 발표를 한국 시간으로"""
    from zoneinfo import ZoneInfo
    t = dt.datetime(d.year, d.month, d.day, 8, 30, tzinfo=ZoneInfo('America/New_York')).astimezone(ZoneInfo('Asia/Seoul'))
    return t.strftime('%Y-%m-%d %H:%M')

def inflation():
    rows, rel = [], {}
    ff = ff_forecasts()
    data = infl_data()
    for k, sid, name, rid, fft in INFL:
        s = data.get(sid)
        if s is None: continue
        yoy = (s / s.shift(12) - 1) * 100
        m3 = ((s / s.shift(3)) ** 4 - 1) * 100
        mom = (s / s.shift(1) - 1) * 100
        y = yoy.dropna()
        if len(y) < 8: continue
        last = y.index[-1]
        prev = y.iloc[-2]
        d3 = y.iloc[-1] - y.iloc[-4]
        a3 = m3.get(last)
        if a3 is not None and not math.isnan(a3) and a3 < y.iloc[-1] - 0.3 and d3 <= 0: tr = 'cool'
        elif a3 is not None and not math.isnan(a3) and a3 > y.iloc[-1] + 0.3 and d3 >= 0: tr = 'heat'
        elif d3 <= -0.2: tr = 'cool'
        elif d3 >= 0.2: tr = 'heat'
        else: tr = 'flat'
        if rid not in rel:
            rel[rid] = next_release(rid)
        nx = rel[rid]
        row = dict(k=k, name=name, month=last.strftime('%Y-%m'), yoy=round(float(y.iloc[-1]), 2), prev=round(float(prev), 2),
                   prev_month=y.index[-2].strftime('%Y-%m'), mom=None if math.isnan(mom.get(last, float('nan'))) else round(float(mom[last]), 2),
                   m3=None if a3 is None or math.isnan(a3) else round(float(a3), 2), trend=tr,
                   hist=[[i.strftime('%Y-%m'), round(float(v), 2)] for i, v in y.tail(7).items()],
                   next=kst_release(nx) if nx else None)
        fc = []
        for t in fft:
            e = ff.get(t)
            if e and e.get('forecast'):
                fc.append(dict(what='전년 대비' if 'y/y' in t else '전월 대비', v=str(e['forecast'])[:12],
                               prev=str(e.get('previous') or '')[:12], date=str(e.get('date') or '')[:25]))
        if fc:
            row['fc'] = fc
            if not row['next']:
                try:
                    d0 = dt.datetime.fromisoformat(fc[0]['date'])
                    from zoneinfo import ZoneInfo
                    if d0 > dt.datetime.now(ZoneInfo('Asia/Seoul')):
                        row['next'] = d0.astimezone(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M')
                except Exception:
                    pass
        row['_rid'] = rid
        rows.append(row)
    for row in rows:   # 같은 날 발표되는 물가끼리 다음 발표일을 나눠 써요
        if not row['next']:
            row['next'] = next((x['next'] for x in rows if x['_rid'] == row['_rid'] and x['next']), None)
    for row in rows: row.pop('_rid')
    return rows or None

def build(mdata, sdata, xdata=None):
    asof = max(s.index[-1] for s in mdata.values()).strftime('%Y-%m-%d')
    return dict(kind='r5-flow', v=1, sample=False, asof=asof,
                made=dt.datetime.now().strftime('%Y-%m-%d %H:%M'), params=P,
                macro=macro(mdata), sector=sector(sdata), extra=extra_part(mdata, xdata or {}))

def extra_part(mdata, x):
    out = {}
    try:
        if x.get('stocks') and '^NDX' in mdata: out['breadth'] = breadth(x['stocks'], mdata['^NDX'])
    except Exception as e:
        print('시장 폭 계산을 건너뛰었어요:', e, file=sys.stderr)
    lv = {}
    for t in ('QQQ', 'TQQQ', 'SPY', 'SOXX'):
        if t in x.get('etf', {}): lv[t] = levels(x['etf'][t])
    if lv: out['levels'] = lv
    try:
        inf = inflation()
        if inf: out['infl'] = inf
    except Exception as e:
        print('물가를 건너뛰었어요:', e, file=sys.stderr)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='flow.json')
    a = ap.parse_args()
    mdata = load([t for _, t, _ in MACRO], 'max')
    sdata = load([t for t, _ in SECTORS] + [t for t, _, _ in SUBS] + [BENCH], 'max')  # 사상 최고가를 보려고 전체 기간
    if '^NDX' not in mdata or BENCH not in sdata:
        print('시세를 못 받아왔어요. 인터넷 연결을 확인해 주세요.', file=sys.stderr); sys.exit(1)
    members = ndx_members()
    xdata = dict(stocks=load(members, '2y'), etf=load(['QQQ', 'TQQQ', 'SPY', 'SOXX'], '2y'))
    res = build(mdata, sdata, xdata)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, separators=(',', ':'))
    m = res['macro']
    print(f"{res['asof']} 기준 -> {a.out}")
    print('지금 상황:', ', '.join(f"{k} {v['st']} ({v['v']})" for k, v in m['now'].items()))
    for h, s in m['all']['match'].items():
        print(f"  모두 같았던 때 {h}주 뒤: 평균 {s['avg']}%, 오른 비율 {s['up']}%, {s['ep']}번")
    print('섹터:', ', '.join(f"{x['name']} {x['q']}" for x in res['sector']['rows']))
    ex = res['extra']
    if 'breadth' in ex:
        b = ex['breadth']; print(f"시장 폭: {b['count']}종목, 200일선 위 {b['p200'][-1]}%, 50일선 위 {b['p50'][-1]}%, 신고가 {b['nh'][-1]} / 신저가 {b['nl'][-1]}")
    for r_ in ex.get('infl', []) or []:
        print(f"{r_['name']} {r_['month']} {r_['yoy']}% (전달 {r_['prev']}%) {r_['trend']} 다음 {r_['next']} 예상 {r_.get('fc')}")
    for t, v in ex.get('levels', {}).items():
        print(f"{t} {v['last']}: 저항 {[x['v'] for x in v['res']]}, 지지 {[x['v'] for x in v['sup']]}")

if __name__ == '__main__':
    main()
