# -*- coding: utf-8 -*-
"""야후 일봉에서 미국 종목·ETF의 마지막 날이 하루 늦게 올라올 때가 있어요.
지수(^GSPC)에는 어제 종가가 있는데 종목에는 없으면, 종목의 '지금 가격'과 '전날 종가'를 따로 받아
전날 종가가 우리가 가진 마지막 값과 맞을 때만 어제 종가로 한 줄 붙여요."""
import sys
from concurrent.futures import ThreadPoolExecutor

_REF = {}

def _log(*a):
    print(*a, file=sys.stderr, flush=True)

def ref_date():
    if 'd' not in _REF:
        import yfinance as yf
        try:
            s = yf.download('^GSPC', period='10d', interval='1d', progress=False, threads=False,
                            multi_level_index=False, auto_adjust=True)['Close'].dropna()
            _REF['d'] = s.index[-1]
        except Exception as e:
            _log('ref fail', e)
            _REF['d'] = None
    return _REF['d']

def _us(t):
    return not (t.startswith('^') or '=' in t or t.endswith('-USD') or t.endswith('.KS') or t.endswith('.KQ')
                or t.startswith('DX-'))

def freshen(D):
    """D: {기호: 종가 Series}. 늦은 미국 종목에 어제 종가를 붙여서 고친 개수를 돌려줘요."""
    import pandas as pd, yfinance as yf
    R = ref_date()
    if R is None:
        return 0
    late = [t for t, s in D.items() if _us(t) and len(s) and s.index[-1].date() < R.date()]
    if not late:
        return 0
    def get(t):
        try:
            fi = yf.Ticker(t).fast_info
            lp = float(fi['lastPrice'])
            pcs = []
            for k in ('regularMarketPreviousClose', 'previousClose'):
                try:
                    pcs.append(float(fi[k]))
                except Exception:
                    pass
            return t, lp, pcs
        except Exception:
            return t, None, []
    n, bad = 0, []
    with ThreadPoolExecutor(16) as ex:
        for t, lp, pcs in ex.map(get, late):
            s = D[t]
            last = float(s.iloc[-1])
            if not lp or lp <= 0 or not any(pc > 0 and abs(pc / last - 1) <= 0.006 for pc in pcs):
                bad.append((t, round(last, 2), lp and round(lp, 2), [round(x, 2) for x in pcs]))
                continue
            if abs(lp / last - 1) < 1e-9:
                bad.append((t, 'same'))
                continue
            idx = pd.Timestamp(R.date())
            if s.index.tz is not None:
                idx = idx.tz_localize(s.index.tz)
            D[t] = pd.concat([s, pd.Series([lp], index=[idx])])
            n += 1
    _log('freshen', n, 'of', len(late), 'late, ref', R.date(), 'skipped e.g.', bad[:6])
    return n


def freshen_ohlcv(D):
    """D: {기호: Open·High·Low·Close·Volume 표}. 늦은 미국 종목에 어제 하루치 봉을 붙여요."""
    import pandas as pd, yfinance as yf
    R = ref_date()
    if R is None:
        return 0
    late = [t for t, d in D.items() if _us(t) and len(d) and d.index[-1].date() < R.date()]
    if not late:
        return 0
    def get(t):
        try:
            fi = yf.Ticker(t).fast_info
            row = {k: float(fi[f]) for k, f in (('Open', 'open'), ('High', 'dayHigh'), ('Low', 'dayLow'),
                                                 ('Close', 'lastPrice'), ('Volume', 'lastVolume'))}
            pcs = []
            for k in ('regularMarketPreviousClose', 'previousClose'):
                try:
                    pcs.append(float(fi[k]))
                except Exception:
                    pass
            return t, row, pcs
        except Exception:
            return t, None, []
    n, bad = 0, []
    with ThreadPoolExecutor(16) as ex:
        for t, row, pcs in ex.map(get, late):
            d = D[t]
            last = float(d['Close'].iloc[-1])
            ok = row and row['Close'] > 0 and row['Low'] <= row['Close'] <= row['High'] and row['Volume'] > 0
            if not ok or not any(pc > 0 and abs(pc / last - 1) <= 0.006 for pc in pcs) or abs(row['Close'] / last - 1) < 1e-9:
                bad.append(t)
                continue
            idx = pd.Timestamp(R.date())
            if d.index.tz is not None:
                idx = idx.tz_localize(d.index.tz)
            D[t] = pd.concat([d, pd.DataFrame([row], index=[idx])[d.columns]])
            n += 1
    _log('freshen_ohlcv', n, 'of', len(late), 'late, ref', R.date(), 'skipped', bad[:8])
    return n
