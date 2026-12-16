# -*- coding: utf-8 -*-
"""R5 대시보드 종가표
계산기의 '오늘 주가'와 관심 탭의 관심 종목 줄이 읽는 prices.json 을 만들어요.
- px: 나스닥 100 종목, 자주 보는 ETF, 한국 큰 종목의 마지막 종가와 하루 등락
- wl: QQQ·TQQQ·QLD·SOXL 최근 60거래일 종가

설치:  pip install yfinance pandas numpy
실행:  python r5_prices.py --out data/prices.json
"""
import argparse, json, os, sys, datetime as dt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_market import load, rn, log  # noqa: E402

ETF = {
    'QQQ': '나스닥 100', 'TQQQ': '나스닥 100 3배', 'SQQQ': '나스닥 100 3배 인버스', 'QLD': '나스닥 100 2배',
    'PSQ': '나스닥 100 인버스', 'QQQM': '나스닥 100', 'SOXL': '반도체 3배', 'SOXS': '반도체 3배 인버스',
    'SOXX': '반도체', 'SMH': '반도체', 'SPY': 'S&P 500', 'VOO': 'S&P 500', 'IVV': 'S&P 500',
    'UPRO': 'S&P 500 3배', 'SPXL': 'S&P 500 3배', 'SSO': 'S&P 500 2배', 'SH': 'S&P 500 인버스',
    'DIA': '다우', 'IWM': '러셀 2000', 'TNA': '러셀 2000 3배', 'TLT': '미국 장기 국채', 'TMF': '미국 장기 국채 3배',
    'SHY': '미국 단기 국채', 'GLD': '금', 'SLV': '은', 'USO': '원유', 'SCHD': '미국 배당', 'JEPI': '커버드콜',
    'JEPQ': '나스닥 커버드콜', 'VTI': '미국 전체', 'VT': '세계 전체', 'ARKK': '혁신 기업', 'XLK': '기술',
    'XLF': '금융', 'XLE': '에너지', 'XLV': '헬스케어', 'XLY': '임의소비재', 'XLI': '산업재', 'XLP': '필수소비재',
    'XLU': '유틸리티', 'XLB': '소재', 'XLRE': '부동산', 'XLC': '커뮤니케이션', 'NVDL': '엔비디아 2배',
    'TSLL': '테슬라 2배', 'IBIT': '비트코인', 'BITO': '비트코인 선물', 'FNGU': '빅테크 3배', 'TECL': '기술 3배',
    'LABU': '바이오 3배', 'KORU': '한국 3배', 'EWY': '한국',
}
KR = {
    '005930.KS': '삼성전자', '000660.KS': 'SK하이닉스', '373220.KS': 'LG에너지솔루션', '207940.KS': '삼성바이오로직스',
    '005380.KS': '현대차', '000270.KS': '기아', '068270.KS': '셀트리온', '105560.KS': 'KB금융',
    '005490.KS': 'POSCO홀딩스', '035420.KS': 'NAVER', '035720.KS': '카카오', '055550.KS': '신한지주',
    '012330.KS': '현대모비스', '006400.KS': '삼성SDI', '051910.KS': 'LG화학', '028260.KS': '삼성물산',
    '012450.KS': '한화에어로스페이스', '329180.KS': 'HD현대중공업', '042660.KS': '한화오션', '034020.KS': '두산에너빌리티',
    '086790.KS': '하나금융지주', '032830.KS': '삼성생명', '015760.KS': '한국전력', '066570.KS': 'LG전자',
    '003670.KS': '포스코퓨처엠', '009150.KS': '삼성전기', '018260.KS': '삼성에스디에스', '010130.KS': '고려아연',
    '096770.KS': 'SK이노베이션', '017670.KS': 'SK텔레콤', '030200.KS': 'KT', '033780.KS': 'KT&G',
    '011200.KS': 'HMM', '259960.KS': '크래프톤', '352820.KS': '하이브', '000810.KS': '삼성화재',
    '247540.KQ': '에코프로비엠', '086520.KQ': '에코프로', '196170.KQ': '알테오젠', '028300.KQ': 'HLB',
    '263750.KQ': '펄어비스', '293490.KQ': '카카오게임즈', '058470.KQ': '리노공업', '277810.KQ': '레인보우로보틱스',
    '069500.KS': 'KODEX 200', '122630.KS': 'KODEX 레버리지', '252670.KS': 'KODEX 200선물인버스2X',
    '379800.KS': 'KODEX 미국S&P500', '379810.KS': 'KODEX 미국나스닥100', '133690.KS': 'TIGER 미국나스닥100',
    '360750.KS': 'TIGER 미국S&P500', '381180.KS': 'TIGER 미국필라델피아반도체나스닥',
}
WL = ['QQQ', 'TQQQ', 'QLD', 'SOXL']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='prices.json')
    a = ap.parse_args()
    try:
        from r5_flow import ndx_members
        ndx = list(ndx_members())
    except Exception as e:
        log('members fail', e)
        from r5_flow import NDX_FALLBACK
        ndx = list(NDX_FALLBACK)
    us = sorted(set(ndx) | set(ETF))
    D = load(us + list(KR), '3mo')
    log('loaded', len(D), 'of', len(us) + len(KR))
    px = {}
    for t, s in D.items():
        s = s.dropna()
        if len(s) < 2:
            continue
        c, p = float(s.iloc[-1]), float(s.iloc[-2])
        kr = t in KR
        key = t.split('.')[0] if kr else t
        px[key] = [KR.get(t) or ETF.get(t) or '', rn(c, 0 if kr else 2), rn((c / p - 1) * 100, 2),
                   'KRW' if kr else 'USD', s.index[-1].strftime('%Y-%m-%d')]
    wl = {}
    for t in WL:
        if t in D:
            s = D[t].dropna().tail(60)
            wl[t] = [[i.strftime('%Y-%m-%d'), rn(v, 2)] for i, v in s.items()]
    us_dates = [v[4] for k, v in px.items() if v[3] == 'USD']
    out = dict(kind='r5-prices', v=1, made=dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M'),
               asof=max(us_dates) if us_dates else None, px=px, wl=wl)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, separators=(',', ':'))
    log('saved', a.out, len(px), 'prices', list(wl))
    if len(px) < 50:
        sys.exit(1)


if __name__ == '__main__':
    main()
