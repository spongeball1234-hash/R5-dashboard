# -*- coding: utf-8 -*-
"""대시보드 첫 화면(시장 탭 맨 위) 숫자만 빨리 다시 받는 계산기
VIX·VXN·3개월 VIX, S&P 500 고점 대비, CNN 공포탐욕지수, 지수 선물·현물, 금리·환율·원자재를
live.json 으로 저장해요. 미국 장중에는 오늘 봉(장중 값)이, 장 밖에서는 마지막 종가가 들어가요.
옵션·일정·뉴스 같은 나머지는 아침 실행(r5_market.py)에 그대로 둬요.

실행:  python r5_live.py --out live.json
"""
import argparse, json, os, sys, datetime as dt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_market import FUT, SPOT, TILES, VOL, load, last2, live, fear_greed, rn, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='live.json')
    a = ap.parse_args()
    out = dict(kind='r5-live', v=1, made=dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M'))
    tick = [t for _, t, _ in SPOT] + [t for _, t in TILES] + VOL
    D = load(tick, '1y')
    log('loaded', len(D), 'of', len(tick), 'missing', [t for t in tick if t not in D])
    out['asof'] = D['^GSPC'].index[-1].strftime('%Y-%m-%d') if '^GSPC' in D else None

    try:
        v, pv, vd = last2(D['^VIX'])
        vol = dict(v=rn(v), c=rn(v - pv), p=rn((v / pv - 1) * 100), date=vd)
        vol['series'] = [rn(x) for x in D['^VIX'].dropna().tail(22)]  # 위젯의 VIX 한 달 그래프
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

    if not out['ix'] and not out['vol']:
        log('nothing loaded, not saving')
        sys.exit(1)
    d = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(d, exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, separators=(',', ':'))
    log('saved', a.out, {k: (v is not None) for k, v in out.items()})


if __name__ == '__main__':
    main()
