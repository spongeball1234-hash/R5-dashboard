# R5 주식 대시보드 자동 실행

평일 아침 7시 30분(한국 시간)에 깃허브가 두 프로그램을 돌려서 `data/` 폴더에 결과를 저장해요.

- `scripts/r5_market.py` → `data/market.json` : 시장 탭(VIX·공포탐욕·지수·선물·옵션·금리·환율·원자재), 관심 탭 히트맵과 큰 움직임
- `scripts/r5_flow.py` → `data/flow.json` : 흐름 탭(매크로 겹쳐 보기, 섹터), 시장 폭, QQQ·TQQQ 가격대 보드
- `scripts/r5_screener.py` → `data/scan.json` : 검색 탭

대시보드(`index.html`)는 열릴 때 같은 자리의 `data/market.json`, `data/flow.json`, `data/scan.json` 을 찾아서 있으면 바로 보여 줘요.

## 처음 한 번 할 일

1. 이 폴더 내용을 새 저장소에 올려요.
2. 저장소의 Actions 탭에서 `daily-r5` 를 고르고 Run workflow 로 한 번 돌려 봐요.
3. (선택) 디스코드로도 받으려면 Settings → Secrets and variables → Actions 에 `DISCORD_WEBHOOK_URL` 을 넣어요.
4. (선택) 대시보드를 깃허브 페이지로 열려면 Settings → Pages 에서 main 브랜치의 / (root) 를 골라요. 무료 계정은 공개 저장소에서만 돼요.

## 바꾸고 싶을 때

- 실행 시각: `.github/workflows/daily.yml` 의 `cron` 줄 (UTC 기준)
- 첫 화면 숫자(시장 위험, 지수, 금리·환율·원자재)는 `.github/workflows/live.yml` 이 15분마다 `scripts/r5_live.py` 로 다시 받아 `live` 브랜치의 `live.json` 에 덮어써요. 깃허브 예약이 15분을 못 지켜서, 실행 하나가 5시간 40분 동안 15분마다 받고 끝나면 다음 실행을 스스로 시작해요(주말엔 멈춤). 페이지는 열려 있는 동안 5분마다 이 파일을 다시 읽어요.
- 검색 조건: `scripts/r5_screener.py` 맨 위 `P` 숫자들

## 종가표와 전문가 분석 파일
- `scripts/r5_prices.py` → `data/prices.json`: 나스닥 100 종목, 자주 보는 ETF, 한국 큰 종목의 마지막 종가. 계산기의 '오늘 주가'와 관심 탭의 관심 종목 줄이 읽어요.
- `data/experts.json`: 클로드 코드 전문가 분석 결과를 이 이름으로 저장소에 올리면 전문가 탭이 자동으로 읽어요. 전문가 탭의 '예시 넣기'와 같은 모양의 JSON이고, 종목이 여러 개면 목록([ ... ])으로 넣으면 돼요.
