# StockPattern — 국내 주식 패턴 매칭 · 매수/매도 타이밍

개별 종목의 최근 차트 패턴을 학습된 그룹에 매칭하고, 같은 그룹의 과거 결과(검증된 통계)로
**✅ 매수(20거래일 보유) / ⏸ 중립(관망) / ⚠️ 회피** 를 알려주는 Flask 앱입니다.
연구 기록과 근거는 [research.md](research.md) (특히 §7-J).

## 실행

```bash
.venv\Scripts\python.exe app.py
```
브라우저에서 http://127.0.0.1:5000 (차트 라이브러리를 CDN에서 받으므로 인터넷 연결 필요)

## 데이터 갱신

| 주기 | 명령 | 내용 |
|---|---|---|
| 매일 장 마감 후 (약 30~40분) | `.venv\Scripts\python.exe -m scripts.daily_update` | 시세 증분 수집 → KOSPI → 최신 등급·그룹 자산 |
| 월 1회 | `.venv\Scripts\python.exe -m scripts.train_production` 후 `-m scripts.build_live` | 운영 모델 재학습 |
| 앱 안 | 왼쪽 '데이터 갱신' 버튼 | daily_update 를 백그라운드 실행 |

## 화면
- **종목 분석**: 등급·근거, 매칭 그룹(확신도·2순위), 매매 계획(종목당 10%, 40/30/30 분할, 목표·손절 참고), 검증 통계, 차트(이평 20/60/120·볼린저), 내 패턴 vs 그룹 대표 패턴, 그룹 20일 수익 분포, 유사 과거 사례, 주요 지표
- **오늘의 추천**: 매수 등급 상위, 회피 예시, 등급 분포, 집중 경고(매수 등급이 평소 7%보다 많을 때)
- **시장 참고**: KOSPI 추세 타이밍 상태(참고용)

## 구조
```
app.py                 Flask 서버
core/service.py        화면용 데이터 (분석·추천·시장)
core/recommend.py      등급 규칙·설명·매매계획, 운영 모델
core/live.py           최신일 전 종목 특성·등급, 그룹 자산
core/features.py       특성 29개 + 120일 패턴 벡터
core/clustering.py     패턴 그룹(KMeans) 모델
core/index_timing.py   KOSPI 추세 타이밍(참고)
core/data_loader.py    시세 수집(FinanceDataReader), 패널
core/krx_openapi.py    KRX Open API(공식) 실제 시가총액
core/dart_data.py      OpenDART 재무
templates/, static/    화면
scripts/               수집·연구·검증 스크립트 (p0~p2e, 운영)
```

## 주의
- 과거 데이터 기반 통계이며 투자 자문이 아닙니다. 수익을 보장하지 않습니다.
- KRX Data Marketplace 자동 수집은 약관상 금지 → KRX Open API(공식)만 사용.
- `.env`(API 키)는 절대 공유·커밋하지 마세요.
