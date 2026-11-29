# StockPattern — 국내 주식 패턴 매칭 · 매수/매도 타이밍

개별 종목의 최근 차트 패턴을 학습된 그룹에 매칭하고, 같은 그룹의 과거 결과(검증된 통계)로
**✅ 매수(20거래일 보유) / ⏸ 중립(관망) / ⚠️ 회피** 를 알려주는 Flask 앱입니다.
연구 기록과 근거는 [research.md](research.md) (특히 §7-J).

## 실행

```bash
.venv\Scripts\python.exe app.py
```
서버가 뜨면 기본 브라우저가 http://127.0.0.1:5000 으로 자동으로 열립니다 (차트 라이브러리를 CDN에서 받으므로 인터넷 연결 필요).
**가장 쉬운 방법: 바탕화면 `StockPattern.exe` 더블클릭**
- 꺼져 있으면: 서버를 **창 없이** 시작하고 브라우저가 열립니다(약 5초). 서버 출력은 `logs/app.log`.
- 켜져 있으면: [예] 브라우저로 열기 / [아니요] **앱 종료** / [취소].
- **브라우저 화면(탭)을 닫으면 앱 서버도 약 30초 뒤 자동 종료**됩니다. 새로고침은 괜찮습니다. 신호가 끊긴 경우(브라우저 강제 종료 등)는 3분 뒤 종료. 데이터 갱신·재학습 중이면 끝난 뒤 종료. 자동 종료를 끄려면 환경변수 `STOCKPATTERN_KEEP_ALIVE=1` 또는 `app.py --keep-alive`.
- exe 는 작은 실행기(7.9MB)이고 실제 앱은 이 프로젝트 폴더(`C:\project\stock_analysis`)의 `.venv` 로 실행됩니다. 폴더를 옮기면 환경변수 `STOCKPATTERN_HOME` 을 지정하거나 exe 를 다시 빌드하세요.
- 다시 빌드: `.venv\Scripts\python.exe tools\build_exe.py` (아이콘 생성 → PyInstaller → 바탕화면 복사). 소스: `tools/launcher.py`.
- 콘솔 창이 필요하면 프로젝트의 `StockPattern.bat` 을 쓰면 됩니다.

## 데이터 갱신

| 주기 | 명령 | 내용 |
|---|---|---|
| 매일 장 마감 후 (약 30~40분) | `.venv\Scripts\python.exe -m scripts.daily_update` | 시세 증분 수집 → KOSPI → 최신 등급·그룹 자산 |
| 월 1회 (약 1~1.5시간) | 앱 **모델 학습/설정 → ⟳ 재학습 시작** 또는 `.venv\Scripts\python.exe -m scripts.monthly_retrain` | 백업 → 시세 → 학습 데이터 재생성 → 청산 그리드 → 재학습(그룹 번호 유지) → 오늘 등급. 실패 시 자동 복구. 오늘 시세를 이미 받았으면 `--skip-collect` |
| 되돌리기 | 앱 **↩ 이전 모델로 되돌리기** 또는 `.venv\Scripts\python.exe -m scripts.monthly_retrain --rollback` | 직전 백업(backups/, 최근 3개 유지)으로 복구 |
| 앱 안 | 왼쪽 사이드바 '분석 실행' 아래 '↻ 데이터 갱신' 버튼 | daily_update 를 백그라운드 실행 (성과 기록 저장 포함) |

### 추천 성과 실전 기록 (📒 성과 기록 탭)
- 갱신할 때마다 그날의 등급·추천 5종목이 `data/tracking/snapshots.parquet` 에 **하루 한 번만** 저장됩니다(이후 수정 안 함). 같은 날 다시 갱신해도 덮어쓰지 않습니다.
- 5/10/20거래일 뒤 결과(다음날 시가 진입 → 종가, 비용 0.43% 차감)는 갱신 때마다 자동으로 채워집니다.
- 자동매매 전환 기준(사전 등록, `core/tracking.py` 의 `CRITERIA`): 20일 확정 40일·3개월 이상, 매수 등급 유니버스 대비 ≥ +1%p, 회피 < 0, 주 단위 매수>회피 ≥ 2/3, 추천 5종목 > 0.
- 갱신을 빠뜨린 날은 기록이 비고, 나중에 채우지 않습니다(그날 알 수 있었던 정보만 남기기 위해).
- **갱신 시각**: 거래일 16시 이후 ~ 다음날 장 시작(9시) 전. 15:40 이전에 그날 데이터로 갱신하면 장중 가격이라 성과 기록은 자동으로 건너뜁니다.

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
