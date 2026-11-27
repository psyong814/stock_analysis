"""프로젝트 공통 설정. 수치 기본값은 research.md 의 결정사항을 따른다."""
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")  # KRX_ID/KRX_PW, DART_API_KEY, TELEGRAM_* → os.environ (pykrx가 KRX_ID/KRX_PW 사용)
DATA_DIR = ROOT / "data"
PRICE_DIR = DATA_DIR / "prices"          # 종목별 일봉 parquet
META_DIR = DATA_DIR / "meta"             # 상장/상폐 목록
PANEL_PATH = DATA_DIR / "panel.parquet"  # 전 종목 통합 패널
INDEX_PATH = DATA_DIR / "index.parquet"  # KOSPI/KOSDAQ 지수
MODEL_DIR = ROOT / "models"
LOG_DIR = ROOT / "logs"

# 수집 기간 (research.md §3-1: 최소 2015~현재)
START_DATE = "2015-01-01"

# 수집 대상 시장
MARKETS = ("KOSPI", "KOSDAQ")

# 지수 코드 (FinanceDataReader)
INDEX_CODES = {"KOSPI": "KS11", "KOSDAQ": "KQ11"}

# 유니버스 필터 (research.md §3-1) — 매 기준일 시점 값으로 적용
UNIVERSE = {
    "min_value_20d": 10e8,     # 20일 평균 거래대금 >= 10억 원
    "min_mcap": 500e8,         # 시가총액(근사) >= 500억 원
    "min_price": 1000,         # 주가 >= 1,000원
    "min_age_days": 250,       # 상장(데이터 시작) 후 250거래일 이상
    "max_zero_volume_20d": 0,  # 최근 20일 거래량 0(거래정지 추정)일 수
    "max_daily_move": 0.31,    # 일간 변동이 이보다 크면 비정상 점프(가격제한폭 ±30%)
    "jump_lookback": 120,      # 비정상 점프 후 이 기간(거래일) 동안 제외 = 메인 윈도우 길이
}

# 거래 비용 (research.md §6-3, 2026년 기준. 세율 변경 시 수정)
COST = {
    "sell_tax": 0.0020,        # 증권거래세(+농특세) 매도 시
    "commission": 0.00015,     # 편도 수수료
    "slippage": 0.0010,        # 편도 슬리피지(소형주는 0.002 권장)
}

ROUND_TRIP_COST = COST["sell_tax"] + 2 * COST["commission"] + 2 * COST["slippage"]  # 약 0.43%

# P1 데이터셋/라벨 (research.md §4-5, §6-2b)
DATASET_PATH = DATA_DIR / "dataset.parquet"
SHAPES_PATH = DATA_DIR / "shapes.npy"
SAMPLE_STEP = 5            # 5거래일 간격 샘플링 (중복 윈도우 자기상관 완화)
SHAPE_LEN = 120            # 메인 형태 윈도우
SHAPE_POINTS = 40          # 3일 평균 다운샘플
LABEL = {
    "horizons": (5, 10, 20),
    "tb_horizon": 10,      # 트리플 배리어 시간만료
    "tb_up_atr": 2.0,      # 목표 = 진입가 + 2×ATR
    "tb_dn_atr": 1.5,      # 손절 = 진입가 − 1.5×ATR
}
MAX_POSITIONS = 10        # 동시 보유 종목 수 (2026-11-22 사용자 결정: 5 → 10, 종목당 10%)
SPLIT_DATE = "2022-01-01"  # 이전: 학습 / 이후: 검증(OOS)
EMBARGO_DAYS = 30          # 학습 구간 끝에서 라벨 겹침 방지로 제외할 달력일
REPORT_DIR = ROOT / "reports"

# 수집 시 요청 간 대기(초) — 데이터 제공처 부하 방지
REQUEST_SLEEP = 0.25
REQUEST_RETRIES = 3

for _d in (DATA_DIR, PRICE_DIR, META_DIR, MODEL_DIR, LOG_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
