"""KRX Open API 1회 호출 점검 (키 값은 출력하지 않음)."""
import os

import requests

import config  # noqa: F401  (.env 로드)

URL = "https://data-dbg.krx.co.kr/svc/apis/sto/stk_bydd_trd"   # 유가증권 일별매매정보
r = requests.get(URL, params={"basDd": "20240105"},
                 headers={"AUTH_KEY": os.environ["KRX_OPENAPI_KEY"]}, timeout=30)
print("HTTP", r.status_code, "| Content-Type:", r.headers.get("Content-Type"))
try:
    j = r.json()
    print("최상위 키:", list(j.keys()))
    rows = j.get("OutBlock_1", [])
    print("행 수:", len(rows))
    if rows:
        print("필드:", list(rows[0].keys()))
        s = next((x for x in rows if x.get("ISU_CD") == "005930"), rows[0])
        print("예시(삼성전자 또는 첫 행):", {k: s[k] for k in ("BAS_DD", "ISU_CD", "ISU_NM", "MKT_NM", "TDD_CLSPRC", "MKTCAP", "LIST_SHRS") if k in s})
    else:
        print("응답 본문(앞 300자):", str(j)[:300])
except ValueError:
    print("JSON 아님, 본문 앞 300자:", r.text[:300])
