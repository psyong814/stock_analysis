"""한국투자증권(KIS) Open API 연결 — 1단계: 조회 전용 (주문 기능 없음).

모의투자(기본): https://openapivts.koreainvestment.com:29443 · 실전: https://openapi.koreainvestment.com:9443
인증정보는 .env 에서만 읽는다 (값을 출력·로그에 남기지 않음).
  KIS_MOCK_APP_KEY, KIS_MOCK_APP_SECRET, KIS_MOCK_ACCOUNT (예: 50xxxxxx-01)
접근 토큰은 발급 횟수 제한이 있어 data/kis_token_mock.json 에 저장해 재사용(만료 1시간 전 재발급).
사양: KIS Developers 포털·공식 샘플(koreainvestment/open-trading-api) 기준 — 바뀔 수 있으니 오류 메시지를 그대로 보여준다.

  .venv\\Scripts\\python.exe -m core.kis          # 연결 확인 (토큰 → 모의 계좌 잔고 → 삼성전자 현재가)
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta

import requests

import config

DOMAIN = {True: "https://openapivts.koreainvestment.com:29443", False: "https://openapi.koreainvestment.com:9443"}
TR_BALANCE = {True: "VTTC8434R", False: "TTTC8434R"}      # 주식잔고조회
TR_PRICE = "FHKST01010100"                                 # 주식현재가 시세 (모의·실전 공통)


class KISError(RuntimeError):
    pass


class KIS:
    def __init__(self, mock: bool = True):
        if not mock:
            raise KISError("실전 계좌 연결은 아직 지원하지 않습니다 (모의투자 검증 후 사용자가 직접 전환).")
        self.mock = mock
        pre = "KIS_MOCK_" if mock else "KIS_"
        self.key, self.secret = os.environ.get(pre + "APP_KEY", ""), os.environ.get(pre + "APP_SECRET", "")
        acct = os.environ.get(pre + "ACCOUNT", "").replace("-", "").strip()
        if not (self.key and self.secret and len(acct) == 10 and acct.isdigit()):
            raise KISError(f".env 의 {pre}APP_KEY / {pre}APP_SECRET / {pre}ACCOUNT(예: 50xxxxxx-01)를 확인하세요.")
        self.cano, self.prdt = acct[:8], acct[8:]
        self.base = DOMAIN[mock]
        self.token_path = config.DATA_DIR / f"kis_token_{'mock' if mock else 'real'}.json"

    # ------------------------------------------------------------ 토큰
    def token(self) -> str:
        try:
            t = json.loads(self.token_path.read_text(encoding="utf-8"))
            if datetime.fromisoformat(t["expires"]) - timedelta(hours=1) > datetime.now():
                return t["access_token"]
        except Exception:  # noqa: BLE001
            pass
        r = requests.post(f"{self.base}/oauth2/tokenP", timeout=10,
                          json={"grant_type": "client_credentials", "appkey": self.key, "appsecret": self.secret})
        d = self._json(r, "접근 토큰 발급")
        if "access_token" not in d:
            raise KISError(f"접근 토큰 발급 실패: {d.get('error_description') or d.get('msg1') or d}")
        exp = datetime.now() + timedelta(seconds=int(d.get("expires_in", 86400)))
        self.token_path.write_text(json.dumps({"access_token": d["access_token"], "expires": exp.isoformat()}), encoding="utf-8")
        return d["access_token"]

    def _headers(self, tr_id: str) -> dict:
        return {"content-type": "application/json; charset=utf-8", "authorization": f"Bearer {self.token()}",
                "appkey": self.key, "appsecret": self.secret, "tr_id": tr_id, "custtype": "P"}

    def _get(self, path: str, tr_id: str, params: dict, what: str) -> dict:
        r = requests.get(self.base + path, headers=self._headers(tr_id), params=params, timeout=10)
        d = self._json(r, what)
        if d.get("rt_cd") not in ("0", 0):
            raise KISError(f"{what} 실패: [{d.get('msg_cd')}] {d.get('msg1')}")
        time.sleep(0.5)                                    # 모의투자 호출 제한(초당 건수) 여유
        return d

    @staticmethod
    def _json(r: requests.Response, what: str) -> dict:
        try:
            return r.json()
        except ValueError:
            raise KISError(f"{what}: 응답 해석 실패 (HTTP {r.status_code})") from None

    # ------------------------------------------------------------ 조회
    def balance(self) -> dict:
        """보유 종목 + 예수금·평가 요약."""
        d = self._get("/uapi/domestic-stock/v1/trading/inquire-balance", TR_BALANCE[self.mock],
                      {"CANO": self.cano, "ACNT_PRDT_CD": self.prdt, "AFHR_FLPR_YN": "N", "OFL_YN": "", "INQR_DVSN": "02",
                       "UNPR_DVSN": "01", "FUND_STTL_ICLD_YN": "N", "FNCG_AMT_AUTO_RDPT_YN": "N", "PRCS_DVSN": "00",
                       "CTX_AREA_FK100": "", "CTX_AREA_NK100": ""}, "잔고 조회")
        num = lambda x: float(x) if x not in (None, "") else 0.0  # noqa: E731
        holdings = [{"code": h.get("pdno"), "name": h.get("prdt_name"), "qty": int(num(h.get("hldg_qty"))),
                     "avg": num(h.get("pchs_avg_pric")), "price": num(h.get("prpr")), "eval": num(h.get("evlu_amt")),
                     "pnl": num(h.get("evlu_pfls_amt")), "ret": num(h.get("evlu_pfls_rt")) / 100}
                    for h in d.get("output1", []) if num(h.get("hldg_qty")) > 0]
        s = (d.get("output2") or [{}])[0]
        return {"holdings": holdings, "cash": num(s.get("dnca_tot_amt")), "d2_cash": num(s.get("prvs_rcdl_excc_amt")),
                "stock_eval": num(s.get("scts_evlu_amt")), "total_eval": num(s.get("tot_evlu_amt")), "pnl": num(s.get("evlu_pfls_smtl_amt"))}

    # ------------------------------------------------------------ 주문 (모의투자 전용)
    def order(self, side: str, code: str, qty: int, price: int | None = None) -> dict:
        """현금 주문. side='buy'|'sell', price=None 이면 시장가. 모의투자 도메인에서만 동작."""
        if not self.mock or self.base != DOMAIN[True]:
            raise KISError("주문은 모의투자에서만 허용됩니다.")
        tr = {"buy": "VTTC0012U", "sell": "VTTC0011U"}[side]
        body = {"CANO": self.cano, "ACNT_PRDT_CD": self.prdt, "PDNO": code, "ORD_DVSN": "01" if price is None else "00",
                "ORD_QTY": str(int(qty)), "ORD_UNPR": "0" if price is None else str(int(price)), "EXCG_ID_DVSN_CD": "KRX"}
        r = requests.post(self.base + "/uapi/domestic-stock/v1/trading/order-cash", headers=self._headers(tr), json=body, timeout=10)
        d = self._json(r, "주문")
        if d.get("rt_cd") not in ("0", 0) and "EXCG" in str(d.get("msg1", "")):   # 거래소 구분 필드를 받지 않는 경우 대비
            body.pop("EXCG_ID_DVSN_CD")
            d = self._json(requests.post(self.base + "/uapi/domestic-stock/v1/trading/order-cash",
                                         headers=self._headers(tr), json=body, timeout=10), "주문")
        time.sleep(0.5)
        if d.get("rt_cd") not in ("0", 0):
            raise KISError(f"주문 실패: [{d.get('msg_cd')}] {d.get('msg1')}")
        o = d.get("output", {})
        return {"order_no": o.get("ODNO"), "time": o.get("ORD_TMD"), "msg": d.get("msg1")}

    def orders_today(self, start: str | None = None) -> list[dict]:
        """주문·체결 내역 (start=YYYYMMDD ~ 오늘, 기본 오늘). 주문번호, 종목, 매수/매도, 주문수량, 체결수량, 체결평균가, 주문일."""
        day = datetime.now().strftime("%Y%m%d")
        params = {"CANO": self.cano, "ACNT_PRDT_CD": self.prdt, "INQR_STRT_DT": start or day, "INQR_END_DT": day, "SLL_BUY_DVSN_CD": "00",
                  "INQR_DVSN": "00", "PDNO": "", "CCLD_DVSN": "00", "ORD_GNO_BRNO": "", "ODNO": "", "INQR_DVSN_3": "00",
                  "INQR_DVSN_1": "", "CTX_AREA_FK100": "", "CTX_AREA_NK100": "", "EXCG_ID_DVSN_CD": "KRX"}
        last = None
        for tr in ("VTTC0081R", "VTTC8001R"):                 # 신·구 TR (구 TR은 예고 없이 막힐 수 있음)
            try:
                d = self._get("/uapi/domestic-stock/v1/trading/inquire-daily-ccld", tr, params, "체결 내역 조회")
                break
            except KISError as e:
                last = e
        else:
            raise last
        num = lambda x: float(x) if x not in (None, "") else 0.0  # noqa: E731
        return [{"order_no": o.get("odno"), "code": o.get("pdno"), "name": o.get("prdt_name"),
                 "side": "매도" if o.get("sll_buy_dvsn_cd") == "01" else "매수", "qty": int(num(o.get("ord_qty"))),
                 "filled": int(num(o.get("tot_ccld_qty"))), "avg": num(o.get("avg_prvs")), "time": o.get("ord_tmd"),
                 "date": o.get("ord_dt")}
                for o in d.get("output1", [])]

    def price(self, code: str) -> dict:
        d = self._get("/uapi/domestic-stock/v1/quotations/inquire-price", TR_PRICE,
                      {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": code}, "현재가 조회")
        o = d.get("output", {})
        f = lambda k: float(o.get(k) or 0)  # noqa: E731
        return {"code": code, "price": f("stck_prpr"), "change_rate": f("prdy_ctrt") / 100, "open": f("stck_oprc"),
                "high": f("stck_hgpr"), "low": f("stck_lwpr"), "volume": int(f("acml_vol"))}


if __name__ == "__main__":
    k = KIS(mock=True)
    print(f"모의 계좌 ****{k.cano[-4:]}-{k.prdt} 연결 확인")
    k.token()
    print("① 접근 토큰: 정상 (data 폴더에 저장, 24시간 재사용)")
    b = k.balance()
    print(f"② 잔고: 예수금 {b['cash']:,.0f}원 · D+2 예수금 {b['d2_cash']:,.0f}원 · 총평가 {b['total_eval']:,.0f}원 · 보유 {len(b['holdings'])}종목")
    for h in b["holdings"]:
        print(f"   {h['name']} {h['qty']}주 평균 {h['avg']:,.0f} → {h['price']:,.0f} ({h['ret']:+.2%})")
    p = k.price("005930")
    print(f"③ 현재가(KIS 공식): 삼성전자 {p['price']:,.0f}원 ({p['change_rate']:+.2%})")
