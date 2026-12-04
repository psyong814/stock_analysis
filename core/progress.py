"""데이터 갱신 진행률 (앱 화면 표시용). 갱신 하위 프로세스가 쓰고 app.py 가 읽는다.

data/update_progress.json = {"step": 1~4, "steps": 4, "stage": "시세 수집", "done": 1290, "total": 2876,
                             "fail": 3, "stage_started": epoch, "ts": epoch}
"""
from __future__ import annotations

import json
import time

import config

PATH = config.DATA_DIR / "update_progress.json"
STEPS = ["시세 수집", "지수·패널 정리", "KOSPI 시세", "등급·그룹·사례 계산"]


def stage(name: str, total: int | None = None, step: int | None = None, note: str | None = None):
    """새 단계 시작. step 을 주면 그 번호로 표시(예: 시세 수집 중 '인터넷 연결 대기'는 1단계 유지)."""
    _write({"step": step or (STEPS.index(name) + 1 if name in STEPS else None), "steps": len(STEPS), "stage": name,
            "done": 0 if total else None, "total": total, "fail": 0, "stage_started": time.time(), "note": note})


def tick(done: int, fail: int = 0):
    """현재 단계 진행 수 갱신."""
    p = read() or {}
    p.update(done=done, fail=fail)
    _write(p)


def read() -> dict | None:
    try:
        return json.loads(PATH.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def clear():
    PATH.unlink(missing_ok=True)


def _write(p: dict):
    p["ts"] = time.time()
    tmp = PATH.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(p, ensure_ascii=False), encoding="utf-8")
        tmp.replace(PATH)
    except Exception:  # noqa: BLE001  (진행률은 부가 기능 — 실패해도 갱신은 계속)
        pass
