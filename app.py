"""주식 패턴 분석 앱 (Flask).

  .venv\\Scripts\\python.exe app.py          → http://127.0.0.1:5000
사전 준비: scripts/train_production.py (운영 모델), scripts/build_live.py (최신 등급·그룹 자산)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime

from flask import Flask, jsonify, render_template, request

import config
from core.service import Service

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True          # HTML 수정이 서버 재시작 없이 반영되도록
svc = Service()
_update = {"running": False, "started": None, "finished": None, "ok": None, "log": ""}
_retrain = {"running": False, "started": None, "finished": None, "ok": None, "step": "", "skip_collect": False}
_retrain_tail: deque[str] = deque(maxlen=60)
_job_lock = threading.Lock()                          # 데이터 갱신·재학습·되돌리기는 동시에 하나만
RETRAIN_LOG = config.ROOT / "logs" / "retrain.log"
RETRAIN_LAST = config.DATA_DIR / "retrain_last.json"
BACKUP_DIR = config.ROOT / "backups"
_CHILD_ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)   # 실행기(창 없음)에서도 검은 창 안 뜨게


def _busy() -> str | None:
    if _update["running"]:
        return "데이터 갱신이 진행 중입니다. 끝난 뒤 다시 시도하세요."
    if _retrain["running"]:
        return "재학습(또는 되돌리기)이 진행 중입니다. 끝난 뒤 다시 시도하세요."
    return None


# ---------------------------------------------------------------- 화면을 닫으면 서버도 종료
# 화면(브라우저 탭)이 15초마다 /api/heartbeat 를 보내고, 닫힐 때 /api/bye 를 보낸다.
# 서버는 bye 후 BYE_GRACE 초 안에 다시 신호가 없거나(새로고침·다른 탭 대비), 신호가 IDLE_LIMIT 초 끊기면 스스로 종료.
# 데이터 갱신·재학습 중에는 끝날 때까지 기다렸다가 종료. 끄려면 환경변수 STOCKPATTERN_KEEP_ALIVE=1.
_ALIVE_PATHS = {"/api/heartbeat", "/api/bye"}
_alive = {"seen": None, "bye": None}
BYE_GRACE, IDLE_LIMIT = 30, 180


@app.post("/api/heartbeat")
def heartbeat():
    _alive["seen"], _alive["bye"] = time.time(), None
    return ("", 204)


@app.post("/api/bye")
def bye():
    _alive["bye"] = time.time()
    return ("", 204)


def _watchdog(pid_file):
    while True:
        time.sleep(5)
        seen, gone = _alive["seen"], _alive["bye"]
        if seen is None or _update["running"] or _retrain["running"]:
            continue                                  # 화면이 한 번도 안 열렸거나 작업 중이면 유지
        now = time.time()
        if (gone and now - gone > BYE_GRACE) or now - seen > IDLE_LIMIT:
            why = "화면 닫힘" if gone else f"화면 신호 {IDLE_LIMIT}초 끊김"
            print(f"[{datetime.now():%H:%M:%S}] {why} → 앱 서버 종료", flush=True)
            pid_file.unlink(missing_ok=True)
            os._exit(0)


@app.before_request
def _fresh():
    # 재학습 중에는 파일이 단계별로 바뀌므로 자동 재로딩을 멈추고 기존 모델로 계속 보여 준다 (끝나면 한 번에 교체)
    if request.path.startswith("/api/") and request.path not in _ALIVE_PATHS and not _retrain["running"]:
        svc.fresh()                                   # 데이터 갱신 후 자동 반영


def _capital() -> float:
    try:
        return max(float(request.args.get("capital", 10_000_000)), 0)
    except ValueError:
        return 10_000_000


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    from core import progress
    up = {**_update, "progress": progress.read() if _update["running"] else None}
    try:
        up["summary"] = json.loads((config.DATA_DIR / "update_summary.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        up["summary"] = None
    return jsonify({**svc.status(), "update": up, "retrain": {"running": _retrain["running"], "step": _retrain["step"]}})


@app.get("/api/search")
def search():
    return jsonify(svc.search(request.args.get("q", "")))


def _arg(name, default, cast):
    try:
        return cast(request.args.get(name, default))
    except (TypeError, ValueError):
        return default


@app.get("/api/analyze/<code>")
def analyze(code):
    return jsonify(svc.analyze(code, _capital(), hold=_arg("hold", 20, int), risk=_arg("risk", 2.0, float) / 100,
                               max_pos=max(_arg("max_pos", config.MAX_POSITIONS, int), 1), min_n=_arg("min_n", 300, int)))


@app.get("/api/recommendations")
def recommendations():
    return jsonify(svc.recommendations(_capital(), max_pos=max(_arg("max_pos", config.MAX_POSITIONS, int), 1)))


@app.get("/api/quote/<code>")
def quote(code):
    from core import quote as q
    return jsonify(q.quote(code))


_mock_lock = threading.Lock()


@app.get("/api/mock")
def mock_status():
    from core import autotrade
    return jsonify(autotrade.status())


@app.post("/api/mock/run")
def mock_run():
    from core import autotrade
    from core.kis import KIS
    if not _mock_lock.acquire(blocking=False):
        return jsonify({"ok": False, "message": "이미 주문을 실행 중입니다."})
    try:
        return jsonify(autotrade.execute(KIS(mock=True)))
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "message": f"주문 실행 실패: {e}"})
    finally:
        _mock_lock.release()


@app.get("/api/groups")
def groups():
    return jsonify(svc.groups(_arg("hold", 20, int)))


@app.get("/api/backtest")
def backtest():
    return jsonify(svc.backtest())


@app.get("/api/fundamentals/<code>")
def fundamentals(code):
    return jsonify(svc.fundamentals(code))


@app.get("/api/model")
def model():
    return jsonify(svc.model_info())


@app.get("/api/tracking")
def tracking():
    return jsonify(svc.tracking())


@app.get("/api/market")
def market():
    return jsonify(svc.market())


def _run_update():
    from core import progress
    progress.clear()
    _update.update(running=True, started=datetime.now().isoformat(timespec="seconds"), ok=None, log="")
    try:
        p = subprocess.run([sys.executable, "-m", "scripts.daily_update"], cwd=config.ROOT,
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env=_CHILD_ENV, creationflags=_NO_WINDOW)
        _update["log"] = (p.stdout + p.stderr)[-2000:]
        _update["ok"] = p.returncode == 0
        if p.returncode == 0:
            svc.reload()
    except Exception as e:  # noqa: BLE001
        _update.update(ok=False, log=str(e))
    finally:
        _update.update(running=False, finished=datetime.now().isoformat(timespec="seconds"))


@app.post("/api/refresh")
def refresh():
    with _job_lock:
        if _busy():
            return jsonify({"started": False, "message": _busy()})
        _update["running"] = True
    threading.Thread(target=_run_update, daemon=True).start()
    return jsonify({"started": True, "message": "데이터 갱신을 시작했습니다 (약 30~40분)."})


# ---------------------------------------------------------------- 월간 재학습 (scripts.monthly_retrain)
_STEP = re.compile(r"▶ (.+?)\s+\(")
_LOGLINE = re.compile(r"^\[\d\d:\d\d:\d\d\] ")


def _backups() -> list[str]:
    return sorted((p.name for p in BACKUP_DIR.iterdir() if p.is_dir()), reverse=True) if BACKUP_DIR.exists() else []


def _retrain_last() -> dict | None:
    try:
        return json.loads(RETRAIN_LAST.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _run_retrain(skip_collect: bool):
    _retrain.update(started=datetime.now().isoformat(timespec="seconds"), finished=None, ok=None,
                    step="0. 백업", skip_collect=skip_collect)
    _retrain_tail.clear()
    summary: list[str] = []
    rc = -1
    RETRAIN_LOG.parent.mkdir(exist_ok=True)
    try:
        cmd = [sys.executable, "-m", "scripts.monthly_retrain"] + (["--skip-collect"] if skip_collect else [])
        with open(RETRAIN_LOG, "a", encoding="utf-8") as lf:
            lf.write(f"\n===== {_retrain['started']} 앱에서 재학습 시작 (시세 수집 {'생략' if skip_collect else '포함'}) =====\n")
            p = subprocess.Popen(cmd, cwd=config.ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 text=True, encoding="utf-8", errors="replace", env=_CHILD_ENV, creationflags=_NO_WINDOW)
            for line in p.stdout:
                lf.write(line)
                lf.flush()
                for part in line.replace("\r", "\n").splitlines():      # 진행 막대(\r) 정리
                    part = part.rstrip()
                    if not part:
                        continue
                    _retrain_tail.append(part[-200:])
                    if _LOGLINE.match(part):
                        summary.append(part)
                        m = _STEP.search(part)
                        if m:
                            _retrain["step"] = m.group(1)
            rc = p.wait()
    except Exception as e:  # noqa: BLE001
        summary.append(f"실행 오류: {e}")
    finally:
        try:
            svc.reload()                                # 성공=새 모델, 실패=백업 복구본 → 한 번에 교체
        except Exception as e:  # noqa: BLE001
            summary.append(f"다시 읽기 오류: {e}")
        _retrain.update(running=False, ok=rc == 0, step="", finished=datetime.now().isoformat(timespec="seconds"))
        try:
            RETRAIN_LAST.write_text(json.dumps({"started": _retrain["started"], "finished": _retrain["finished"],
                                                "ok": _retrain["ok"], "skip_collect": skip_collect, "summary": summary[-30:]},
                                               ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass


@app.get("/api/retrain")
def retrain_status():
    return jsonify({**_retrain, "tail": list(_retrain_tail)[-25:], "last": _retrain_last(), "backups": _backups(),
                    "update_running": _update["running"]})


@app.post("/api/retrain")
def retrain_start():
    skip = bool((request.get_json(silent=True) or {}).get("skip_collect"))
    with _job_lock:
        if _busy():
            return jsonify({"started": False, "message": _busy()})
        _retrain["running"] = True
    threading.Thread(target=_run_retrain, args=(skip,), daemon=True).start()
    return jsonify({"started": True, "message": "재학습을 시작했습니다 (약 1~1.5시간). 그동안 앱은 기존 모델로 계속 쓸 수 있습니다."})


@app.post("/api/retrain/rollback")
def retrain_rollback():
    with _job_lock:
        if _busy():
            return jsonify({"ok": False, "message": _busy()})
        bks = _backups()
        if not bks:
            return jsonify({"ok": False, "message": "되돌릴 백업이 없습니다."})
        _retrain.update(running=True, step="되돌리는 중")   # 복사 중 자동 재로딩·다른 작업 차단
    try:
        p = subprocess.run([sys.executable, "-m", "scripts.monthly_retrain", "--rollback"], cwd=config.ROOT,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", env=_CHILD_ENV,
                           creationflags=_NO_WINDOW)
        ok = p.returncode == 0
        svc.reload()
        if ok:
            RETRAIN_LOG.parent.mkdir(exist_ok=True)
            with open(RETRAIN_LOG, "a", encoding="utf-8") as lf:
                lf.write(f"\n===== {datetime.now():%Y-%m-%dT%H:%M:%S} 앱에서 되돌리기: {bks[0]} =====\n")
        msg = f"백업 {bks[0]} 으로 되돌렸습니다." if ok else "되돌리기 실패: " + (p.stdout + p.stderr)[-500:]
        return jsonify({"ok": ok, "message": msg})
    finally:
        _retrain.update(running=False, step="")


if __name__ == "__main__":
    import webbrowser
    import atexit
    port = int(os.environ.get("PORT", 5000))
    pid_file = config.DATA_DIR / f"app_{port}.pid"        # 실행기(StockPattern.exe)가 종료할 때 사용
    pid_file.write_text(str(os.getpid()))
    atexit.register(lambda: pid_file.unlink(missing_ok=True))
    if os.environ.get("NO_BROWSER") != "1" and "--no-browser" not in sys.argv:   # 서버가 뜨면 기본 브라우저로 자동 열기
        threading.Timer(1.5, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    if os.environ.get("STOCKPATTERN_KEEP_ALIVE") != "1" and "--keep-alive" not in sys.argv:
        threading.Thread(target=_watchdog, args=(pid_file,), daemon=True).start()
    app.run(host="127.0.0.1", port=port, debug=False)
