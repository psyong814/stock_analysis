"""주식 패턴 분석 앱 (Flask).

  .venv\\Scripts\\python.exe app.py          → http://127.0.0.1:5000
사전 준비: scripts/train_production.py (운영 모델), scripts/build_live.py (최신 등급·그룹 자산)
"""
from __future__ import annotations

import subprocess
import sys
import threading
from datetime import datetime

from flask import Flask, jsonify, render_template, request

import config
from core.service import Service

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True          # HTML 수정이 서버 재시작 없이 반영되도록
svc = Service()
_update = {"running": False, "started": None, "finished": None, "ok": None, "log": ""}


@app.before_request
def _fresh():
    if request.path.startswith("/api/"):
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
    return jsonify({**svc.status(), "update": _update})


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


@app.get("/api/market")
def market():
    return jsonify(svc.market())


def _run_update():
    _update.update(running=True, started=datetime.now().isoformat(timespec="seconds"), ok=None, log="")
    try:
        p = subprocess.run([sys.executable, "-m", "scripts.daily_update"], cwd=config.ROOT,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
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
    if _update["running"]:
        return jsonify({"started": False, "message": "이미 갱신 중입니다."})
    threading.Thread(target=_run_update, daemon=True).start()
    return jsonify({"started": True, "message": "데이터 갱신을 시작했습니다 (약 30~40분)."})


if __name__ == "__main__":
    import os
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
