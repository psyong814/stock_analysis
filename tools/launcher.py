"""StockPattern 실행기 (exe 로 빌드: tools/build_exe.py).

더블클릭하면
  - 앱이 꺼져 있으면: 프로젝트 폴더의 앱 서버를 창 없이 시작 → 준비되면 브라우저가 열림
  - 이미 켜져 있으면: [예] 브라우저로 열기 / [아니요] 앱 종료 / [취소]
서버 출력은 logs/app.log, 프로세스 번호는 data/app_5000.pid.
표준 라이브러리만 사용 (실행기 exe 를 작게 유지).
"""
from __future__ import annotations

import ctypes
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

DEFAULT_HOME = r"C:\project\stock_analysis"
PORT = 5000
URL = f"http://127.0.0.1:{PORT}"
TITLE = "StockPattern"
CREATE_NO_WINDOW = 0x08000000
CREATE_NEW_PROCESS_GROUP = 0x00000200

MB_OK, MB_YESNOCANCEL, MB_ICONINFO, MB_ICONWARN, MB_ICONERR = 0x0, 0x3, 0x40, 0x30, 0x10
IDYES, IDNO = 6, 7


def msg(text: str, flags: int = MB_OK | MB_ICONINFO) -> int:
    return ctypes.windll.user32.MessageBoxW(None, text, TITLE, flags | 0x00010000)   # MB_SETFOREGROUND


def home() -> Path:
    for p in (os.environ.get("STOCKPATTERN_HOME"), Path(sys.executable).parent, Path(__file__).resolve().parent.parent, DEFAULT_HOME):
        if p and (Path(p) / "app.py").exists() and (Path(p) / ".venv").exists():
            return Path(p)
    msg(f"프로젝트 폴더를 찾을 수 없습니다.\n{DEFAULT_HOME} 에 app.py 와 .venv 가 있어야 합니다.", MB_OK | MB_ICONERR)
    sys.exit(1)


def listening() -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def pid_alive(pid: int) -> bool:
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, pid)                     # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    k.GetExitCodeProcess(h, ctypes.byref(code))
    k.CloseHandle(h)
    return code.value == 259                                  # STILL_ACTIVE


def read_pid(h: Path) -> int | None:
    try:
        return int((h / "data" / f"app_{PORT}.pid").read_text().strip())
    except Exception:  # noqa: BLE001
        return None


def status() -> dict:
    try:
        with urllib.request.urlopen(URL + "/api/status", timeout=3) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def stop(h: Path):
    st = status()
    if st.get("retrain", {}).get("running"):
        if msg("지금 모델 재학습이 진행 중입니다.\n종료하면 재학습이 중단되고 다음 실행 때 이전 모델로 동작합니다\n(중간 파일이 남았다면 '모델 학습/설정 → 이전 모델로 되돌리기').\n\n그래도 종료할까요?",
               MB_YESNOCANCEL | MB_ICONWARN) != IDYES:
            return
    elif st.get("update", {}).get("running"):
        if msg("지금 데이터 갱신이 진행 중입니다.\n종료하면 갱신이 중단됩니다(다음에 다시 누르면 이어서 받음).\n\n그래도 종료할까요?",
               MB_YESNOCANCEL | MB_ICONWARN) != IDYES:
            return
    pid = read_pid(h)
    if pid and pid_alive(pid):
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], creationflags=CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(20):
        if not listening():
            (h / "data" / f"app_{PORT}.pid").unlink(missing_ok=True)
            msg("StockPattern 을 종료했습니다.")
            return
        time.sleep(0.25)
    msg(f"포트 {PORT} 를 쓰는 다른 프로그램이 있어 종료하지 못했습니다.\n터미널에서 켠 서버라면 그 창에서 Ctrl+C 로 꺼 주세요.", MB_OK | MB_ICONWARN)


def start(h: Path):
    py = h / ".venv" / "Scripts" / "python.exe"
    (h / "logs").mkdir(exist_ok=True)
    log = open(h / "logs" / "app.log", "a", encoding="utf-8")
    log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} 실행기에서 시작 =====\n")
    log.flush()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "PORT": str(PORT)}
    p = subprocess.Popen([str(py), "app.py"], cwd=h, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         env=env, creationflags=CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP)
    for _ in range(240):                                       # 최대 60초 (모델·사례집 로딩)
        if listening():
            return                                             # 브라우저는 app.py 가 연다
        if p.poll() is not None:
            break
        time.sleep(0.25)
    tail = ""
    try:
        tail = (h / "logs" / "app.log").read_text(encoding="utf-8", errors="replace")[-800:]
    except Exception:  # noqa: BLE001
        pass
    msg(f"앱 서버를 시작하지 못했습니다.\n\n로그 마지막 부분 (logs\\app.log):\n{tail}", MB_OK | MB_ICONERR)


def main():
    h = home()
    if listening():
        r = msg("StockPattern 이 이미 실행 중입니다.\n\n[예]  브라우저로 열기\n[아니요]  앱 종료\n[취소]  닫기", MB_YESNOCANCEL | MB_ICONINFO)
        if r == IDYES:
            webbrowser.open(URL)
        elif r == IDNO:
            stop(h)
        return
    pid = read_pid(h)
    if pid and pid_alive(pid):
        msg("StockPattern 이 시작되는 중입니다. 잠시 후 브라우저가 열립니다.")
        return
    start(h)


if __name__ == "__main__":
    main()
