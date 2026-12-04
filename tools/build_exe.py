"""실행기 exe 빌드 → 바탕화면에 StockPattern.exe 복사.

  .venv\\Scripts\\python.exe tools\\build_exe.py
(필요: pip install pyinstaller, Pillow)
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
BUILD = ROOT / "build"
ICON = TOOLS / "app.ico"


def make_icon():
    S = 256
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([8, 8, S - 8, S - 8], radius=56, fill=(91, 70, 229, 255))          # 앱 보라색
    pts = [(44, 170), (84, 150), (112, 172), (150, 104), (178, 126), (214, 70)]
    d.line(pts, fill=(255, 255, 255, 255), width=18, joint="curve")
    d.ellipse([200, 56, 228, 84], fill=(255, 255, 255, 255))
    d.rectangle([44, 196, 212, 206], fill=(255, 255, 255, 140))
    im.save(ICON, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


def main():
    make_icon()
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onefile", "--noconsole",
                    "--name", "StockPattern", "--icon", str(ICON),
                    "--distpath", str(BUILD / "dist"), "--workpath", str(BUILD / "work"), "--specpath", str(BUILD),
                    str(TOOLS / "launcher.py")], check=True, cwd=ROOT)
    exe = BUILD / "dist" / "StockPattern.exe"
    shutil.copy2(exe, ROOT / "StockPattern.exe")
    desk = Path(subprocess.run(["powershell", "-NoProfile", "-Command", "[Environment]::GetFolderPath('Desktop')"],
                               capture_output=True, text=True).stdout.strip())
    shutil.copy2(exe, desk / "StockPattern.exe")
    print(f"완료: {desk / 'StockPattern.exe'} ({exe.stat().st_size / 1e6:.1f}MB)")


if __name__ == "__main__":
    main()
