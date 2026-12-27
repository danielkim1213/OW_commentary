"""더블클릭으로 켜는 실행 파일 두 개를 프로젝트 폴더에 만든다.

실행: <자료 폴더>/envs/client/Scripts/python.exe -X utf8 launcher/build.py
Windows에 들어 있는 C# 컴파일러를 쓰므로 따로 설치할 것은 없다. 파이썬 코드를 고친 뒤에는 다시 만들지 않아도 된다.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / x) for x in ("core", "client", "trainer")]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from owc_client.ui import look as client_look  # noqa: E402
from owc_core.ui.appicon import SIZES  # noqa: E402
from owc_trainer.ui import look as trainer_look  # noqa: E402
from PIL import Image  # noqa: E402
from PySide6.QtCore import QBuffer  # noqa: E402
from PySide6.QtGui import QGuiApplication, QIcon  # noqa: E402

CSC = Path(os.environ.get("WINDIR", "C:/Windows")) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
APPS = (("오버워치 해설.exe", "CLIENT", client_look), ("오버워치 해설 학습.exe", "TRAINER", trainer_look))


def save_ico(icon: QIcon, path: Path) -> None:
    pictures = []
    for size in SIZES:
        buf = QBuffer()
        buf.open(QBuffer.OpenModeFlag.WriteOnly)
        icon.pixmap(size, size).save(buf, "PNG")
        pictures.append(Image.open(io.BytesIO(bytes(buf.data()))).convert("RGBA"))
    pictures[-1].save(path, format="ICO", sizes=[(x, x) for x in SIZES], append_images=pictures[:-1])


def main() -> None:
    app = QGuiApplication.instance() or QGuiApplication([])
    with tempfile.TemporaryDirectory() as tmp:
        for name, define, look in APPS:
            ico = Path(tmp) / f"{define}.ico"
            save_ico(look.app_icon(), ico)
            subprocess.run(
                [str(CSC), "/nologo", "/target:winexe", "/optimize+", "/codepage:65001", f"/define:{define}", f"/win32icon:{ico}",
                 "/reference:System.Windows.Forms.dll", f"/out:{ROOT / name}", str(ROOT / "launcher" / "launcher.cs")],
                check=True,
            )
            print(f"만들었습니다: {name}")
    app.quit()


if __name__ == "__main__":
    main()
