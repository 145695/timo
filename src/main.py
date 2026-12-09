from pathlib import Path
import signal
import sys

_SRC_DIR = str(Path(__file__).resolve().parent)
if not getattr(sys, "frozen", False) and _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from PySide6.QtCore import QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from timo.config import ASSETS_DIR
from timo.dashboard import MainWindow
from timo.theme import load_app_fonts


def main():
    app = QApplication(sys.argv)
    load_app_fonts()

    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("timo.focus.companion")
        except Exception:
            pass

    icon_path = ASSETS_DIR / "timo.ico"
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))

    def sigint_handler(*_args):
        print("\n\n⛔ Caught Ctrl+C. Shutting down gracefully...")
        QApplication.quit()

    signal.signal(signal.SIGINT, sigint_handler)

    keepalive = QTimer()
    keepalive.start(500)
    keepalive.timeout.connect(lambda: None)

    window = MainWindow()
    app.aboutToQuit.connect(window.shutdown)

    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
