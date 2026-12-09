import math
import time

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QMovie, QPainter, QPen, QPixmap, QRadialGradient
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QWidget

from timo.config import TIMO_DIR, complete_gif_path
from timo.theme import C, SVG_CLOSE, body_font, svg_icon


def eyebrow(text):
    label = QLabel(text.upper())
    label.setFont(body_font(11, QFont.Weight.ExtraBold, 1.8))
    label.setStyleSheet(f"color: {C['muted']};")
    return label


class Stage(QWidget):
    RATIOS = {"idle": 1.0, "pause": 1.0, "focus": 0.86, "break": 0.78, "cheer": 0.86}
    STEP_SECONDS = {"idle": 2.6, "pause": 1.8, "focus": 0.7, "break": 0.65, "cheer": 1.0}
    COUNTS = (("idle", 2), ("pause", 2), ("focus", 5), ("break", 9), ("cheer", 1))

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(180, 120)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.movie = None
        self.boost = 1.0
        self.hop = 22
        self.frames = {}
        self.kind = "idle"
        self.idx = 0
        self.direction = 1
        self.phase = 0.0
        now = time.monotonic()
        self.last_step = now
        self._last_tick = now
        for kind, count in self.COUNTS:
            loaded = []
            for i in range(count):
                path = TIMO_DIR / f"{kind}_{i}.png"
                if path.exists():
                    loaded.append(QPixmap(str(path)))
            self.frames[kind] = loaded
        self.ticker = QTimer(self)
        self.ticker.timeout.connect(self._tick)

    def _sync_ticker(self):
        using_movie = self.kind == "cheer" and self.movie is not None and self.movie.isValid()
        if self.isVisible() and not using_movie:
            if not self.ticker.isActive():
                self._last_tick = time.monotonic()
                self.ticker.start(33)
        elif self.ticker.isActive():
            self.ticker.stop()

    def showEvent(self, event):
        super().showEvent(event)
        self._last_tick = time.monotonic()
        self._sync_movie()
        self._sync_ticker()

    def hideEvent(self, event):
        super().hideEvent(event)
        if self.ticker.isActive():
            self.ticker.stop()
        if self.movie is not None:
            self.movie.stop()

    def set_kind(self, kind):
        if kind == self.kind:
            return
        self.kind = kind
        self.idx = 0
        self.direction = 1
        self.last_step = time.monotonic()
        self._sync_movie()
        self._sync_ticker()
        self.update()

    def _sync_movie(self):
        if self.kind == "cheer" and self.isVisible():
            path = complete_gif_path()
            if path is not None:
                if self.movie is None:
                    self.movie = QMovie(str(path))
                    self.movie.frameChanged.connect(lambda _=0: self.update())
                self.movie.jumpToFrame(0)
                self.movie.start()
        elif self.movie is not None:
            self.movie.stop()

    def _tick(self):
        if not self.isVisible():
            self.ticker.stop()
            return
        now = time.monotonic()
        dt = min(0.1, max(0.0, now - self._last_tick))
        self._last_tick = now
        self.phase += dt
        frames = self.frames.get(self.kind) or []
        if len(frames) > 1 and now - self.last_step >= self.STEP_SECONDS[self.kind]:
            self.last_step = now
            if self.kind in ("idle", "pause"):
                self.idx = (self.idx + 1) % len(frames)
            else:
                self.idx += self.direction
                if self.idx >= len(frames) - 1:
                    self.idx = len(frames) - 1
                    self.direction = -1
                elif self.idx <= 0:
                    self.idx = 0
                    self.direction = 1
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        w, h = self.width(), self.height()
        k = h / 310.0

        painter.save()
        painter.translate(w / 2, h - 12 * k)
        painter.scale(1, 0.16)
        radius = min(w * 0.30, 130 * k)
        grad = QRadialGradient(QPointF(0, 0), radius)
        grad.setColorAt(0.0, QColor(31, 76, 121, 70))
        grad.setColorAt(1.0, QColor(31, 76, 121, 0))
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(grad))
        painter.drawEllipse(QPointF(0, 0), radius, radius)
        painter.restore()

        if self.kind == "cheer" and self.movie is not None and self.movie.isValid():
            gif = self.movie.currentPixmap()
            if not gif.isNull():
                gh = min((h - 24 * k) * 0.86, gif.height() * 2.0)
                gw = gif.width() * gh / gif.height()
                if gw > w - 8:
                    gw = w - 8
                    gh = gif.height() * gw / gif.width()
                painter.drawPixmap(QRectF((w - gw) / 2, h - 16 * k - gh, gw, gh), gif, QRectF(gif.rect()))
                return

        frames = self.frames.get(self.kind) or []
        if not frames:
            return
        pm = frames[min(self.idx, len(frames) - 1)]
        target_h = max(40.0, (h - 24 * k) * self.RATIOS[self.kind] * self.boost)
        if self.kind == "cheer":
            target_h = min(target_h, h - 16 * k - self.hop * k - 4)
        target_w = pm.width() * target_h / pm.height()
        if target_w > w - 8:
            target_w = w - 8
            target_h = pm.height() * target_w / pm.width()
        if self.kind == "cheer":
            offset = -abs(math.sin(self.phase * 4.5)) * self.hop * k
        else:
            offset = (-math.sin(self.phase * 1.75) * 4 - 4) * k
        target = QRectF((w - target_w) / 2, h - 16 * k - target_h + offset, target_w, target_h)
        painter.drawPixmap(target, pm, QRectF(pm.rect()))


class Dots(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.filled = 0
        self.setFixedSize(4 * 10 + 3 * 8, 12)

    def set_filled(self, n):
        self.filled = n
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        accent = QColor(C["accent"])
        for i in range(4):
            x = i * 18 + 1.75
            painter.setPen(QPen(accent, 1.5))
            painter.setBrush(QBrush(accent) if i < self.filled else Qt.NoBrush)
            painter.drawEllipse(QRectF(x, 1.75, 8.5, 8.5))


class CheckBox(QWidget):
    toggled = Signal(bool)

    def __init__(self, checked=False, parent=None):
        super().__init__(parent)
        self.checked = checked
        self.setFixedSize(22, 22)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        accent = QColor(C["accent"])
        painter.setPen(QPen(accent, 2))
        painter.setBrush(QBrush(accent) if self.checked else Qt.NoBrush)
        painter.drawRoundedRect(QRectF(1.5, 1.5, 19, 19), 7, 7)
        if self.checked:
            pen = QPen(QColor("#ffffff"), 2.6)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            painter.setPen(pen)
            painter.drawPolyline([QPointF(6.4, 11.4), QPointF(9.8, 14.8), QPointF(15.8, 7.4)])
        if self.hasFocus():
            painter.setPen(QPen(accent, 1, Qt.DotLine))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(QRectF(0.5, 0.5, 21, 21), 8, 8)

    def _toggle(self):
        self.checked = not self.checked
        self.update()
        self.toggled.emit(self.checked)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.rect().contains(event.position().toPoint()):
            self._toggle()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            self._toggle()
        else:
            super().keyPressEvent(event)


class TodoRow(QWidget):
    toggled = Signal(int, bool)
    deleted = Signal(int)

    def __init__(self, todo, compact=False, parent=None):
        super().__init__(parent)
        self.todo_id = todo["id"]
        self.setObjectName("row")
        self.setAttribute(Qt.WA_StyledBackground, True)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(*((6, 3, 4, 3) if compact else (8, 6, 6, 6)))
        lay.setSpacing(10)

        self.box = CheckBox(todo["done"])
        self.box.toggled.connect(lambda state: self.toggled.emit(self.todo_id, state))
        lay.addWidget(self.box, 0, Qt.AlignVCenter)

        self.label = QLabel(todo["text"])
        self.label.setWordWrap(True)
        font = body_font(13 if compact else 14)
        font.setStrikeOut(todo["done"])
        self.label.setFont(font)
        self.label.setStyleSheet(f"color: {C['muted'] if todo['done'] else C['ink']};")
        lay.addWidget(self.label, 1)

        self.remove = QPushButton()
        self.remove.setObjectName("remove")
        self.remove.setFixedSize(24, 24)
        self.remove.setCursor(Qt.PointingHandCursor)
        self.remove.setIcon(svg_icon(SVG_CLOSE, 14, C["muted"]))
        self.remove.setIconSize(QSize(14, 14))
        self.remove.setToolTip("Delete task")
        self.remove.clicked.connect(lambda: self.deleted.emit(self.todo_id))
        lay.addWidget(self.remove, 0, Qt.AlignVCenter)
