import time

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QAction, QFont, QFontMetrics, QGuiApplication, QMovie
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from timo.config import ASSETS_DIR, complete_gif_path
from timo.theme import (
    C,
    OVERLAY_STYLE,
    STYLE,
    SVG_CHEVRON_DOWN,
    SVG_CHEVRON_UP,
    SVG_PAUSE,
    SVG_PLUS,
    body_font,
    display_font,
    svg_icon,
)
from timo.widgets import Stage, TodoRow, eyebrow


class CompanionOverlay(QWidget):
    WIDTH = 256
    PNG_KINDS = {"focused": "focus", "break": "break"}
    FALLBACK_KINDS = {"distracted": "pause", "away": "idle", "complete": "cheer"}

    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedWidth(self.WIDTH)

        self.dashboard = None
        self.movie = None
        self.base_anim = "away"
        self._cheer_until = 0.0
        self._cheer_timer = QTimer(self)
        self._cheer_timer.setSingleShot(True)
        self._cheer_timer.timeout.connect(self._end_cheer)
        self.expanded = True
        self._placed = False
        self.old_pos = None
        self.last_reaction_time = time.monotonic()
        self.COOLDOWN = 15.0
        self.distraction_count = 0

        self._build()
        self.setStyleSheet(STYLE + OVERLAY_STYLE)
        self.set_animation("away")

    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        card = QFrame()
        card.setObjectName("ocard")
        outer.addWidget(card)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(8)

        self.sprite_label = QLabel()
        self.sprite_label.setFixedSize(116, 116)
        self.sprite_label.setAlignment(Qt.AlignCenter)
        self.sprite = Stage()
        self.sprite.setMinimumSize(0, 0)
        self.sprite.setFixedSize(116, 116)
        self.sprite.boost = 1.15
        self.sprite.hop = 38
        self.sprite_stack = QStackedWidget()
        self.sprite_stack.setFixedSize(116, 116)
        self.sprite_stack.addWidget(self.sprite)
        self.sprite_stack.addWidget(self.sprite_label)
        header.addWidget(self.sprite_stack)

        right = QVBoxLayout()
        right.setSpacing(0)
        top = QHBoxLayout()
        top.setSpacing(2)
        self.mode_label = eyebrow("Focus")
        top.addWidget(self.mode_label)
        top.addStretch(1)
        self.collapse_btn = QPushButton()
        self.pause_btn = QPushButton()
        for btn in (self.collapse_btn, self.pause_btn):
            btn.setObjectName("mini")
            btn.setFixedSize(26, 26)
            btn.setIconSize(QSize(14, 14))
            btn.setCursor(Qt.PointingHandCursor)
            top.addWidget(btn)
        self.pause_btn.setIcon(svg_icon(SVG_PAUSE, 14, C["accent"]))
        self.pause_btn.setToolTip("Pause and open the dashboard")
        self.pause_btn.clicked.connect(self.show_dashboard)
        self.collapse_btn.setIcon(svg_icon(SVG_CHEVRON_UP, 14, C["accent"]))
        self.collapse_btn.setToolTip("Hide the to-do list")
        self.collapse_btn.clicked.connect(self.toggle_todos)
        right.addLayout(top)
        right.addStretch(1)

        self.timer_label = QLabel("25:00")
        self.timer_label.setFont(display_font(32))
        self.timer_label.setStyleSheet(f"color: {C['ink']};")
        right.addWidget(self.timer_label)

        self.task_label = QLabel("")
        self.task_label.setFont(body_font(11, QFont.Weight.Bold))
        self.task_label.setStyleSheet(f"color: {C['muted']};")
        right.addWidget(self.task_label)
        right.addStretch(1)
        header.addLayout(right, 1)
        lay.addLayout(header)

        self.speech = QLabel("Ready...")
        self.speech.setObjectName("bubble")
        self.speech.setWordWrap(True)
        self.speech.setMinimumHeight(30)
        self.speech.setFont(body_font(11, QFont.Weight.Bold))
        lay.addWidget(self.speech)

        self.todo_box = QWidget()
        box = QVBoxLayout(self.todo_box)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(5)

        head = QHBoxLayout()
        head.addWidget(eyebrow("To-do"))
        head.addStretch(1)
        self.count_label = QLabel("")
        self.count_label.setFont(body_font(12, QFont.Weight.ExtraBold))
        self.count_label.setStyleSheet(f"color: {C['accent']};")
        head.addWidget(self.count_label)
        box.addLayout(head)

        self.todo_scroll = QScrollArea()
        self.todo_scroll.setWidgetResizable(True)
        self.todo_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.todo_scroll.setFixedHeight(68)
        inner = QWidget()
        self.todo_layout = QVBoxLayout(inner)
        self.todo_layout.setContentsMargins(0, 0, 4, 0)
        self.todo_layout.setSpacing(1)
        self.todo_scroll.setWidget(inner)
        box.addWidget(self.todo_scroll)

        add_row = QHBoxLayout()
        add_row.setSpacing(8)
        self.todo_input = QLineEdit()
        self.todo_input.setObjectName("todoInput")
        self.todo_input.setPlaceholderText("Add a task")
        self.todo_input.setMaxLength(80)
        self.todo_input.setFont(body_font(12))
        self.todo_input.returnPressed.connect(self._add_todo)
        plus = QPushButton()
        plus.setObjectName("miniPlus")
        plus.setFixedSize(24, 24)
        plus.setIcon(svg_icon(SVG_PLUS, 12, "#ffffff"))
        plus.setIconSize(QSize(12, 12))
        plus.setCursor(Qt.PointingHandCursor)
        plus.clicked.connect(self._add_todo)
        add_row.addWidget(self.todo_input, 1)
        add_row.addWidget(plus)
        box.addLayout(add_row)
        lay.addWidget(self.todo_box)

    def _stop_movie(self):
        if self.movie is not None:
            self.movie.stop()
            self.sprite_label.setMovie(None)
            self.movie.deleteLater()
            self.movie = None

    def _show_frames(self, kind):
        if not self.sprite.frames.get(kind):
            return False
        self._stop_movie()
        self.sprite.set_kind(kind)
        self.sprite_stack.setCurrentIndex(0)
        return True

    def set_animation(self, state_name):
        self.base_anim = state_name
        if time.monotonic() < self._cheer_until:
            return
        self._apply_animation(state_name)

    def cheer_once(self, ms=1300):
        self._cheer_until = time.monotonic() + ms / 1000.0
        self._apply_animation("complete")
        self._cheer_timer.start(ms + 60)

    def _end_cheer(self):
        if time.monotonic() >= self._cheer_until:
            self._apply_animation(self.base_anim)

    def _apply_animation(self, state_name):
        kind = self.PNG_KINDS.get(state_name)
        if kind and self._show_frames(kind):
            return
        path = complete_gif_path() if state_name == "complete" else ASSETS_DIR / f"{state_name}.gif"
        if path is not None and path.exists():
            self._stop_movie()
            self.sprite_label.setStyleSheet("")
            self.sprite_label.setText("")
            self.movie = QMovie(str(path), parent=self)
            self.movie.jumpToFrame(0)
            size = self.movie.currentImage().size()
            if size.width() > 0 and size.height() > 0:
                size.scale(self.sprite_label.size(), Qt.KeepAspectRatio)
                self.movie.setScaledSize(size)
            self.sprite_label.setMovie(self.movie)
            if self.isVisible():
                self.movie.start()
            self.sprite_stack.setCurrentIndex(1)
            return
        if self._show_frames(self.FALLBACK_KINDS.get(state_name, "idle")):
            return
        self._stop_movie()
        self.sprite_label.setText(f"🎬\n{state_name}.gif")
        self.sprite_label.setStyleSheet("border: 1px dashed gray; color: gray; font-size: 10px;")
        self.sprite_stack.setCurrentIndex(1)

    def sync(self):
        d = self.dashboard
        if d is None:
            return
        on_break = d.timer_state == "BREAK"
        self.mode_label.setText("BREAK" if on_break else "FOCUS")
        task = "Rest your eyes" if on_break else (d.state.task or "No focus set")
        metrics = QFontMetrics(self.task_label.font())
        self.task_label.setText(metrics.elidedText(task, Qt.ElideRight, 112))

        bar = self.todo_scroll.verticalScrollBar()
        keep = bar.value()
        while self.todo_layout.count():
            item = self.todo_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        if not d.state.todos:
            empty = QLabel("Nothing here yet.")
            empty.setFont(body_font(12))
            empty.setStyleSheet(f"color: {C['muted']}; padding: 4px;")
            self.todo_layout.addWidget(empty)
        for todo in d.state.todos:
            row = TodoRow(todo, compact=True)
            row.toggled.connect(d.on_todo_toggled)
            row.deleted.connect(d.on_todo_deleted)
            self.todo_layout.addWidget(row)
        self.todo_layout.addStretch(1)
        done = sum(1 for t in d.state.todos if t["done"])
        self.count_label.setText(f"{done} of {len(d.state.todos)} done" if d.state.todos else "")
        QTimer.singleShot(0, lambda: bar.setValue(keep))

    def _add_todo(self):
        text = self.todo_input.text().strip()
        if text and self.dashboard is not None:
            self.todo_input.clear()
            self.dashboard.add_todo_text(text)
            bar = self.todo_scroll.verticalScrollBar()
            QTimer.singleShot(40, lambda: bar.setValue(bar.maximum()))

    def _clamp_to_screen(self):
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        x = max(geo.left(), min(self.x(), geo.right() - self.width()))
        y = max(geo.top(), min(self.y(), geo.bottom() - self.height()))
        if x != self.x() or y != self.y():
            self.move(x, y)

    def toggle_todos(self):
        self.expanded = not self.expanded
        self.todo_box.setVisible(self.expanded)
        icon = SVG_CHEVRON_UP if self.expanded else SVG_CHEVRON_DOWN
        self.collapse_btn.setIcon(svg_icon(icon, 14, C["accent"]))
        self.collapse_btn.setToolTip("Hide the to-do list" if self.expanded else "Show the to-do list")
        self.adjustSize()
        self._clamp_to_screen()

    def showEvent(self, event):
        super().showEvent(event)
        if not self._placed:
            self._placed = True
            self.adjustSize()
            screen = QGuiApplication.primaryScreen()
            if screen is not None:
                geo = screen.availableGeometry()
                self.move(geo.right() - self.width() - 20, geo.bottom() - self.height() - 20)
        if self.movie is not None and self.sprite_stack.currentIndex() == 1:
            self.movie.start()

    def hideEvent(self, event):
        super().hideEvent(event)
        self._cheer_timer.stop()
        if self.movie is not None:
            self.movie.stop()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.old_pos = event.globalPosition().toPoint()

    def mouseMoveEvent(self, event):
        if self.old_pos is not None and (event.buttons() & Qt.LeftButton):
            delta = event.globalPosition().toPoint() - self.old_pos
            self.move(self.pos() + delta)
            self.old_pos = event.globalPosition().toPoint()

    def mouseReleaseEvent(self, event):
        self.old_pos = None

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        menu.setStyleSheet("QMenu { background-color: white; color: black; padding: 5px; }")
        show_dash = QAction("⚙️ Show Dashboard / Pause", self)
        show_dash.triggered.connect(self.show_dashboard)
        quit_action = QAction("❌ Quit", self)
        quit_action.triggered.connect(QApplication.instance().quit)
        menu.addAction(show_dash)
        menu.addAction(quit_action)
        menu.exec(event.globalPos())

    def show_dashboard(self):
        self.hide()
        if self.dashboard is not None:
            self.dashboard.pause_from_overlay()
