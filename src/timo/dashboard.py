import math
from pathlib import Path
import random
import time

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QFont, QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from timo.config import DIALOGUES, STATE_FILE, complete_gif_ms
from timo.overlay import CompanionOverlay
from timo.sidebar import Sidebar
from timo.state import load_state, save_state
from timo.theme import (
    C,
    STYLE,
    SVG_RESET,
    SVG_SOUND_OFF,
    SVG_SOUND_ON,
    body_font,
    display_font,
    fmt_time,
    svg_icon,
)
from timo.vision import ML, ModelLoader, VisionWorker
from timo.widgets import Dots, Stage, eyebrow


class MainWindow(QMainWindow):
    def __init__(self, state_file: Path = STATE_FILE, auto_load_models: bool = True):
        super().__init__()
        self.setWindowTitle("Timo")
        self.BASE_W, self.BASE_H = 820, 580
        self.setMinimumSize(680, 520)
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            w = max(680, min(self.BASE_W, int(geo.width() * 0.85)))
            h = max(520, min(self.BASE_H, int(geo.height() * 0.85)))
            self.resize(w, h)
            self.move(geo.center().x() - w // 2, geo.center().y() - h // 2)
        else:
            self.resize(self.BASE_W, self.BASE_H)

        self._state_file = state_file
        self._last_scale = None
        self._shut_down = False
        self._timer_deadline = None

        self.mode = "focus"
        self.note = ""
        self.celebrate_until = 0.0
        self.task_cheer_until = 0.0
        self.state = load_state(self._state_file)

        self.timer_state = "IDLE"
        self.time_left = self.state.focus_min * 60
        self.pomodoro_timer = QTimer(self)
        self.pomodoro_timer.timeout.connect(self.update_timer)

        self._break_transition_timer = QTimer(self)
        self._break_transition_timer.setSingleShot(True)
        self._break_transition_timer.timeout.connect(lambda: self.start_break())

        self._celebrate_refresh_timer = QTimer(self)
        self._celebrate_refresh_timer.setSingleShot(True)
        self._celebrate_refresh_timer.timeout.connect(self.refresh)

        self._task_cheer_timer = QTimer(self)
        self._task_cheer_timer.setSingleShot(True)
        self._task_cheer_timer.timeout.connect(self._end_task_cheer)

        self._build_ui()
        self.setStyleSheet(STYLE)

        self.overlay = CompanionOverlay()
        self.overlay.dashboard = self

        self.vision = VisionWorker()
        self.vision.state_changed.connect(self.on_state_changed)
        self.vision.camera_error.connect(self.on_camera_error)
        self.vision.calibration_changed.connect(self.on_calibration_changed)

        self.models_loading = auto_load_models
        self.loader = ModelLoader()
        self.loader.loaded.connect(self._on_models_loaded)
        if auto_load_models:
            QTimer.singleShot(250, self.loader.start)

        self.refresh()
        self._apply_scale()

    def _save_state(self):
        save_state(self.state, self._state_file)

    def _build_ui(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        self.outer = outer
        outer.setContentsMargins(20, 20, 20, 20)

        card = QFrame()
        card.setObjectName("card")
        outer.addWidget(card)
        row = QHBoxLayout(card)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)

        self.sidebar = Sidebar(self.state.task)
        self.sidebar.lock_in_requested.connect(self.lock_in)
        self.sidebar.minutes_selected.connect(self.set_minutes)
        self.sidebar.todo_added.connect(self.add_todo_text)
        self.sidebar.todo_toggled.connect(self.on_todo_toggled)
        self.sidebar.todo_deleted.connect(self.on_todo_deleted)

        row.addWidget(self.sidebar)
        row.addWidget(self._build_main(), 1)

    def _build_main(self):
        main = QFrame()
        main.setObjectName("main")
        lay = QVBoxLayout(main)
        self.main_layout = lay
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(6)

        top = QHBoxLayout()
        left_pad = QWidget()
        left_pad.setFixedWidth(76)
        top.addWidget(left_pad)
        top.addStretch(1)

        tabs = QFrame()
        tabs.setObjectName("tabs")
        tabs_lay = QHBoxLayout(tabs)
        tabs_lay.setContentsMargins(4, 4, 4, 4)
        tabs_lay.setSpacing(2)
        self.tab_focus = QPushButton("FOCUS")
        self.tab_break = QPushButton("BREAK")
        group = QButtonGroup(self)
        group.setExclusive(True)
        for btn, mode in ((self.tab_focus, "focus"), (self.tab_break, "break")):
            btn.setObjectName("tab")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setFont(body_font(11, QFont.Weight.ExtraBold, 1.8))
            btn.clicked.connect(lambda _=False, m=mode: self.set_mode(m))
            group.addButton(btn)
            tabs_lay.addWidget(btn)
        top.addWidget(tabs)
        top.addStretch(1)

        tools = QWidget()
        tools.setFixedWidth(76)
        tools_lay = QHBoxLayout(tools)
        tools_lay.setContentsMargins(0, 0, 0, 0)
        tools_lay.setSpacing(8)
        tools_lay.addStretch(1)
        self.reset_btn = QPushButton()
        self.sound_btn = QPushButton()
        for btn in (self.reset_btn, self.sound_btn):
            btn.setObjectName("tool")
            btn.setFixedSize(34, 34)
            btn.setIconSize(QSize(17, 17))
            btn.setCursor(Qt.PointingHandCursor)
            tools_lay.addWidget(btn)
        self.reset_btn.setIcon(svg_icon(SVG_RESET, 17, C["muted"]))
        self.reset_btn.setToolTip("Reset timer")
        self.reset_btn.clicked.connect(self.reset_timer)
        self.sound_btn.clicked.connect(self.toggle_sound)
        top.addWidget(tools)
        lay.addLayout(top)

        self.time_label = QLabel("25:00")
        self.time_label.setAlignment(Qt.AlignCenter)
        self.time_label.setFont(display_font(88))
        self.time_label.setStyleSheet(f"color: {C['ink']};")
        lay.addWidget(self.time_label)

        self.stage = Stage()
        lay.addWidget(self.stage, 1)

        self.task_label = QLabel("")
        self.task_label.setAlignment(Qt.AlignCenter)
        self.task_label.setWordWrap(True)
        self.task_label.setFont(body_font(16, QFont.Weight.ExtraBold))
        self.task_label.setStyleSheet(f"color: {C['ink']};")
        lay.addWidget(self.task_label)

        self.status_label = QLabel("")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setWordWrap(True)
        self.status_label.setMinimumHeight(22)
        self.status_label.setFont(body_font(13))
        self.status_label.setStyleSheet(f"color: {C['muted']};")
        lay.addWidget(self.status_label)

        go_row = QHBoxLayout()
        go_row.addStretch(1)
        self.go_btn = QPushButton("START FOCUS")
        self.go_btn.setObjectName("go")
        self.go_btn.setFixedSize(360, 50)
        self.go_btn.setFont(body_font(13, QFont.Weight.ExtraBold, 2.6))
        self.go_btn.setCursor(Qt.PointingHandCursor)
        self.go_btn.clicked.connect(self.on_go)
        go_row.addWidget(self.go_btn)
        go_row.addStretch(1)
        lay.addLayout(go_row)

        dots_row = QHBoxLayout()
        dots_row.setSpacing(12)
        dots_row.addStretch(1)
        self.dots = Dots()
        self.session_label = eyebrow("Session 1 of 4")
        dots_row.addWidget(self.dots)
        dots_row.addWidget(self.session_label)
        dots_row.addStretch(1)
        lay.addSpacing(4)
        lay.addLayout(dots_row)
        return main

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "time_label"):
            self._apply_scale()

    def _show_sample_hint(self) -> bool:
        return bool(self.state.sample and self.state.todos) and self.height() >= 600

    def _apply_scale(self):
        w, h = self.width(), self.height()
        s = max(0.7, min(w / self.BASE_W, h / self.BASE_H, 1.6))
        compact = h < 600 or w < 760
        key = (round(s, 2), compact, w // 20)
        if key == self._last_scale:
            return
        self._last_scale = key

        side_w = int(max(270, min(360, w * 0.34)))
        self.sidebar.apply_scale(side_w, s, compact, self._show_sample_hint())
        self.time_label.setFont(display_font(int(max(52, min(130, 88 * s)))))
        self.go_btn.setFixedSize(int(max(220, min(440, (w - side_w) * 0.72))), int(max(42, min(60, 50 * s))))
        self.outer.setContentsMargins(*(12, 12, 12, 12) if compact else (20, 20, 20, 20))
        self.main_layout.setContentsMargins(*(14, 12, 14, 12) if compact else (20, 18, 20, 18))

    def _stage_kind(self):
        if time.monotonic() < max(self.celebrate_until, self.task_cheer_until):
            return "cheer"
        if self.mode == "break":
            return "break"
        if self.pomodoro_timer.isActive():
            return "focus"
        if self.timer_state == "FOCUS":
            return "pause"
        return "idle"

    def celebrate_task(self):
        ms = complete_gif_ms()
        self.task_cheer_until = time.monotonic() + ms / 1000.0
        self.stage.set_kind("cheer")
        if self.overlay.isVisible():
            self.overlay.cheer_once(ms)
        self._task_cheer_timer.start(ms + 100)

    def _end_task_cheer(self):
        if time.monotonic() >= self.task_cheer_until:
            self.stage.set_kind(self._stage_kind())

    def _on_models_loaded(self, ok):
        self.models_loading = False
        if not ok:
            self.note = "Focus camera models could not load. Timer still works. Check the terminal."
        self.refresh()

    def _stop_timer(self):
        if self.pomodoro_timer.isActive() and self._timer_deadline is not None:
            self.time_left = max(0, math.ceil(self._timer_deadline - time.monotonic()))
        self._timer_deadline = None
        self.pomodoro_timer.stop()
        self._break_transition_timer.stop()
        self._celebrate_refresh_timer.stop()
        self.vision.stop_camera()

    def total_seconds(self):
        return (self.state.focus_min if self.mode == "focus" else self.state.break_min) * 60

    def is_paused(self):
        return self.timer_state in ("FOCUS", "BREAK") and not self.pomodoro_timer.isActive()

    def _paint_time(self):
        self.time_label.setText(fmt_time(self.time_left))

    def refresh(self):
        self._paint_time()
        self.tab_focus.setChecked(self.mode == "focus")
        self.tab_break.setChecked(self.mode == "break")

        if self.is_paused():
            self.go_btn.setText("RESUME")
        else:
            self.go_btn.setText("START FOCUS" if self.mode == "focus" else "START BREAK")

        completed = self.state.completed
        filled = 4 if (completed > 0 and completed % 4 == 0 and self.mode == "break") else completed % 4
        if self.mode == "focus":
            number = filled + 1
        elif completed == 0:
            number = 1
        else:
            number = ((completed - 1) % 4) + 1
        self.dots.set_filled(filled)
        self.session_label.setText(f"SESSION {number} OF 4")

        self.task_label.setText("Rest your eyes" if self.mode == "break" else (self.state.task or "Ready when you are"))
        self.status_label.setText(
            self.note or ("Getting the focus camera ready in the background..." if self.models_loading else "")
        )

        self.sound_btn.setIcon(svg_icon(SVG_SOUND_ON if self.state.sound else SVG_SOUND_OFF, 17, C["muted"]))
        self.sound_btn.setToolTip("Sound on" if self.state.sound else "Sound off")

        self.sidebar.render_chips(self.mode, self.state.focus_min, self.state.break_min)
        self.sidebar.render_todos(self.state.todos, self._show_sample_hint())
        self.sidebar.render_harvest(self.state.harvest_min, self.state.harvest_tasks)

        self.stage.set_kind(self._stage_kind())
        if getattr(self, "overlay", None) is not None:
            self.overlay.sync()
        self._save_state()

    def add_todo_text(self, text):
        self.state.todos.append({"id": self.state.next_id, "text": text, "done": False})
        self.state.next_id += 1
        self.state.sample = False
        self.refresh()

    def on_todo_toggled(self, todo_id, checked):
        for todo in self.state.todos:
            if todo["id"] == todo_id:
                todo["done"] = checked
        self.state.sample = False
        self.refresh()
        if checked:
            self.celebrate_task()

    def on_todo_deleted(self, todo_id):
        self.state.todos = [t for t in self.state.todos if t["id"] != todo_id]
        self.state.sample = False
        self.refresh()

    def set_mode(self, mode):
        if mode == self.mode:
            return
        self._stop_timer()
        self.timer_state = "IDLE"
        self.mode = mode
        self.note = ""
        self.time_left = self.total_seconds()
        self.refresh()

    def set_minutes(self, minutes):
        if self.mode == "focus":
            self.state.focus_min = minutes
        else:
            self.state.break_min = minutes
        self._stop_timer()
        self.timer_state = "IDLE"
        self.time_left = self.total_seconds()
        self.refresh()

    def lock_in(self, task_text=None):
        if task_text is None:
            task_text = self.sidebar.task_input.text().strip()[:60]
        self.state.task = task_text[:60]
        self._stop_timer()
        self.mode = "focus"
        self.timer_state = "IDLE"
        self.time_left = self.state.focus_min * 60
        self.note = "Locked in. Press start when you're ready." if self.state.task else ""
        self.refresh()

    def reset_timer(self):
        self._stop_timer()
        self.timer_state = "IDLE"
        self.celebrate_until = 0.0
        self.note = ""
        self.time_left = self.total_seconds()
        self.refresh()

    def toggle_sound(self):
        self.state.sound = not self.state.sound
        self.refresh()

    def on_go(self):
        if self.is_paused():
            if self.timer_state == "FOCUS":
                self.start_focus(resume=True)
            else:
                self.start_break(resume=True)
        elif self.mode == "focus":
            self.start_focus()
        else:
            self.start_break()

    def pause_from_overlay(self):
        was_complete = self.timer_state == "COMPLETE"
        self._stop_timer()
        if was_complete:
            self.timer_state = "IDLE"
            self.mode = "break"
            self.time_left = self.state.break_min * 60
        else:
            self.note = "Paused. Press resume to continue."
        self.refresh()
        self.show()
        self.raise_()
        self.activateWindow()

    def start_focus(self, resume=False):
        self._break_transition_timer.stop()
        self._celebrate_refresh_timer.stop()
        self.mode = "focus"
        self.timer_state = "FOCUS"
        if not resume:
            self.time_left = self.state.focus_min * 60
        self.note = ""
        self.celebrate_until = 0.0
        self._timer_deadline = time.monotonic() + self.time_left
        self.pomodoro_timer.start(250)
        self.vision.start_camera()

        self.overlay.distraction_count = 0
        self.overlay.last_reaction_time = time.monotonic()
        self.hide()
        self.overlay.show()
        self.overlay.set_animation("focused")
        self.overlay.timer_label.setText(fmt_time(self.time_left))
        self.overlay.speech.setText("Back to it!" if resume else "Let's get to work!")
        self.refresh()

    def start_break(self, resume=False):
        self._break_transition_timer.stop()
        self._celebrate_refresh_timer.stop()
        self.mode = "break"
        self.timer_state = "BREAK"
        if not resume:
            self.time_left = self.state.break_min * 60
        self.note = ""
        self.vision.stop_camera()
        self._timer_deadline = time.monotonic() + self.time_left
        self.pomodoro_timer.start(250)

        self.hide()
        self.overlay.show()
        self.overlay.set_animation("break")
        self.overlay.timer_label.setText(fmt_time(self.time_left))
        self.overlay.speech.setText("Time for a break!")
        self.refresh()

    def _finish_focus_session(self):
        done = sum(1 for t in self.state.todos if t["done"])
        self.state.completed += 1
        self.state.harvest_min += self.state.focus_min
        self.state.harvest_tasks += done
        self.state.todos = [t for t in self.state.todos if not t["done"]]
        self.note = (f"{done} {'task' if done == 1 else 'tasks'} finished. " if done else "Session done. ") + "Nice work."
        self._save_state()
        self.overlay.sync()

    def update_timer(self):
        if self._timer_deadline is None:
            return
        remaining = max(0, math.ceil(self._timer_deadline - time.monotonic()))
        if remaining == self.time_left and remaining > 0:
            return
        self.time_left = remaining
        self.overlay.timer_label.setText(fmt_time(self.time_left))
        self._paint_time()

        if self.time_left <= 0:
            self._stop_timer()
            if self.state.sound:
                QApplication.beep()
            if self.timer_state == "FOCUS":
                self.timer_state = "COMPLETE"
                self._finish_focus_session()
                self.overlay.set_animation("complete")
                self.overlay.speech.setText("Session complete! Great work!")
                self._break_transition_timer.start(5000)
            elif self.timer_state == "BREAK":
                self.timer_state = "IDLE"
                self.mode = "focus"
                self.time_left = self.state.focus_min * 60
                self.note = "Break over. Ready for the next one."
                self.celebrate_until = time.monotonic() + 6.0
                self._celebrate_refresh_timer.start(6200)
                self.overlay.hide()
                self.refresh()
                self.show()
                self.raise_()

    def on_camera_error(self, message):
        self.note = message
        if self.overlay.isVisible() and self.timer_state == "FOCUS":
            self.overlay.speech.setText(message)
        self.status_label.setText(message)

    def on_calibration_changed(self, calibrating):
        if self.timer_state != "FOCUS" or not self.overlay.isVisible():
            return
        if calibrating:
            self.overlay.speech.setText("Calibrating posture... look at the screen.")
        else:
            self.speak("Calibrated! Let's focus.")

    def on_state_changed(self, state):
        now = time.monotonic()
        time_since_reaction = now - self.overlay.last_reaction_time

        if self.timer_state != "FOCUS":
            return

        if state == "FOCUSED":
            self.overlay.set_animation("focused")
            if time_since_reaction > 3.0:
                self.speak(random.choice(DIALOGUES["focused"]))
            self.overlay.distraction_count = 0

        elif state == "AWAY":
            self.overlay.set_animation("away")
            if time_since_reaction > self.overlay.COOLDOWN:
                self.speak(random.choice(DIALOGUES["away"]))

        elif state == "DISTRACTED":
            self.overlay.set_animation("distracted")
            self.overlay.distraction_count += 1
            if time_since_reaction > self.overlay.COOLDOWN:
                if self.overlay.distraction_count == 1:
                    self.speak(random.choice(DIALOGUES["distracted_1"]))
                else:
                    self.speak(random.choice(DIALOGUES["distracted_2"]))

    def speak(self, text):
        self.overlay.speech.setText(text)
        self.overlay.last_reaction_time = time.monotonic()

    def shutdown(self):
        if self._shut_down:
            return
        self._shut_down = True
        self._stop_timer()
        self._task_cheer_timer.stop()
        self._save_state()
        ML.close()

    def closeEvent(self, event):
        self.shutdown()
        event.accept()
