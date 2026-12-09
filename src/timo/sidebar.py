from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from timo.config import BREAK_OPTIONS, FOCUS_OPTIONS
from timo.theme import (
    C,
    SVG_CLOCK,
    SVG_LOGO,
    SVG_PLUS,
    body_font,
    display_font,
    svg_icon,
    svg_pixmap,
)
from timo.widgets import TodoRow, eyebrow


class Sidebar(QFrame):
    lock_in_requested = Signal(str)
    minutes_selected = Signal(int)
    todo_added = Signal(str)
    todo_toggled = Signal(int, bool)
    todo_deleted = Signal(int)

    def __init__(self, initial_task: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("side")
        self.setFixedWidth(290)
        self._build(initial_task)

    def _build(self, initial_task: str):
        lay = QVBoxLayout(self)
        self.layout_box = lay
        lay.setContentsMargins(24, 22, 24, 18)
        lay.setSpacing(10)

        brand = QHBoxLayout()
        brand.setSpacing(10)
        logo = QLabel()
        logo.setPixmap(svg_pixmap(SVG_LOGO, 30, C["accent"]))
        logo.setFixedSize(30, 30)
        name = QLabel("Timo")
        name.setFont(display_font(26))
        name.setStyleSheet(f"color: {C['accent']};")
        brand.addWidget(logo)
        brand.addWidget(name)
        brand.addStretch(1)
        lay.addLayout(brand)

        head = QVBoxLayout()
        head.setSpacing(4)
        head.addWidget(eyebrow("Your focus"))
        self.ask_label = QLabel("What are we working on?")
        self.ask_label.setWordWrap(True)
        self.ask_label.setFont(display_font(26))
        self.ask_label.setStyleSheet(f"color: {C['ink']};")
        head.addWidget(self.ask_label)
        lay.addLayout(head)

        self.task_input = QLineEdit(initial_task)
        self.task_input.setPlaceholderText("Add a focus, e.g. Chapter 4 notes")
        self.task_input.setMaxLength(60)
        self.task_input.setFont(body_font(15, QFont.Weight.Bold))
        self.task_input.returnPressed.connect(self._emit_lock_in)
        lay.addWidget(self.task_input)

        lengths = QVBoxLayout()
        lengths.setSpacing(8)
        self.len_label = eyebrow("Session length")
        lengths.addWidget(self.len_label)
        self.chip_row = QHBoxLayout()
        self.chip_row.setSpacing(8)
        lengths.addLayout(self.chip_row)
        lay.addLayout(lengths)

        self.lock_btn = QPushButton("LOCK THIS IN")
        self.lock_btn.setObjectName("lock")
        self.lock_btn.setFont(body_font(12, QFont.Weight.ExtraBold, 2.0))
        self.lock_btn.setCursor(Qt.PointingHandCursor)
        self.lock_btn.clicked.connect(self._emit_lock_in)
        lay.addWidget(self.lock_btn)

        lay.addWidget(self._divider())

        todo_head = QHBoxLayout()
        todo_head.addWidget(eyebrow("To-do for this session"))
        todo_head.addStretch(1)
        self.count_label = QLabel("")
        self.count_label.setFont(body_font(12, QFont.Weight.ExtraBold))
        self.count_label.setStyleSheet(f"color: {C['accent']};")
        todo_head.addWidget(self.count_label)
        lay.addLayout(todo_head)

        add_row = QHBoxLayout()
        add_row.setSpacing(8)
        self.todo_input = QLineEdit()
        self.todo_input.setObjectName("todoInput")
        self.todo_input.setPlaceholderText("Add a task")
        self.todo_input.setMaxLength(80)
        self.todo_input.setFont(body_font(14))
        self.todo_input.returnPressed.connect(self._emit_add_todo)
        plus = QPushButton()
        plus.setObjectName("plus")
        plus.setFixedSize(36, 36)
        plus.setCursor(Qt.PointingHandCursor)
        plus.setIcon(svg_icon(SVG_PLUS, 18, "#ffffff"))
        plus.setIconSize(QSize(18, 18))
        plus.setToolTip("Add task")
        plus.clicked.connect(self._emit_add_todo)
        add_row.addWidget(self.todo_input, 1)
        add_row.addWidget(plus)
        lay.addLayout(add_row)

        self.todo_scroll = QScrollArea()
        self.todo_scroll.setWidgetResizable(True)
        self.todo_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.todo_scroll.setMinimumHeight(48)
        inner = QWidget()
        self.todo_layout = QVBoxLayout(inner)
        self.todo_layout.setContentsMargins(0, 0, 4, 0)
        self.todo_layout.setSpacing(2)
        self.todo_scroll.setWidget(inner)
        lay.addWidget(self.todo_scroll, 1)

        self.sample_label = QLabel("Sample tasks. Delete them or add your own.")
        self.sample_label.setFont(body_font(12))
        self.sample_label.setStyleSheet(f"color: {C['muted']};")
        lay.addWidget(self.sample_label)

        lay.addWidget(self._divider())

        harvest = QHBoxLayout()
        harvest.setSpacing(12)
        clock = QLabel()
        clock.setPixmap(svg_pixmap(SVG_CLOCK, 22, C["accent"]))
        clock.setFixedSize(22, 22)
        harvest.addWidget(clock, 0, Qt.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(1)
        col.addWidget(eyebrow("Total harvest"))
        self.harvest_big = QLabel("")
        self.harvest_big.setFont(body_font(14, QFont.Weight.ExtraBold))
        self.harvest_big.setStyleSheet(f"color: {C['ink']};")
        self.harvest_sub = QLabel("")
        self.harvest_sub.setFont(body_font(12))
        self.harvest_sub.setStyleSheet(f"color: {C['muted']};")
        col.addWidget(self.harvest_big)
        col.addWidget(self.harvest_sub)
        harvest.addLayout(col, 1)
        lay.addLayout(harvest)

    @staticmethod
    def _divider():
        div = QFrame()
        div.setObjectName("div")
        div.setFixedHeight(1)
        return div

    def _emit_lock_in(self):
        self.lock_in_requested.emit(self.task_input.text().strip()[:60])

    def _emit_add_todo(self):
        text = self.todo_input.text().strip()
        if text:
            self.todo_input.clear()
            self.todo_added.emit(text)

    def apply_scale(self, width: int, scale: float, compact: bool, show_sample: bool):
        self.setFixedWidth(width)
        self.ask_label.setFont(display_font(int(max(20, min(32, 26 * scale)))))
        self.layout_box.setSpacing(8 if compact else 12)
        self.layout_box.setContentsMargins(*(20, 16, 20, 14) if compact else (24, 22, 24, 18))
        self.sample_label.setVisible(show_sample)

    def render_chips(self, mode: str, focus_min: int, break_min: int):
        while self.chip_row.count():
            item = self.chip_row.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        options = FOCUS_OPTIONS if mode == "focus" else BREAK_OPTIONS
        current = focus_min if mode == "focus" else break_min
        self.len_label.setText("SESSION LENGTH (MIN)" if mode == "focus" else "BREAK LENGTH (MIN)")
        for minutes in options:
            chip = QPushButton(str(minutes))
            chip.setObjectName("chip")
            chip.setCheckable(True)
            chip.setChecked(minutes == current)
            chip.setCursor(Qt.PointingHandCursor)
            chip.setFont(body_font(13, QFont.Weight.ExtraBold))
            chip.clicked.connect(lambda _=False, m=minutes: self.minutes_selected.emit(m))
            self.chip_row.addWidget(chip)
        self.chip_row.addStretch(1)

    def render_todos(self, todos: list[dict], show_sample: bool):
        while self.todo_layout.count():
            item = self.todo_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        if not todos:
            empty = QLabel("Nothing here yet. Add what you want done before the timer ends.")
            empty.setWordWrap(True)
            empty.setFont(body_font(13))
            empty.setStyleSheet(f"color: {C['muted']}; padding: 6px 4px;")
            self.todo_layout.addWidget(empty)
        for todo in todos:
            row = TodoRow(todo)
            row.toggled.connect(self.todo_toggled.emit)
            row.deleted.connect(self.todo_deleted.emit)
            self.todo_layout.addWidget(row)
        self.todo_layout.addStretch(1)
        done = sum(1 for t in todos if t["done"])
        self.count_label.setText(f"{done} of {len(todos)} done" if todos else "")
        self.sample_label.setVisible(show_sample)

    def render_harvest(self, harvest_min: int, harvest_tasks: int):
        self.harvest_big.setText(f"{harvest_min} min focused")
        self.harvest_sub.setText(f"{harvest_tasks} {'task' if harvest_tasks == 1 else 'tasks'} finished")
