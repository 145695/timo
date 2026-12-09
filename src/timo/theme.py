from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QFont, QFontDatabase, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from timo.config import FONTS_DIR

C = {
    "bg": "#eaf3fb",
    "card": "#ffffff",
    "panel": "#f3f8fd",
    "ink": "#17324b",
    "muted": "#5d7891",
    "line": "#d3e3f0",
    "accent": "#2f67a0",
    "soft": "#e2eef9",
    "btn_top": "#3a76b0",
    "btn_bottom": "#2a5b8d",
}

DISPLAY_FAMILIES = ["Fredoka", "Fredoka SemiBold", "Arial Rounded MT Bold", "Segoe UI", "Helvetica Neue", "Arial"]
BODY_FAMILIES = ["Nunito", "Segoe UI", "Helvetica Neue", "Arial"]

SVG_LOGO = '<svg viewBox="0 0 32 32" fill="none"><circle cx="16" cy="16" r="13" stroke="currentColor" stroke-width="3"/><path d="M16 8v8" stroke="currentColor" stroke-width="3" stroke-linecap="round"/><path d="M16 16l6 3" stroke="currentColor" stroke-width="3" stroke-linecap="round"/></svg>'
SVG_RESET = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 12a8 8 0 1 0 3-6.2"/><path d="M4 4v5h5"/></svg>'
SVG_SOUND_ON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 9v6h4l5 4V5L8 9H4z"/><path d="M16.5 8.5a5 5 0 0 1 0 7"/></svg>'
SVG_SOUND_OFF = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 9v6h4l5 4V5L8 9H4z"/><path d="M17 9l4 6M21 9l-4 6"/></svg>'
SVG_PLUS = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>'
SVG_CLOSE = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg>'
SVG_CLOCK = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>'
SVG_PAUSE = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round"><path d="M9 6v12M15 6v12"/></svg>'
SVG_CHEVRON_UP = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><path d="M6 15l6-6 6 6"/></svg>'
SVG_CHEVRON_DOWN = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><path d="M6 9l6 6 6-6"/></svg>'

STYLE = f"""
QMainWindow, QWidget#root {{ background: {C['bg']}; }}
QLabel {{ background: transparent; }}
QFrame#card {{ background: {C['card']}; border: 1px solid {C['line']}; border-radius: 28px; }}
QFrame#side {{ background: {C['panel']}; border: none; border-right: 1px solid {C['line']};
               border-top-left-radius: 27px; border-bottom-left-radius: 27px; }}
QFrame#main {{ background: transparent; border: none; }}
QFrame#div {{ background: {C['line']}; border: none; }}
QLineEdit {{ background: transparent; border: none; border-bottom: 2px solid {C['accent']};
            padding: 6px 2px; color: {C['ink']}; selection-background-color: {C['soft']}; }}
QLineEdit#todoInput {{ border-bottom: 1px solid {C['accent']}; }}
QPushButton#chip {{ background: {C['card']}; border: 1px solid {C['line']}; border-radius: 16px;
                   padding: 5px 11px; color: {C['muted']}; }}
QPushButton#chip:hover {{ border-color: {C['accent']}; color: {C['accent']}; }}
QPushButton#chip:checked {{ background: {C['soft']}; border-color: {C['accent']}; color: {C['accent']}; }}
QPushButton#lock {{ background: transparent; border: 2px solid {C['accent']}; border-radius: 22px;
                   padding: 10px 16px; color: {C['accent']}; }}
QPushButton#lock:hover {{ background: {C['accent']}; color: #ffffff; }}
QPushButton#plus {{ background: {C['accent']}; border: none; border-radius: 18px; }}
QPushButton#plus:hover {{ background: {C['btn_bottom']}; }}
QPushButton#remove {{ background: transparent; border: none; border-radius: 8px; }}
QPushButton#remove:hover {{ background: {C['card']}; }}
QWidget#row {{ background: transparent; border-radius: 12px; }}
QWidget#row:hover {{ background: {C['soft']}; }}
QFrame#tabs {{ background: {C['soft']}; border: none; border-radius: 20px; }}
QPushButton#tab {{ background: transparent; border: none; border-radius: 16px; padding: 8px 22px; color: {C['muted']}; }}
QPushButton#tab:checked {{ background: {C['card']}; color: {C['accent']}; }}
QPushButton#tool {{ background: {C['card']}; border: 1px solid {C['line']}; border-radius: 17px; }}
QPushButton#tool:hover {{ border-color: {C['accent']}; }}
QPushButton#go {{ border: none; border-radius: 27px; color: #ffffff;
                  background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {C['btn_top']}, stop:1 {C['btn_bottom']}); }}
QPushButton#go:hover {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #4584be, stop:1 #316699); }}
QPushButton#go:pressed {{ background: {C['btn_bottom']}; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ width: 8px; background: transparent; margin: 0; }}
QScrollBar::handle:vertical {{ background: {C['line']}; border-radius: 4px; min-height: 24px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
"""

OVERLAY_STYLE = f"""
QFrame#ocard {{ background: {C['card']}; border: 1px solid {C['line']}; border-radius: 22px; }}
QLabel#bubble {{ background: {C['soft']}; border-radius: 10px; padding: 4px 8px; color: {C['ink']}; }}
QPushButton#mini {{ background: {C['soft']}; border: none; border-radius: 13px; }}
QPushButton#mini:hover {{ background: {C['line']}; }}
QPushButton#miniPlus {{ background: {C['accent']}; border: none; border-radius: 14px; }}
QPushButton#miniPlus:hover {{ background: {C['btn_bottom']}; }}
"""


def load_app_fonts():
    if FONTS_DIR.exists():
        for font_file in list(FONTS_DIR.glob("*.ttf")) + list(FONTS_DIR.glob("*.otf")):
            QFontDatabase.addApplicationFont(str(font_file))


def make_font(families, px, weight=QFont.Weight.Normal, spacing=0.0):
    font = QFont()
    font.setFamilies(families)
    font.setPixelSize(px)
    font.setWeight(weight)
    if spacing:
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
    return font


def display_font(px):
    return make_font(DISPLAY_FAMILIES, px, QFont.Weight.DemiBold)


def body_font(px, weight=QFont.Weight.DemiBold, spacing=0.0):
    return make_font(BODY_FAMILIES, px, weight, spacing)


def svg_pixmap(svg, size, color):
    if "xmlns" not in svg:
        svg = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    svg = svg.replace("currentColor", color)
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    pm = QPixmap(size * 2, size * 2)
    pm.fill(Qt.transparent)
    painter = QPainter(pm)
    renderer.render(painter, QRectF(0, 0, size * 2, size * 2))
    painter.end()
    pm.setDevicePixelRatio(2)
    return pm


def svg_icon(svg, size, color):
    return QIcon(svg_pixmap(svg, size, color))


def fmt_time(seconds):
    mins, secs = divmod(max(0, seconds), 60)
    return f"{mins:02d}:{secs:02d}"
