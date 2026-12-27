COLORS = {
    "bg": "#0f141b",
    "surface": "#161e29",
    "surface_alt": "#1b2533",
    "border": "#263243",
    "text": "#e6edf6",
    "muted": "#93a5ba",
    "accent": "#4da3ff",
    "good": "#3ddc97",
    "warning": "#f5b942",
    "danger": "#ff6b6b",
}


STYLESHEET = """
QMainWindow, QWidget#rootWindow {
    background-color: #0f141b;
}
QWidget {
    color: #e6edf6;
    font-size: 13px;
}
QLabel {
    background: transparent;
}
QFrame#sidebar {
    background-color: #111821;
    border-right: 1px solid #263243;
}
QLabel#appTitle {
    font-size: 19px;
    font-weight: 700;
    color: #f3f7fc;
}
QLabel#appSubtitle {
    font-size: 11px;
    color: #8fa1b8;
}
QLabel#navSection {
    font-size: 10px;
    font-weight: 700;
    color: #7d8fa7;
}
QPushButton#navButton {
    text-align: left;
    padding: 9px 12px;
    border: 1px solid transparent;
    border-radius: 7px;
    background: transparent;
    color: #b6c4d6;
    font-size: 13px;
}
QPushButton#navButton:hover {
    background-color: #182331;
    color: #f0f5fb;
}
QPushButton#navButton:checked {
    background-color: #1d3a57;
    border-color: #2f5f8c;
    color: #ffffff;
    font-weight: 600;
}
QLabel#sidebarFooter {
    color: #71849c;
    font-size: 11px;
}
QScrollArea {
    background: transparent;
    border: none;
}
QWidget#dashboardContent {
    background: transparent;
}
QLabel#pageTitle {
    font-size: 26px;
    font-weight: 700;
    color: #f4f8fd;
}
QLabel#experimentName {
    font-size: 17px;
    font-weight: 600;
    color: #d8e4f2;
}
QLabel#pageSubtitle {
    color: #93a5ba;
    font-size: 12px;
}
QFrame#card {
    background-color: #161e29;
    border: 1px solid #263243;
    border-radius: 10px;
}
QFrame#subCard {
    background-color: #1b2533;
    border: 1px solid #2c3b50;
    border-radius: 8px;
}
QLabel#sectionTitle {
    font-size: 15px;
    font-weight: 600;
    color: #edf4fc;
}
QLabel#sectionEyebrow {
    font-size: 10px;
    font-weight: 700;
    color: #8fa1b8;
}
QLabel#sectionSubtitle {
    color: #92a4ba;
    font-size: 12px;
}
QLabel#metricTitle {
    color: #92a4ba;
    font-size: 11px;
    font-weight: 600;
}
QLabel#metricValue {
    color: #f5f9ff;
    font-size: 23px;
    font-weight: 700;
}
QLabel#metricSubtitle {
    color: #8295ad;
    font-size: 11px;
}
QLabel#statValue {
    color: #f5f9ff;
    font-size: 30px;
    font-weight: 700;
}
QLabel#statCaption {
    color: #a7b7ca;
    font-size: 12px;
}
QLabel#detailCaption {
    color: #90a2b8;
    font-size: 12px;
}
QLabel#detailValue {
    color: #dfe9f5;
    font-size: 12px;
}
QLabel#warningBanner {
    background-color: #3d3014;
    border: 1px solid #7a5d1d;
    color: #ffd479;
    border-radius: 6px;
    padding: 7px 9px;
    font-size: 12px;
}
QLabel#demoBadge {
    background-color: #4a2a10;
    border: 1px solid #9a5a1d;
    color: #ffcf87;
    border-radius: 9px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 700;
}
QFrame#divider {
    background-color: #263243;
    max-height: 1px;
    border: none;
}
QPushButton {
    background-color: #202c3b;
    color: #e8f0fa;
    border: 1px solid #32455c;
    border-radius: 7px;
    padding: 7px 13px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #283749;
    border-color: #456180;
}
QPushButton:pressed {
    background-color: #1a2634;
}
QPushButton:disabled {
    background-color: #161e29;
    color: #5d6d82;
    border-color: #232f3f;
}
QPushButton#actionStart {
    background-color: #15523e;
    border-color: #23755a;
    color: #c8f7e3;
}
QPushButton#actionStart:hover {
    background-color: #1a634b;
}
QPushButton#actionStop {
    background-color: #532127;
    border-color: #7a3038;
    color: #ffd3d6;
}
QPushButton#actionStop:hover {
    background-color: #66282f;
}
QPushButton#actionStart:disabled, QPushButton#actionStop:disabled {
    background-color: #161e29;
    color: #5d6d82;
    border-color: #232f3f;
}
QPushButton#refreshButton {
    padding: 5px 11px;
    font-size: 12px;
}
QProgressBar {
    background-color: #1e2938;
    border: none;
    border-radius: 5px;
    min-height: 9px;
    max-height: 9px;
}
QProgressBar::chunk {
    background-color: #4da3ff;
    border-radius: 5px;
}
QProgressBar#trainingProgress {
    min-height: 10px;
    max-height: 10px;
}
QTableWidget {
    background-color: #131b25;
    alternate-background-color: #17212d;
    border: 1px solid #263243;
    border-radius: 7px;
    gridline-color: #263243;
    color: #e1ebf6;
    font-size: 12px;
    selection-background-color: #223b56;
    selection-color: #ffffff;
}
QHeaderView::section {
    background-color: #1b2533;
    color: #9fb1c6;
    border: none;
    border-bottom: 1px solid #263243;
    padding: 6px 8px;
    font-size: 11px;
    font-weight: 600;
}
QTableWidget::item {
    padding: 5px 7px;
}
QToolTip {
    background-color: #0c1219;
    color: #eaf2fb;
    border: 1px solid #32455c;
    padding: 4px;
}
QStatusBar {
    background-color: #111821;
    color: #9cb0c7;
    border-top: 1px solid #263243;
    font-size: 12px;
}
QFrame#eventRow {
    background-color: #1a2432;
    border: 1px solid #263243;
    border-radius: 6px;
}
QLabel#eventTime {
    color: #8396ad;
    font-size: 11px;
}
QLabel#eventSource {
    color: #b9c9dc;
    font-size: 11px;
    font-weight: 600;
}
QLabel#eventMessage {
    color: #dbe6f2;
    font-size: 12px;
}
QScrollBar:vertical {
    background: transparent;
    width: 10px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: #33455b;
    border-radius: 4px;
    min-height: 30px;
}
QScrollBar::handle:vertical:hover {
    background: #455d7a;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
"""
