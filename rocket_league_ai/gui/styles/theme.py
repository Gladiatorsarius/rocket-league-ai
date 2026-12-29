"""Single source of truth for the GUI palette and the Qt stylesheet.

Every colour the GUI draws lives in :data:`COLORS` or :data:`PALETTE`. The
stylesheet is rendered from the palette with :class:`string.Template`, so a
theme change is a one-line edit here instead of a search across three files.
"""

from __future__ import annotations

from string import Template

#: Semantic colours used by custom-painted widgets (chart, badges, bars).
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

#: Every concrete colour the stylesheet uses, named by role.
PALETTE = {
    # window and chrome
    "bg": COLORS["bg"],
    "sidebar_bg": "#111821",
    "sidebar_border": COLORS["border"],
    "title_text": "#f3f7fc",
    "subtitle_text": "#8fa1b8",
    "footer_text": "#71849c",
    # navigation
    "nav_text": "#b6c4d6",
    "nav_hover_bg": "#182331",
    "nav_hover_text": "#f0f5fb",
    "nav_checked_bg": "#1d3a57",
    "nav_checked_border": "#2f5f8c",
    "nav_checked_text": "#ffffff",
    # page and cards
    "page_title": "#f4f8fd",
    "experiment_name": "#d8e4f2",
    "card_bg": COLORS["surface"],
    "card_border": COLORS["border"],
    "sub_card_bg": COLORS["surface_alt"],
    "sub_card_border": "#2c3b50",
    "divider": COLORS["border"],
    # text roles
    "muted": COLORS["muted"],
    "text": COLORS["text"],
    "section_title": "#edf4fc",
    "section_eyebrow": "#8fa1b8",
    "section_subtitle": "#92a4ba",
    "metric_title": "#92a4ba",
    "metric_value": "#f5f9ff",
    "metric_subtitle": "#8295ad",
    "stat_value": "#f5f9ff",
    "stat_caption": "#a7b7ca",
    "detail_caption": "#90a2b8",
    "detail_value": "#dfe9f5",
    # banners and chips
    "warning_bg": "#3d3014",
    "warning_border": "#7a5d1d",
    "warning_text": COLORS["warning"],
    "demo_bg": "#4a2a10",
    "demo_border": "#9a5a1d",
    "demo_text": "#ffcf87",
    "error_bg": "#4c1f24",
    "error_border": "#8f3b42",
    "error_text": "#ffb3b8",
    # buttons
    "button_bg": "#202c3b",
    "button_text": "#e8f0fa",
    "button_border": "#32455c",
    "button_hover_bg": "#283749",
    "button_hover_border": "#456180",
    "button_pressed_bg": "#1a2634",
    "disabled_bg": COLORS["surface"],
    "disabled_text": "#5d6d82",
    "disabled_border": "#232f3f",
    "start_bg": "#15523e",
    "start_border": "#23755a",
    "start_text": "#c8f7e3",
    "start_hover_bg": "#1a634b",
    "stop_bg": "#532127",
    "stop_border": "#7a3038",
    "stop_text": "#ffd3d6",
    "stop_hover_bg": "#66282f",
    # progress, tables, status bar
    "track": "#1e2938",
    "accent": COLORS["accent"],
    "table_bg": "#131b25",
    "table_alt_bg": "#17212d",
    "table_text": "#e1ebf6",
    "table_selection_bg": "#223b56",
    "table_selection_text": "#ffffff",
    "table_header_bg": COLORS["surface_alt"],
    "table_header_text": "#9fb1c6",
    "tooltip_bg": "#0c1219",
    "tooltip_text": "#eaf2fb",
    "tooltip_border": "#32455c",
    "statusbar_bg": "#111821",
    "statusbar_text": "#9cb0c7",
    "event_row_bg": "#1a2432",
    "event_time": "#8396ad",
    "event_source": "#b9c9dc",
    "event_message": "#dbe6f2",
    "scrollbar": "#33455b",
    "scrollbar_hover": "#455d7a",
}

#: Status badge tone pairs: (background, foreground).
BADGE_TONES = {
    "neutral": ("#334155", "#e2e8f0"),
    "info": ("#1e3a5f", "#9fd0ff"),
    "good": ("#164534", "#7ef0be"),
    "warning": ("#4a3712", "#ffd479"),
    "danger": ("#4c1f24", "#ffa3a3"),
    "purple": ("#35275a", "#d0bfff"),
}

_SHEET = """
QMainWindow, QWidget#rootWindow {
    background-color: $bg;
}
QWidget {
    color: $text;
    font-size: 13px;
}
QLabel {
    background: transparent;
}
QFrame#sidebar {
    background-color: $sidebar_bg;
    border-right: 1px solid $sidebar_border;
}
QLabel#appTitle {
    font-size: 19px;
    font-weight: 700;
    color: $title_text;
}
QLabel#appSubtitle {
    font-size: 11px;
    color: $subtitle_text;
}
QLabel#navSection {
    font-size: 10px;
    font-weight: 700;
    color: $footer_text;
}
QPushButton#navButton {
    text-align: left;
    padding: 9px 12px;
    border: 1px solid transparent;
    border-radius: 7px;
    background: transparent;
    color: $nav_text;
    font-size: 13px;
}
QPushButton#navButton:hover {
    background-color: $nav_hover_bg;
    color: $nav_hover_text;
}
QPushButton#navButton:checked {
    background-color: $nav_checked_bg;
    border-color: $nav_checked_border;
    color: $nav_checked_text;
    font-weight: 600;
}
QLabel#sidebarFooter {
    color: $footer_text;
    font-size: 11px;
}
QScrollArea {
    background: transparent;
    border: none;
}
QWidget#pageRoot {
    background-color: $bg;
}
QWidget#dashboardContent {
    background: transparent;
}
QLabel#pageTitle {
    font-size: 26px;
    font-weight: 700;
    color: $page_title;
}
QLabel#experimentName {
    font-size: 17px;
    font-weight: 600;
    color: $experiment_name;
}
QLabel#pageSubtitle {
    color: $muted;
    font-size: 12px;
}
QFrame#card {
    background-color: $card_bg;
    border: 1px solid $card_border;
    border-radius: 10px;
}
QFrame#subCard {
    background-color: $sub_card_bg;
    border: 1px solid $sub_card_border;
    border-radius: 8px;
}
QLabel#sectionTitle {
    font-size: 15px;
    font-weight: 600;
    color: $section_title;
}
QLabel#sectionEyebrow {
    font-size: 10px;
    font-weight: 700;
    color: $section_eyebrow;
}
QLabel#sectionSubtitle {
    color: $section_subtitle;
    font-size: 12px;
}
QLabel#metricTitle {
    color: $metric_title;
    font-size: 11px;
    font-weight: 600;
}
QLabel#metricValue {
    color: $metric_value;
    font-size: 23px;
    font-weight: 700;
}
QLabel#metricSubtitle {
    color: $metric_subtitle;
    font-size: 11px;
}
QLabel#statValue {
    color: $stat_value;
    font-size: 30px;
    font-weight: 700;
}
QLabel#statValueEmpty {
    color: $muted;
    font-size: 16px;
    font-weight: 600;
}
QLabel#statCaption {
    color: $stat_caption;
    font-size: 12px;
}
QLabel#detailCaption {
    color: $detail_caption;
    font-size: 12px;
}
QLabel#detailValue {
    color: $detail_value;
    font-size: 12px;
}
QLabel#warningBanner {
    background-color: $warning_bg;
    border: 1px solid $warning_border;
    color: $warning_text;
    border-radius: 6px;
    padding: 7px 9px;
    font-size: 12px;
}
QLabel#errorBanner {
    background-color: $error_bg;
    border: 1px solid $error_border;
    color: $error_text;
    border-radius: 6px;
    padding: 8px 10px;
    font-size: 12px;
    font-weight: 600;
}
QLabel#demoBadge {
    background-color: $demo_bg;
    border: 1px solid $demo_border;
    color: $demo_text;
    border-radius: 9px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 700;
}
QLabel#demoChip {
    background-color: $demo_bg;
    border: 1px solid $demo_border;
    color: $demo_text;
    border-radius: 7px;
    padding: 1px 7px;
    font-size: 10px;
    font-weight: 700;
}
QFrame#divider {
    background-color: $divider;
    max-height: 1px;
    border: none;
}
QPushButton {
    background-color: $button_bg;
    color: $button_text;
    border: 1px solid $button_border;
    border-radius: 7px;
    padding: 7px 13px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: $button_hover_bg;
    border-color: $button_hover_border;
}
QPushButton:pressed {
    background-color: $button_pressed_bg;
}
QPushButton:disabled {
    background-color: $disabled_bg;
    color: $disabled_text;
    border-color: $disabled_border;
}
QPushButton#actionStart {
    background-color: $start_bg;
    border-color: $start_border;
    color: $start_text;
}
QPushButton#actionStart:hover {
    background-color: $start_hover_bg;
}
QPushButton#actionStop {
    background-color: $stop_bg;
    border-color: $stop_border;
    color: $stop_text;
}
QPushButton#actionStop:hover {
    background-color: $stop_hover_bg;
}
QPushButton#actionStart:disabled, QPushButton#actionStop:disabled {
    background-color: $disabled_bg;
    color: $disabled_text;
    border-color: $disabled_border;
}
QPushButton#refreshButton {
    padding: 5px 11px;
    font-size: 12px;
}
QProgressBar {
    background-color: $track;
    border: none;
    border-radius: 5px;
    min-height: 9px;
    max-height: 9px;
}
QProgressBar::chunk {
    background-color: $accent;
    border-radius: 5px;
}
QProgressBar#trainingProgress {
    min-height: 10px;
    max-height: 10px;
}
QTableWidget {
    background-color: $table_bg;
    alternate-background-color: $table_alt_bg;
    border: 1px solid $card_border;
    border-radius: 7px;
    gridline-color: $card_border;
    color: $table_text;
    font-size: 12px;
    selection-background-color: $table_selection_bg;
    selection-color: $table_selection_text;
}
QHeaderView::section {
    background-color: $table_header_bg;
    color: $table_header_text;
    border: none;
    border-bottom: 1px solid $card_border;
    padding: 6px 8px;
    font-size: 11px;
    font-weight: 600;
}
QTableWidget::item {
    padding: 5px 7px;
}
QListWidget {
    background-color: $table_bg;
    alternate-background-color: $table_alt_bg;
    border: 1px solid $card_border;
    border-radius: 7px;
    color: $table_text;
    font-size: 12px;
    outline: none;
    selection-background-color: $table_selection_bg;
    selection-color: $table_selection_text;
}
QListWidget::item {
    padding: 6px 8px;
}
QListWidget::item:hover {
    background-color: $table_alt_bg;
}
QListWidget::item:selected {
    background-color: $table_selection_bg;
    color: $table_selection_text;
}
QLineEdit {
    background-color: $button_bg;
    color: $button_text;
    border: 1px solid $button_border;
    border-radius: 6px;
    padding: 4px 6px;
    font-size: 12px;
    selection-background-color: $table_selection_bg;
    selection-color: $table_selection_text;
}
QLineEdit:focus {
    border-color: $button_hover_border;
}
QSpinBox, QDoubleSpinBox {
    background-color: $button_bg;
    color: $button_text;
    border: 1px solid $button_border;
    border-radius: 6px;
    padding: 4px 6px;
    font-size: 12px;
    selection-background-color: $table_selection_bg;
    selection-color: $table_selection_text;
}
QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: $button_hover_border;
}
QSpinBox:disabled, QDoubleSpinBox:disabled {
    background-color: $disabled_bg;
    color: $disabled_text;
    border-color: $disabled_border;
}
QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {
    background-color: $button_bg;
    border: 1px solid $button_border;
    width: 14px;
}
QComboBox {
    background-color: $button_bg;
    color: $button_text;
    border: 1px solid $button_border;
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 12px;
}
QComboBox:hover {
    border-color: $button_hover_border;
}
QComboBox QAbstractItemView {
    background-color: $table_bg;
    color: $table_text;
    border: 1px solid $card_border;
    selection-background-color: $table_selection_bg;
    selection-color: $table_selection_text;
}
QPlainTextEdit {
    background-color: $table_bg;
    color: $table_text;
    border: 1px solid $card_border;
    border-radius: 7px;
    padding: 6px;
    selection-background-color: $table_selection_bg;
    selection-color: $table_selection_text;
}
QToolTip {
    background-color: $tooltip_bg;
    color: $tooltip_text;
    border: 1px solid $tooltip_border;
    padding: 4px;
}
QStatusBar {
    background-color: $statusbar_bg;
    color: $statusbar_text;
    border-top: 1px solid $card_border;
    font-size: 12px;
}
QFrame#eventRow {
    background-color: $event_row_bg;
    border: 1px solid $card_border;
    border-radius: 6px;
}
QLabel#eventTime {
    color: $event_time;
    font-size: 11px;
}
QLabel#eventSource {
    color: $event_source;
    font-size: 11px;
    font-weight: 600;
}
QLabel#eventMessage {
    color: $event_message;
    font-size: 12px;
}
QScrollBar:vertical {
    background: transparent;
    width: 10px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: $scrollbar;
    border-radius: 4px;
    min-height: 30px;
}
QScrollBar::handle:vertical:hover {
    background: $scrollbar_hover;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
"""

STYLESHEET = Template(_SHEET).substitute(PALETTE)
