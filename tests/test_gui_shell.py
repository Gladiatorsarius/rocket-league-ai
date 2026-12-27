"""The application shell: theme coverage and a sidebar that fits the minimum window."""

from __future__ import annotations

from pathlib import Path

import pytest
from PyQt6.QtGui import QFont, QFontMetrics
from PyQt6.QtWidgets import QLabel
from rocket_league_ai.dashboard.fake_data import FakeDashboardSource
from rocket_league_ai.gui.main import NAV_LABELS, PAGE_NAMES, MainWindow
from rocket_league_ai.gui.styles.theme import STYLESHEET

#: The font size the stylesheet gives the sidebar buttons.
_NAV_FONT_PX = 13
#: Button padding and border from the stylesheet, on both sides.
_NAV_CHROME_PX = 26


@pytest.fixture
def window(qapp) -> MainWindow:
    window = MainWindow(data_source=FakeDashboardSource(), experiments_root=Path("does-not-exist"))
    window.resize(1024, 700)
    window.show()
    qapp.processEvents()
    yield window
    window.close()
    qapp.processEvents()


def test_every_widget_the_pages_use_has_a_theme_rule():
    for widget in ("QComboBox", "QPlainTextEdit", "QSpinBox", "QDoubleSpinBox", "QTableWidget"):
        assert widget in STYLESHEET, f"{widget} would render with the default light palette"


def test_sidebar_labels_fit_at_the_minimum_window_width(qapp, window: MainWindow):
    font = QFont()
    font.setPixelSize(_NAV_FONT_PX)
    metrics = QFontMetrics(font)
    for name, button in window.nav_buttons.items():
        label = button.text()
        advance = metrics.horizontalAdvance(label)
        assert advance + _NAV_CHROME_PX <= button.width(), f"{name!r} renders as {label!r} and is clipped"


def test_a_shortened_sidebar_label_keeps_the_full_page_name(window: MainWindow):
    assert window.nav_buttons["Simulation Viewer / RLViser"].text() == NAV_LABELS["Simulation Viewer / RLViser"]
    assert window.nav_buttons["Simulation Viewer / RLViser"].toolTip() == "Simulation Viewer / RLViser"
    assert set(NAV_LABELS) <= set(PAGE_NAMES)


def test_the_window_still_fits_the_minimum_size(qapp, window: MainWindow):
    assert window.minimumSizeHint().width() <= 1024
    assert window.viewer.minimumSizeHint().width() <= window.viewer.width()


def test_the_viewer_watches_the_selected_experiment(qapp, tmp_path: Path) -> None:
    """Without --experiment the viewer would otherwise say "No experiment open" forever."""
    from rocket_league_ai.config.io import create_experiment_layout
    from rocket_league_ai.config.models import ExperimentConfig
    from rocket_league_ai.gui.main import MainWindow

    experiments_root = tmp_path / "experiments"
    create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    window = MainWindow(experiments_root=experiments_root)
    window.show()
    qapp.processEvents()

    assert window.observer_service.experiment_root == (experiments_root / "baseline").resolve()
    window.show_page("Simulation Viewer / RLViser")
    window.refresh_viewer(quiet=True)
    qapp.processEvents()
    labels = [label.text() for label in window.viewer.findChildren(QLabel) if label.isVisible()]
    assert not any("No experiment open" in text for text in labels)
    window.close()


def test_an_explicit_observer_service_keeps_its_own_experiment(qapp, tmp_path: Path) -> None:
    from rocket_league_ai.config.io import create_experiment_layout
    from rocket_league_ai.config.models import ExperimentConfig
    from rocket_league_ai.gui.main import MainWindow
    from rocket_league_ai.observer.service import ObserverProcessService

    experiments_root = tmp_path / "experiments"
    create_experiment_layout(experiments_root, ExperimentConfig(name="baseline"))
    create_experiment_layout(experiments_root, ExperimentConfig(name="other"))
    watched = experiments_root / "other"
    window = MainWindow(
        experiments_root=experiments_root,
        observer_service=ObserverProcessService(experiment_root=watched),
    )
    window.show()
    qapp.processEvents()

    assert window.observer_service.experiment_root == watched.resolve()
    window.close()
