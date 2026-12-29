from __future__ import annotations

from pathlib import Path

import pytest
from rocket_league_ai.environment.training_packs import load_packs
from rocket_league_ai.gui.pages.packs import (
    FIELD_HALF_LENGTH,
    FIELD_HALF_WIDTH,
    PackDraft,
    PacksPage,
    unit_to_world,
    world_to_unit,
)


@pytest.fixture(scope="module")
def app():
    """A QApplication of its own, so this page needs no window and no game install."""
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def page(app, tmp_path: Path) -> PacksPage:
    return PacksPage(packs_path=str(tmp_path / "packs.json"))


def test_the_page_starts_from_the_packs_a_run_uses_now(page: PacksPage):
    assert [draft.name for draft in page.drafts] == ["kickoff", "ground shot", "empty goal", "air ball"]
    assert page.list.count() == 4
    assert page.save_button.isEnabled()


def test_selecting_a_pack_fills_the_form_with_its_numbers(page: PacksPage):
    page.list.setCurrentRow(1)
    draft = page.current_draft()
    assert draft is not None and draft.name == "ground shot"
    assert page.name_edit.text() == "ground shot"
    assert page.spread_spin.value() == 128
    assert page.velocity_y_spin.value() == 1000


def test_dragging_the_ball_moves_the_pack_and_the_position_fields(page: PacksPage):
    page.list.setCurrentRow(0)
    page.field.select("ball")
    page.field.move_selected_to(512.0, 1024.0)
    draft = page.current_draft()
    assert draft is not None
    assert draft.ball[:2] == (512.0, 1024.0)
    assert (page.position_x_spin.value(), page.position_y_spin.value()) == (512.0, 1024.0)


def test_dragging_the_velocity_handle_sets_the_ball_s_speed(page: PacksPage):
    page.list.setCurrentRow(0)
    page.field.set_ball_velocity(0.0, 2500.0)
    draft = page.current_draft()
    assert draft is not None
    assert draft.ball_velocity == (0.0, 2500.0, 0.0)
    assert page.velocity_y_spin.value() == 2500


def test_a_new_pack_gets_a_name_that_is_not_taken(page: PacksPage):
    page.add_pack()
    page.add_pack()
    names = [draft.name for draft in page.drafts]
    assert names[-2:] == ["new pack", "new pack 2"]


def test_duplicating_a_pack_copies_its_placements(page: PacksPage):
    page.list.setCurrentRow(1)
    page.duplicate_pack()
    copy = page.drafts[-1]
    assert copy.name == "ground shot copy"
    assert copy.ball == page.drafts[1].ball
    assert copy.opponents == page.drafts[1].opponents


def test_deleting_a_pack_removes_it_from_the_list(page: PacksPage):
    page.list.setCurrentRow(0)
    page.delete_pack()
    assert [draft.name for draft in page.drafts] == ["ground shot", "empty goal", "air ball"]
    assert page.list.count() == 3


def test_a_pack_without_a_name_cannot_be_saved_and_says_why(page: PacksPage):
    page.list.setCurrentRow(0)
    page.name_edit.setText("")
    page._on_name_edited("")
    assert not page.save_button.isEnabled()
    assert "needs a name" in page.issues_label.text()


def test_saving_writes_the_file_a_run_reads(page: PacksPage, tmp_path: Path):
    page.list.setCurrentRow(0)
    page.field.move_selected_to(0.0, 512.0)
    page.save()
    path = tmp_path / "packs.json"
    assert path.is_file()
    packs = load_packs(path)
    assert [pack.name for pack in packs] == ["kickoff", "ground shot", "empty goal", "air ball"]
    assert packs[0].ball[:2] == (0.0, 512.0)
    assert "saved 4 packs" in page.status_badge.text()


def test_a_saved_file_is_what_the_page_reloads(page: PacksPage, tmp_path: Path):
    page.add_pack()
    page.name_edit.setText("corner drill")
    page._on_name_edited("corner drill")
    page.save()
    reopened = PacksPage(packs_path=str(tmp_path / "packs.json"))
    assert reopened.drafts[-1].name == "corner drill"


def test_the_field_maps_the_corners_of_the_field_to_the_corners_of_the_drawing():
    assert world_to_unit(-FIELD_HALF_WIDTH, -FIELD_HALF_LENGTH) == (0.0, 0.0)
    assert world_to_unit(FIELD_HALF_WIDTH, FIELD_HALF_LENGTH) == (1.0, 1.0)
    x, y = unit_to_world(0.5, 0.5)
    assert (x, y) == (0.0, 0.0)


def test_a_dragged_piece_stays_inside_the_field():
    x, y = unit_to_world(-3.0, 7.0)
    assert (x, y) == (-FIELD_HALF_WIDTH, FIELD_HALF_LENGTH)


def test_a_draft_round_trips_through_a_pack():
    draft = PackDraft(name="x", teammates=[(0.0, -1024.0, 17.0)], opponents=[])
    pack = draft.to_pack()
    assert pack.teammates == ((0.0, -1024.0, 17.0),)
    assert pack.opponents == ()
    assert PackDraft.from_pack(pack).to_pack() == pack
