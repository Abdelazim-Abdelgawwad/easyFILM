import gc
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"
import time

import numpy as np
import pytest
import test_trajectory
from PyQt5 import QtCore, QtGui, QtTest, QtWidgets

from easyfilm.app.theme import load_fonts
from easyfilm.app.widgets import INFERRED, NUMBER
from easyfilm.app.window import Window
from easyfilm.film.scene import Camera
from easyfilm.model.interactions import contact_key
from easyfilm.render.job import JobResult

run = test_trajectory.run  # the fixture
VIEW = Camera(np.eye(3), np.array([1.0, 2, 3]), 50.0)


class FakeViewer(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.scenes, self.kept, self.loads = [], [], 0

    def load(self, *a):
        self.loads += 1

    def show_scene(self, scene, keep_camera=False):
        self.scenes.append(scene)
        self.kept.append(keep_camera)

    def camera(self):
        return VIEW

    def set_texts(self, *a):
        self.texts = a

    def set_look(self, *a):
        self.look = a


class FakeJob:
    stage, result = "drawing", None

    def __init__(self, project, out, quality):
        self.project, self.out, self.quality = project, out, quality
        FakeJob.last = self

    def start(self): pass
    def progress(self): return 30, 60
    def wait(self, timeout=None): return self.result
    def cancel(self): self.result = JobResult(False, error="Cancelled.")


class FakeSummary(FakeJob):
    stage = "drawing the picture"

    def __init__(self, project, path):
        super().__init__(project, path, None)


class FakeDiagram(FakeSummary):
    def __init__(self, project, *paths):
        super().__init__(project, paths[0])
        self.paths = paths


class FakePoses(FakeSummary):
    def __init__(self, project, path, poses):
        super().__init__(project, path)
        self.paths, self.poses = [path], poses


class FakePicture(FakeJob):
    stage = "drawing the picture"

    def __init__(self, project, path, camera, frame, size, names=False):
        super().__init__(project, path, "final")
        self.camera, self.frame, self.size, self.names = camera, frame, size, names


@pytest.fixture(scope="session")
def app():
    a = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    load_fonts()  # the widths of the real letters
    return a


def until(condition, seconds=20):
    end = time.time() + seconds
    while not condition():
        QtWidgets.QApplication.processEvents()
        assert time.time() < end, "nothing happened"
        time.sleep(0.005)


@pytest.fixture
def window(app):
    w = Window(FakeViewer(), FakeJob, FakePicture, FakeSummary, FakeDiagram, FakePoses)
    w.show()
    yield w
    w.close()


def test_the_first_page_says_who_made_the_program(window):
    texts = [w.text() for w in window.pages.widget(0).findChildren(QtWidgets.QLabel)]
    assert "Developed by Abdelazim M. A. Abdelgawwad" in texts


def opened(w, path="tests/data/3FXZ.pdb"):
    n = w.viewer.loads
    w.open(path)
    until(lambda: w.viewer.loads > n)
    return w


def click(b):
    QtTest.QTest.mouseClick(b, QtCore.Qt.LeftButton)


def row(w, number):
    m = w.contacts.model()
    return next(m.index(k, 0) for k in range(m.rowCount()) if m.index(k, 0).data(NUMBER) == number)


def key(w, k):
    return contact_key(w.loaded[0], w.loaded[2][k])


def test_options_that_do_not_apply_take_no_room(window):
    """The window opened taller than a laptop's screen."""
    assert all(w.isHidden() for w in (window.copies, window.rmsd, window.rmsd_shown, window.distances, window.name_label, window.ligand_name, window.energy_row, window.summary_button))


def test_empty_window_only_offers_to_open(window):
    assert window.open_button.isEnabled() and window.stage.currentWidget() is not window.viewer
    assert not any(b.isEnabled() for b in (window.play_button, window.final_button, window.draft_button, window.save_button, window.auto_button))


def test_open_lists_and_selects_the_ligand(window):
    opened(window)
    assert window.ligand_list.count() == 1 and window.ligand_list.currentRow() == 0
    assert window.final_button.isEnabled() and window.beads.frames == 600 and len(window.beads.beads) == 7
    assert window.viewer.scenes[-1].index == 0
    m = window.contacts.model()
    assert all(m.index(k, 0).data(INFERRED) for k in range(m.rowCount()) if m.index(k, 0).data(NUMBER) == 0)


def test_contacts_can_be_left_out(window):
    opened(window)
    window.contacts.toggle(row(window, 0))
    assert window.project.hidden == {key(window, 0)}
    until(lambda: len(window.beads.beads) == 6)
    window.contacts.setCurrentIndex(row(window, 0))
    QtTest.QTest.keyClick(window.contacts, QtCore.Qt.Key_Space)
    assert window.project.hidden == set()
    window.contacts.toggle(window.contacts.model().index(0, 0))  # the whole kind
    assert window.project.hidden == {key(window, k) for k, x in enumerate(window.loaded[2]) if x.kind == "hbond"}


def test_own_view_and_automatic_view(window):
    opened(window)
    assert not window.auto_button.isEnabled()
    click(window.view_button)
    assert window.project.user_view is VIEW and window.auto_button.isEnabled()
    until(lambda: np.allclose(window.film[420].camera.rotation, VIEW.rotation))
    click(window.auto_button)
    assert window.project.user_view is None


def test_while_a_film_is_made(window):
    opened(window)
    click(window.final_button)
    assert FakeJob.last.quality == "final" and not window.final_button.isEnabled() and not window.draft_button.isEnabled()
    assert window.cancel_button.isVisible() and "30 of 60" in window.job_note.text() and "FLL" in window.job_note.text() and window.beads.done == 0.5
    click(window.cancel_button)
    until(lambda: window.final_button.isEnabled())
    assert not window.cancel_button.isVisible() and window.job_note.text() == "Cancelled."


def test_finished_film(window):
    opened(window)
    click(window.draft_button)
    FakeJob.last.result = JobResult(True, "/x/film.mp4")
    until(lambda: window.show_button.isVisible())
    assert "/x/film.mp4" in window.job_note.text() and "All checks passed" in window.job_note.text()


def test_error_keeps_the_old_structure(window, tmp_path):
    opened(window)
    before = window.loaded
    window.open(str(tmp_path / "missing.pdb"))
    until(lambda: window.note.property("wrong"))
    assert "missing.pdb" in window.note.text() and window.loaded is before and window.final_button.isEnabled()


def test_no_ligand(window, apo_path):
    window.open(apo_path)
    until(lambda: window.note.property("wrong"))
    assert "No ligand found" in window.note.text() and not window.final_button.isEnabled()


def test_other_versions_and_named_residue(window):
    opened(window, "tests/data/5GWI.pdb")
    assert window.ligand_list.count() == 4
    n = window.viewer.loads
    window.ligand_list.setCurrentRow(1)
    until(lambda: window.viewer.loads > n)
    assert window.loaded[1].label == window.ligands[1].label and window.ligand_list.currentRow() == 1
    window.other.setText("nonsense")
    QtTest.QTest.keyClick(window.other, QtCore.Qt.Key_Return)
    assert window.note.property("wrong")


def test_playing_and_dragging(window):
    opened(window)
    window.beads._choose(0)
    click(window.play_button)
    until(lambda: window.beads.frame > 5)
    assert window.play_button.text() == "Pause"
    window.beads._choose(300)
    assert window.play_button.text() == "Play" and window.viewer.scenes[-1].index == 300
    QtTest.QTest.keyClick(window.beads, QtCore.Qt.Key_End)
    assert window.beads.frame == 599


def test_length_and_saved_project(window, tmp_path):
    opened(window)
    window.length.setValue(10)
    until(lambda: window.beads.frames == 300)
    window.contacts.toggle(row(window, 2))
    window.project.save(tmp_path / "p.json")
    opened(window, str(tmp_path / "p.json"))
    assert window.length.value() == 10 and window.project.hidden == {key(window, 2)} and len(window.beads.beads) == 6


def test_no_ligand_leaves_a_way_on(window):
    """The calcium of 3PTB is not offered, but can be named, also when nothing else was found."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "ion.pdb")
        with open(path, "w") as f:
            f.writelines(l for l in open("tests/data/3PTB.pdb") if " BEN " not in l and not l.startswith("CONECT"))
        window.open(path)
        until(lambda: window.note.property("wrong"))
        assert window.other.isVisible() and window.other.isEnabled() and not window.final_button.isEnabled()
        window.other.setText("A:480")
        QtTest.QTest.keyClick(window.other, QtCore.Qt.Key_Return)
        until(lambda: window.viewer.loads == 1)
        assert window.final_button.isEnabled()


def test_the_last_file_opened_wins(window):
    window.open("tests/data/5GWI.pdb")
    window.open("tests/data/3PTB.pdb")
    until(lambda: not window.works)
    assert window.title.text() == "3PTB" and window.viewer.loads == 1


def test_a_film_of_the_old_structure_is_dropped(window, monkeypatch):
    import easyfilm.app.window as module
    opened(window)
    slow, real = [], module.build_film

    def build(project, *a):
        if "3FXZ" in project.structure_path:
            slow.append(1)
            time.sleep(1.5)
        return real(project, *a)
    monkeypatch.setattr(module, "build_film", build)
    window.length.setValue(12)
    until(lambda: slow)
    opened(window, "tests/data/3PTB.pdb")
    until(lambda: not window.works)
    assert window.beads.frames == 600 and len(window.beads.beads) == len(window.loaded[2])


def test_errors_and_the_other_film_stay_apart_while_drawing(window, tmp_path):
    opened(window)
    click(window.draft_button)
    window.open(str(tmp_path / "missing.pdb"))
    until(lambda: window.note.property("wrong"))
    window._look_at_job()
    assert "missing.pdb" in window.note.text()
    opened(window, "tests/data/3PTB.pdb")
    window._look_at_job()
    assert window.beads.done is None and "FLL" in window.job_note.text()


def test_a_turned_view_is_kept_when_a_contact_is_left_out(window):
    opened(window)
    window._viewer_moved()
    window.contacts.toggle(row(window, 0))
    until(lambda: len(window.beads.beads) == 6)
    assert window.viewer.kept[-1]


def test_docked_pose_and_crystal_structure(window, tmp_path):
    from test_reference import pose, protein_only
    protein, docked = protein_only(tmp_path / "protein.pdb"), pose(tmp_path / "pose.pdb", lambda x: x + [0, 0.6, 0.8])
    window.open(protein)
    until(lambda: window.note.property("wrong"))
    assert "docked pose" in window.note.text() and window.pose_row.isVisible() and not window.reference_row.button.isEnabled()
    window.set_pose(docked)
    until(lambda: window.viewer.loads == 1)
    assert window.final_button.isEnabled() and "pose.pdb" in window.pose_row.name.text()
    window.set_reference("tests/data/3FXZ.pdb")
    until(lambda: window.viewer.loads == 2)
    assert "1.00 Å" in window.rmsd.text() and window.viewer.scenes[-1].opacity["reference"] == 0 and window.film[-1].opacity["reference"] == 1
    click(window.rmsd_shown)
    assert window.project.show_rmsd and window.viewer.texts[1] and window.viewer.scenes[-1].opacity["reference"] == 1  # seen at once
    window.set_reference("tests/data/3PTB.pdb")
    until(lambda: window.note.property("wrong"))
    assert window.project.reference_path.endswith("3FXZ.pdb")  # what was there stays
    click(window.reference_row.remove)
    until(lambda: window.viewer.loads == 3)
    assert not window.project.reference_path and not window.rmsd.isVisible()


def test_a_contact_left_out_survives_a_new_reference(window):
    opened(window)
    window.contacts.toggle(row(window, 0))
    window.set_reference("tests/data/3FXZ.pdb")
    until(lambda: window.viewer.loads == 2)
    assert window.project.hidden == {key(window, 0)} and "0.00 Å" in window.rmsd.text()


def test_the_user_chooses_how_protein_and_ligand_look(window):
    opened(window)
    assert window.viewer.look == ("porcelain", "licorice", "violet")
    for box, k in ((window.protein_look, 1), (window.ligand_look, 2), (window.ligand_color, 1)):
        box.setCurrentIndex(k)
        box.activated.emit(k)
    assert (window.project.protein_look, window.project.ligand_look, window.project.ligand_color) == ("glass", "spheres", "dark") == window.viewer.look
    window.set_pose("tests/data/missing.pdb")
    until(lambda: window.note.property("wrong"))
    assert window.project.ligand_look == "spheres" and window.project.ligand_color == "dark"


def test_the_glass_surface_is_there_at_once_and_the_users_view_stays(window):
    opened(window)
    k = window.protein_look.findText("Glass surface")
    window._viewer_moved()
    window.protein_look.setCurrentIndex(k)
    window.protein_look.activated.emit(k)
    assert window.viewer.scenes[-1].opacity["surface"] > 0 and window.viewer.kept[-1]


def test_a_topology_asks_for_its_trajectory(window, monkeypatch):
    opened(window)
    until(lambda: not window.works)
    monkeypatch.setattr(window, "_ask_file", lambda *a: ["", ""])
    window.open("run.parm7")
    assert window.note.property("wrong") and not window.works
    monkeypatch.setattr(window, "_ask_file", lambda *a: ["run.nc", ""])
    seen = []
    monkeypatch.setattr(window, "_read", seen.append)
    monkeypatch.setattr(window, "_open_work", lambda f: f())
    window.open("run.parm7")
    assert (seen[0].structure_path, seen[0].trajectory_path) == ("run.parm7", "run.nc")


def test_a_contact_goes_and_comes_back_at_once(window):
    """It used to wait for the whole film to be planned again: some seconds in which nothing seemed to happen."""
    opened(window)
    for there in (False, True):
        window.contacts.toggle(row(window, 1))
        last = window.viewer.scenes[-1]
        assert (1 in last.interactions) is there and last.index == 420
        assert (("A", "345") in last.partners) is there and len(window.beads.beads) == 6 + there


def test_leaving_out_a_contact_shows_the_contacts(window):
    opened(window)
    window.beads._choose(0)
    window.contacts.toggle(row(window, 0))
    assert window.viewer.scenes[-1].index == 420
    window.beads._choose(0)
    window._viewer_moved()  # but a view the user has turned stays
    window.contacts.toggle(row(window, 0))
    assert window.viewer.scenes[-1].index == 0 and window.viewer.kept[-1]


def test_a_late_plan_does_not_bring_a_contact_back(window):
    opened(window)
    window._make_film()  # a plan with every contact is on its way
    window.contacts.toggle(row(window, 0))
    n = len(window.viewer.scenes)
    until(lambda: not window.works and not window.rebuild.isActive())
    assert all(0 not in s.interactions for s in window.viewer.scenes[n - 1:])


def test_a_picture_of_what_is_seen(window, monkeypatch, tmp_path):
    assert not window.picture_button.isEnabled()
    opened(window)
    path = str(tmp_path / "figure.png")
    monkeypatch.setattr(window, "_ask_file", lambda *a: [path[:-4], ""])
    window.contacts.toggle(row(window, 0))
    click(window.picture_button)
    j = FakeJob.last
    assert (j.out, j.camera, j.frame) == (path, VIEW, 420) and j.project.hidden == {key(window, 0)}
    v = window.viewer
    assert max(j.size) == 3600 and abs(j.size[0] / j.size[1] - v.width() / v.height()) < 0.01
    assert not window.picture_button.isEnabled() and window.cancel_button.isVisible() and window.beads.done is None
    j.result = JobResult(True, picture=path)
    until(lambda: window.show_button.isVisible())
    assert window.show_button.text() == "Show the picture" and window.job_note.text() == f"Saved {path}" and window.last_film == path


def test_a_reaction_summary_only_where_something_reacts(window, monkeypatch, tmp_path):
    opened(window)
    assert window.summary_button.isHidden()
    window.summary_button.show()  # as with a trajectory in which a bond changes
    monkeypatch.setattr(window, "_ask_file", lambda *a: [str(tmp_path / "r"), ""])
    click(window.summary_button)
    assert isinstance(FakeJob.last, FakeSummary) and FakeJob.last.out == str(tmp_path / "r.png") and not window.summary_button.isEnabled()
    FakeJob.last.result = JobResult(True, picture=FakeJob.last.out)
    until(lambda: window.show_button.isVisible())
    assert window.last_film == FakeJob.last.out


def finish(job):
    for path in job.paths:
        QtGui.QImage(60, 40, QtGui.QImage.Format_RGB32).save(path, "PNG")
    job.result = JobResult(True, picture=job.paths[0])


@pytest.mark.parametrize("typed, chosen, saved", [("d", "PNG pictures (*.png)", "d.png"), ("d", "SVG (*.svg)", "d.svg"), ("d.pdf", "PNG pictures (*.png)", "d.pdf")])
def test_the_2d_diagram_is_shown_and_saved_as_the_kind_chosen(window, monkeypatch, tmp_path, typed, chosen, saved):
    opened(window)
    click(window.diagram_button)
    j = FakeJob.last
    assert isinstance(j, FakeDiagram) and j.project is window.project and not window.diagram_button.isEnabled()
    assert [os.path.splitext(p)[1] for p in j.paths] == [".png", ".pdf", ".svg"]
    finish(j)
    until(lambda: window.preview is not None and window.preview.isVisible())
    assert window.last_film is None  # it is in no place of the user's yet
    monkeypatch.setattr(window, "_ask_file", lambda *a: [str(tmp_path / typed), chosen])
    click(window.preview.save_button)
    assert [p.name for p in tmp_path.iterdir()] == [saved]
    window.preview.close()


def test_a_running_job_does_not_widen_the_window(window):
    opened(window)
    before = window.minimumSizeHint().width()
    click(window.draft_button)
    QtWidgets.QApplication.processEvents()
    assert window.minimumSizeHint().width() <= before <= 1340  # a laptop has 1366


def test_the_shape_of_the_film(window):
    opened(window)
    until(lambda: window.film)
    before, wide = window.viewer.width(), window.film[-1].camera.distance
    window._viewer_moved()
    window.shape.setCurrentIndex(1)
    window.shape.activated.emit(1)
    assert window.project.shape == "tall" and window.viewer.width() == before  # a wide film in a narrow frame would look cut
    until(lambda: window.viewer.width() < before)
    assert window.film[-1].camera.distance > wide and not window.viewer.kept[-1]  # the film of this shape, not the view of before
    assert abs(window.viewer.width() / window.viewer.height() - 9 / 16) < 0.01
    until(lambda: not window.works and not window.rebuild.isActive())
    window.set_pose("")
    until(lambda: not window.works)
    assert window.project.shape == "tall" and window.shape.currentIndex() == 1


def test_a_view_belongs_to_the_shape_it_was_chosen_in(window):
    opened(window)
    until(lambda: window.film)
    window.shape.setCurrentIndex(2)
    window.shape.activated.emit(2)
    until(lambda: not window.works and not window.rebuild.isActive())
    window.use_view()
    assert window.project.view_shape == "square"


def test_open_by_pdb_code(window, monkeypatch):
    monkeypatch.setattr("easyfilm.app.window.fetch", lambda code: {"3fxz": "tests/data/3FXZ.pdb"}[code])
    QtTest.QTest.keyClicks(window.code, "3fxz")
    QtTest.QTest.keyClick(window.code, QtCore.Qt.Key_Return)
    until(lambda: window.film)
    assert window.title.text() == "3FXZ"


def test_a_wrong_pdb_code_is_told(window):
    window.code.setText("abc")
    click(window.code_button)
    until(lambda: "is not a PDB code" in window.start_note.text())


def test_docked_poses_side_by_side(window, monkeypatch):
    opened(window)
    monkeypatch.setattr(window, "_ask_file", lambda *a: ["a_pose1.pdb", "a_pose2.pdb", ""])
    window.ask_poses()
    assert isinstance(FakeJob.last, FakePoses) and FakeJob.last.poses == ["a_pose1.pdb", "a_pose2.pdb"]
    assert not window.poses_action.isEnabled()
    finish(FakeJob.last)
    until(lambda: window.preview is not None and window.preview.isVisible())
    window.preview.close()


def test_the_ligand_is_named_where_a_length_is_told(window, run, tmp_path):
    opened(window)
    assert window.ligand_name.isHidden()
    run.save(tmp_path / "p.json")
    opened(window, str(tmp_path / "p.json"))
    assert window.ligand_name.isVisible() and window.ligand_name.text() == "" and "FLL" in window.ligand_name.placeholderText()
    QtTest.QTest.keyClicks(window.ligand_name, " Ru-dien ")
    QtTest.QTest.keyClick(window.ligand_name, QtCore.Qt.Key_Return)
    assert window.project.ligand_name == window.viewer.texts[2] == window.ligand_name.text() == "Ru-dien"
    window.ligand_name.setText("Ru\u207a")
    QtTest.QTest.keyClick(window.ligand_name, QtCore.Qt.Key_Return)
    assert window.project.ligand_name == window.ligand_name.text() == "Ru-dien" and "\u207a" in window.note.text()
    window._switch(window.project.ligand_label, "")  # another ligand is not called the same
    until(lambda: not window.reading)
    assert window.project.ligand_name == window.ligand_name.text() == ""


def test_no_ligand_leaves_nothing_to_choose(window, apo_path):
    window.open(apo_path)
    until(lambda: window.note.property("wrong"))
    assert not window.protein_look.isEnabled() and not window.ligand_look.isEnabled()


def test_an_existing_file_is_not_replaced_without_asking(window, monkeypatch, tmp_path):
    opened(window)
    old = tmp_path / "mine.json"
    old.write_text("precious")
    monkeypatch.setattr(window, "_ask_file", lambda *a: [str(old)[:-5], ""])
    for answer, kept in ((False, True), (True, False)):
        monkeypatch.setattr(window, "_yes", lambda *a: answer)
        window.ask_save()
        assert (old.read_text() == "precious") is kept


def test_a_picture_right_after_a_new_length_shows_the_same_moment(window, monkeypatch, tmp_path):
    opened(window)
    window._go_to(len(window.film) - 1)
    monkeypatch.setattr(window, "_ask_file", lambda *a: [str(tmp_path / "a.png"), ""])
    window.length.setValue(8)
    window.ask_picture()
    assert FakeJob.last.frame == 8 * 30 - 1


def test_nothing_can_be_changed_while_a_file_is_read(window):
    """The new structure comes with the choices made when its reading began; later ones would be lost."""
    opened(window)
    choices = window.length, window.contacts, window.protein_look, window.ligand_look, window.ligand_color, window.view_button
    assert all(w.isEnabled() for w in choices)
    n = window.viewer.loads
    window.set_reference("tests/data/3FXZ.pdb")
    assert not any(w.isEnabled() for w in choices)
    until(lambda: window.viewer.loads > n)
    assert all(w.isEnabled() for w in choices)
    window.open("no such file.pdb")
    until(lambda: window.note.property("wrong"))
    assert all(w.isEnabled() for w in choices)


def test_a_long_film_keeps_its_length(window, tmp_path):
    from easyfilm.project import Project
    Project(os.path.abspath("tests/data/3FXZ.pdb"), length_s=150.0).save(tmp_path / "p.json")
    opened(window, str(tmp_path / "p.json"))
    assert window.length.value() == 150


def test_a_trajectory_opened_alone_asks_for_its_topology(window):
    works = len(window.works)
    window.open("/somewhere/all.dcd")
    assert "topology" in window.start_note.text() and len(window.works) == works


def test_a_click_shows_a_residue_and_hides_it_again(window):
    opened(window)
    s, lig, inter = window.loaded
    touched = {(s.chain[i], s.resid[i]) for x in inter for i in x.target_atoms}
    free = next(i for i in np.flatnonzero(s.kind == "protein") if (s.chain[i], s.resid[i]) not in touched)
    r = str(s.chain[free]), str(s.resid[free])
    for there in (True, False):
        window._residue_picked(free)
        assert (":".join(r) in window.project.picked) is there
        assert (r in window.viewer.scenes[-1].partners) is there and f"{s.resname[free]}{r[1]}" in window.note.text()
    window._residue_picked(lig.atoms[0])
    assert "ligand" in window.note.text() and not window.project.picked
    window._residue_picked(next(i for x in inter for i in x.target_atoms))
    assert "Å" in window.note.text() and not window.project.picked


def test_an_amino_acid_can_be_chosen(window):
    opened(window, "tests/data/3PTB.pdb")
    window.other.setText("A:189")
    QtTest.QTest.keyClick(window.other, QtCore.Qt.Key_Return)
    until(lambda: window.viewer.loads == 2)
    s, lig, inter = window.loaded
    drug = next(i for x in inter for i in x.target_atoms if s.resname[i] == "BEN")
    window._residue_picked(drug)
    assert "ASP" in lig.label and "2.87 Å" in window.note.text()


def test_a_picture_with_names(window, monkeypatch, tmp_path):
    opened(window)
    monkeypatch.setattr(window, "_ask_file", lambda *a: [str(tmp_path / "a.png"), ""])
    window.names.setChecked(True)
    window.ask_picture()
    assert FakeJob.last.names


def test_a_profile_and_the_contacts_over_time_are_offered_with_a_trajectory(window, run, tmp_path, monkeypatch):
    from test_energy import wham
    opened(window)
    table, over_time, text = window.contacts_button.menu().actions()
    assert window.energy_row.isHidden() and window.contacts_button.isVisible() and not over_time.isVisible()
    monkeypatch.setattr(window, "_ask_file", lambda *a: [str(tmp_path / "m"), ""])
    text.trigger()
    assert "PDB entry 3FXZ" in (tmp_path / "m.txt").read_text(encoding="utf-8")
    run.save(tmp_path / "p.json")
    opened(window, str(tmp_path / "p.json"))
    assert window.energy_row.isVisible() and over_time.isVisible()
    window.set_energy(wham(tmp_path / "bad", low=-3, high=1)[0])
    assert window.note.property("wrong") and window.project.energy_path == "" and window.viewer.texts[3] is None
    window.set_energy(wham(tmp_path / "w")[0])
    assert window.project.energy_path == str(tmp_path / "w") and window.viewer.texts[3].unit == "kcal/mol" and window.energy_row.remove.isVisible()
    window.set_energy("")
    assert window.project.energy_path == "" and window.viewer.texts[3] is None
    monkeypatch.setattr(window, "_ask_file", lambda *a: [str(tmp_path / "c"), ""])
    over_time.trigger()
    assert (tmp_path / "c.png").stat().st_size > 10000


def test_a_pdb_code_is_typed_in_the_window(window, monkeypatch):
    """A small window of its own flickers on some desktops, such as Linux windows on Windows."""
    w, asked = window, []
    monkeypatch.setattr(w, "open_code", asked.append)
    w.pages.setCurrentIndex(1)
    assert not w.new_code.isVisible()
    w.ask_code()
    assert w.new_code.isVisible() and w.new_code.window() is w
    QtTest.QTest.keyClicks(w.new_code, "3fxz")
    QtTest.QTest.keyClick(w.new_code, QtCore.Qt.Key_Return)
    assert asked == ["3fxz"] and not w.new_code.isVisible()
    w.ask_code()
    assert w.new_code.text() == ""
    QtTest.QTest.keyClick(w.new_code, QtCore.Qt.Key_Return)
    assert asked == ["3fxz"] and not w.new_code.isVisible()  # nothing typed, nothing opened
    w.ask_code()
    QtTest.QTest.keyClicks(w.new_code, "3ptb")
    QtTest.QTest.mouseClick(w.new_code_button, QtCore.Qt.LeftButton)
    assert asked == ["3fxz", "3ptb"] and not w.new_code.isVisible()


def test_the_title_and_the_closing_card_are_written_in_the_window(window):
    w = opened(window)
    click(w.cards_button)
    assert w.title_edit.isVisible() and not w.contacts.isVisible() and w.heading_edit.placeholderText() == "What holds the ligand"
    n = len(w.film)
    w.title_edit.setText("A kinase")
    w.title_edit.editingFinished.emit()
    until(lambda: w.film[0].title == 1)
    assert w.project.title == "A kinase" and w.beads.frame == 0 and len(w.film) == n and w.viewer.texts[4].p.title == "A kinase"
    w.author_edit.setText("Me")
    w.author_edit.editingFinished.emit()
    until(lambda: len(w.film) > n)
    assert w.project.author == "Me" and w.closing_box.isChecked() and w.beads.frame == len(w.film) - 1 and w.film[-1].closing == 1
    w.made_box.click()
    assert not w.project.made_with
    w.closing_box.click()
    until(lambda: len(w.film) == n)
    assert w.project.author == "Me"  # still there when the card comes back
    click(w.cards_done)
    assert w.contacts.isVisible() and not w.title_edit.isVisible()


def test_what_the_letters_lack_is_said_and_not_kept(window):
    w = opened(window)
    click(w.cards_button)
    w.title_edit.setText("\u4e2d")
    w.title_edit.editingFinished.emit()
    assert w.note.property("wrong") and w.project.title == "" and w.title_edit.text() == ""


def test_the_words_stay_with_another_pose(window):
    w = opened(window)
    w.project.title, w.project.closing = "T", True
    n = w.viewer.loads
    w.set_pose("tests/data/3PTB.pdb")
    until(lambda: w.viewer.loads > n or w.note.property("wrong"))
    assert w.project.title == "T" and w.project.closing


def test_the_window_keeps_its_size_when_the_page_of_the_cards_opens_and_closes(window):
    w = opened(window)
    size = w.size()
    for b in (w.cards_button, w.cards_done):
        click(b)
        QtTest.QTest.qWait(50)
        assert w.size() == size


def test_the_distances_of_the_contacts_are_set_in_the_window(window):
    w = opened(window)
    size, usual = w.size(), len(w.loaded[2])
    click(w.limits_button)
    assert w.limit_boxes["hbond"].isVisible() and not w.contacts.isVisible() and w.limit_boxes["hbond"].value() == 3.5
    w.limit_boxes["hbond"].setValue(2.8)
    n = w.viewer.loads
    click(w.limits_done)
    until(lambda: w.viewer.loads > n)
    assert w.project.limits == {"hbond": 2.8} and len(w.loaded[2]) < usual and w.contacts.isVisible() and len(w.film[-1].interactions) == len(w.loaded[2])
    assert w.size() == size
    click(w.limits_button)
    assert w.limit_boxes["hbond"].value() == 2.8
    click(w.limits_usual)
    assert w.limit_boxes["hbond"].value() == 3.5
    click(w.limits_done)
    until(lambda: w.viewer.loads > n + 1)
    assert w.project.limits == {} and len(w.loaded[2]) == usual
    click(w.limits_button)
    click(w.limits_done)
    assert not w.reading  # nothing changed, so nothing is read again


def test_a_hidden_contact_beyond_the_new_distance_is_no_warning(window):
    w = opened(window)
    s, _, inter = w.loaded
    far = max((x for x in inter if x.kind == "hbond"), key=lambda x: x.distance)
    w._hidden({inter.index(far)})
    n = w.viewer.loads
    w.set_limits({"hbond": 2.8})
    until(lambda: w.viewer.loads > n)
    assert not w.note.property("wrong") and w.project.hidden == set()


def test_the_distances_stay_with_another_pose(window):
    w = opened(window)
    w.project.limits = {"hbond": 2.8}
    n = w.viewer.loads
    w.set_pose("tests/data/3PTB.pdb")
    until(lambda: w.viewer.loads > n or w.note.property("wrong"))
    assert w.project.limits == {"hbond": 2.8}


def test_a_box_for_files_is_inside_the_window(window, tmp_path):
    """In a window of its own it came up behind the program."""
    opened(window)
    (tmp_path / "crystal.pdb").write_text("x")
    seen = []

    def choose():
        box = window.asking
        seen.append((box.isWindow(), box.isVisible(), window.isAncestorOf(box), len([w for w in QtWidgets.QApplication.topLevelWidgets() if w.isVisible()])))
        window._enable()  # work that ends meanwhile must not take it away
        seen.append(box.isVisible())
        box.setDirectory(str(tmp_path))
        box.findChild(QtWidgets.QLineEdit).setText("crystal.pdb")
        box.accept()
    chosen = []
    QtCore.QTimer.singleShot(50, choose)
    window._ask_extra("Crystal structure", chosen.append)
    assert seen == [(False, True, True, 1), True] and chosen == [str(tmp_path / "crystal.pdb")]
    assert window.pages.currentIndex() == 1 and window.asking is None and window.pages.count() == 2
    QtCore.QTimer.singleShot(50, lambda: QtTest.QTest.keyClick(window.asking, QtCore.Qt.Key_Escape))
    window._ask_extra("Crystal structure", chosen.append)
    assert len(chosen) == 1
    for button, answer in ((QtWidgets.QMessageBox.Yes, True), (QtWidgets.QMessageBox.No, False)):
        QtCore.QTimer.singleShot(50, lambda: click(window.asking.button(button)))
        assert window._yes("Save", "Replace it?") is answer


@pytest.mark.parametrize("wait", (True, False))
def test_after_the_cards_the_film_is_at_its_beginning(window, wait):
    """Also when the film with the new words is still being planned."""
    w = opened(window)
    click(w.cards_button)
    w.closing_box.click()
    if wait:
        until(lambda: w.film[-1].closing == 1 and w.beads.frame == len(w.film) - 1)
    click(w.cards_done)
    until(lambda: w.film[-1].closing == 1 and not w.works and w.then is None)
    assert w.beads.frame == 0 and w.viewer.scenes[-1].index == 0 and w.details.isVisible()


def test_nothing_is_cleaned_up_while_a_file_is_read(window):
    """The clean-up of Python in that thread frees parts of the window while Qt uses them: a crash, now and then."""
    seen = []
    for _ in range(2):
        window._work(lambda: seen.append(gc.isenabled()) or time.sleep(0.05), lambda _: None)
    until(lambda: len(seen) == 2 and not window.works)
    assert seen == [False, False] and gc.isenabled()
