"""The text for the methods section of a paper."""
import test_trajectory

from easyfilm.cli import main
from easyfilm.model import cutoffs
from easyfilm.model.interactions import contact_key, partner_name
from easyfilm.model.methods import methods
from easyfilm.project import Project

run = test_trajectory.run  # the fixture


def test_it_says_what_was_done_with_the_numbers_of_the_program(monkeypatch):
    monkeypatch.setattr(cutoffs, "HBOND_DIST", 3.4)
    p = Project("tests/data/3FXZ.pdb")
    s, _, inter = loaded = p.load()
    text = methods(p, loaded)
    assert "PDB entry 3FXZ" in text and "3.4 Å" in text and "no hydrogen atoms" in text
    assert all(f"{partner_name(s, x)} ({x.distance:.2f} Å)" in text for x in inter)
    assert "trajectory" not in text and "RMSD" not in text and "halogen" not in text.lower()  # only what is there
    for n in range(1, 5):
        assert f"[{n}]" in text.split("References")[0] and f"\n[{n}] " in text
    assert "[5]" not in text


def test_a_contact_left_out_is_not_described_but_counted():
    p = Project("tests/data/3FXZ.pdb")
    s, _, inter = loaded = p.load()
    p.hidden = {contact_key(s, x) for x in inter if x.kind == "hbond"}
    text = methods(p, loaded)
    assert "hydrogen bond" not in text.lower() and f"{len(p.hidden)} further contacts" in text


def test_the_crystal_structure_has_its_rmsd():
    p = Project("tests/data/3FXZ.pdb", reference_path="tests/data/3FXZ.pdb")
    loaded = p.load()
    assert "RMSD" in (text := methods(p, loaded, p.load_reference(*loaded[:2]))) and "0.00 Å" in text


def test_a_trajectory_has_its_frames_and_shares(run):
    s, _, inter = loaded = run.load()
    text = methods(run, loaded)
    assert f"{len(s.motion.frames)} frames" in text and "MDAnalysis" in text and "30%" in text
    assert all(f"{x.distance:.2f} Å" in text and f"{x.share:.0%}" in text for x in inter)


def test_the_command_writes_it(tmp_path):
    assert main(["make", "tests/data/3PTB.pdb", "--methods", "-o", str(tmp_path)]) == 0
    assert "PDB entry 3PTB" in (tmp_path / "3PTB_methods.txt").read_text(encoding="utf-8")
