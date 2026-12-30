"""Which residues hold the ligand, and when: one picture for a trajectory."""
import numpy as np
import test_trajectory
from PIL import Image

from easyfilm.cli import main
from easyfilm.model.trajectory import OFTEN
from easyfilm.render import contacts

run = test_trajectory.run  # the fixture


def test_contacts_are_those_of_the_single_frames(run):
    s, lig, inter = run.load()
    n = len(s.motion.frames)
    assert not any("of the ligand" in r for r in s.motion.met)
    for x in inter:
        if x.kind == "hbond" and "of the ligand" not in x.residue:
            name = next(r for r in s.motion.met if r.endswith(str(s.resid[x.target_atoms[0]])))
            assert len(s.motion.met[name][x.kind]) >= round(x.share * n)
    rows = contacts.rows(s)
    assert rows and all(share >= OFTEN for _, _, share in rows) and [r[2] for r in rows] == sorted((r[2] for r in rows), reverse=True)
    for _, kinds, share in rows:
        assert share == len(set().union(*kinds.values())) / n


def test_a_share_is_never_rounded_to_all_or_nothing():
    assert [contacts.told(x) for x in (1, 0.997, 0.94, 0.3)] == ["all frames", "over 99% of frames", "94% of frames", "30% of frames"]


def test_the_picture(run, tmp_path):
    tmp_path /= "new"
    assert main(["make", run.structure_path, "--trajectory", run.trajectory_path, "--contacts-over-time", "--ligand-name", "Ru-dien", "-o", str(tmp_path)]) == 0
    im = Image.open(tmp_path / "3FXZ_contacts.png")
    assert im.size[0] == 3600 and round(im.info["dpi"][0]) == 300 and np.asarray(im.convert("L")).min() < 80


def test_only_for_a_trajectory(tmp_path, capsys):
    assert main(["make", "tests/data/3FXZ.pdb", "--contacts-over-time", "-o", str(tmp_path / "no")]) == 1
    assert "trajectory" in capsys.readouterr().err and not (tmp_path / "no").exists()
