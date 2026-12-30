"""The picture of a reaction: before, during and after, from frames as they are in the file."""
import numpy as np
import pytest
import test_trajectory
from PIL import Image
from test_reactions import CYS, SER, changes, made
from test_trajectory import N

from easyfilm.cli import main
from easyfilm.film.timeline import _changes
from easyfilm.model.structure import LoadError
from easyfilm.render.chart import curves
from easyfilm.render.job import SummaryJob
from easyfilm.render.summary import frames_around, moments, views

run = test_trajectory.run  # the fixture


def lengths(*moves):
    _, s, lig, inter = changes(made(list(moves), noise=0.02))
    return moments(s, inter), np.array([v for _, v, _ in curves(s, inter)]), s, lig, inter


def test_a_bond_that_forms_slowly_is_shown_half_way():
    m, (v,), *_ = lengths(CYS)
    assert [t for t, _ in m] == ["Before", "During", "After"]
    a, b, c = (v[k] for _, k in m)
    assert a > 3.2 and c < 1.95 and 2.2 < b < 2.9


def test_a_jump_is_not_called_during():
    m, (v,), *_ = lengths((CYS[0], CYS[1], 30, 31))
    assert [t for t, _ in m] == ["Before", "Just after", "After"] and v[m[1][1]] < 2 and m[1][1] in (30, 31, 32)


def test_between_two_bonds_only_the_first_is_there():
    m, v, *_ = lengths((CYS[0], CYS[1], 12, 17), SER)
    assert [t for t, _ in m] == ["Before", "Between", "After"]
    k = m[1][1]
    assert sorted(v[:, k] < 2) == [False, True] and (v[:, m[2][1]] < 2).all() and (v[:, m[0][1]] > 2).all()


def test_all_that_reacts_is_in_every_panel():
    m, _, s, lig, inter = lengths(CYS, SER)
    ends = [i for k, _ in _changes(s, inter) for i in (inter[k].ligand_atoms[0], inter[k].target_atoms[0])]
    for (_, k), cam in zip(m, views(s, inter, np.eye(3), [k for _, k in m], 1.2)):
        p = cam.to_screen(s.motion.xyz[k][ends])
        assert (np.abs(p[:, 0]) < 1.2 * 0.85).all() and (np.abs(p[:, 1]) < 0.85).all()


def test_every_frame_near_the_change_is_read_as_it_is(run, monkeypatch):
    from easyfilm.model import trajectory
    monkeypatch.setattr(trajectory, "SAMPLES", 12)
    trajectory._load.cache_clear()
    s, lig, inter = run.load()
    around = frames_around(s, inter)
    s, lig, inter = run.load(around)
    trajectory._load.cache_clear()
    f = s.motion.frames
    assert {N // 2 - 1, N // 2} <= set(f.tolist()) and 12 < len(f) < N
    (_, v, _), = curves(s, inter)
    k, _ = _changes(s, inter)[0]
    a, b = inter[k].ligand_atoms[0], inter[k].target_atoms[0]
    drawn = np.linalg.norm(s.motion.xyz[:, a] - s.motion.xyz[:, b], axis=1)
    assert np.allclose(drawn, v, atol=0.01)  # what is drawn is what is written


def test_the_picture(run, tmp_path):
    tmp_path /= "new"  # made if it is not there, as for a film
    assert main(["make", run.structure_path, "--trajectory", run.trajectory_path, "--reaction-summary", "-o", str(tmp_path)]) == 0
    im = Image.open(tmp_path / "3FXZ_reaction.png")
    assert im.size[0] == 3600 and round(im.info["dpi"][0]) == 300 and len(list(tmp_path.iterdir())) == 1


def test_the_picture_uses_the_name_of_the_ligand(run, tmp_path, monkeypatch):
    from dataclasses import replace

    from easyfilm.render import summary
    seen, figure = [], summary._figure
    monkeypatch.setattr(summary, "_figure", lambda *a: seen.append(figure(*a)) or seen[-1])
    summary.summary(replace(run, ligand_name="W" * 30), str(tmp_path / "r.png"))
    fig = seen[0]
    fig.set_dpi(300)  # as saved
    fig.canvas.draw()
    for ax in fig.axes[:3]:
        name, length = (x.get_window_extent() for x in ax.texts)
        assert ax.texts[0].get_text().startswith("W" * 30 + " Ru") and name.x1 < length.x0  # does not run into the number


def test_nothing_reacts(tmp_path):
    from easyfilm.project import Project
    j = SummaryJob(Project("tests/data/3PTB.pdb"), str(tmp_path / "r.png"))
    j.start()
    r = j.wait()
    assert not r.ok and "No bond forms or breaks" in r.error and not list(tmp_path.iterdir())
    with pytest.raises(LoadError):
        moments(*(lambda s: (s[1], s[3]))(changes(made([]))))
