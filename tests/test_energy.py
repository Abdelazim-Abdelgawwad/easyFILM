"""A free energy profile of the user's, with a dot that follows the bond."""
from dataclasses import replace

import numpy as np
import pytest
import test_trajectory
from PIL import Image, ImageDraw

from easyfilm.cli import main
from easyfilm.film.timeline import build_film
from easyfilm.model.energy import load_profile
from easyfilm.model.structure import LoadError
from easyfilm.project import Project
from easyfilm.render.chart import SIZE, chart, on_glass
from easyfilm.render.job import RenderJob

run = test_trajectory.run  # the fixture


def wham(path, kT=0.616, low=2.0, high=6.0, bad=()):
    """As the program of Grossfield writes it, with the windows below."""
    x = np.linspace(low, high, 21)
    f = 6 * np.sin((x - low) * 2) ** 2 + (x - low)
    p = np.exp(-f / kT) / np.exp(-f / kT).sum()
    rows = [f"{a:f}\t{'inf' if k in bad else f'{b:f}'}\t0.01\t{c:f}\t0.0001" for k, (a, b, c) in enumerate(zip(x, f, p))]
    path.write_text("\n".join(["#Coor\t\tFree\t+/-\t\tProb\t\t+/-", *rows, "#Window\t\tFree\t+/-", "#0\t0.0\t0.0", "#1\t7.0\t0.0"]) + "\n")
    return str(path), x, f


@pytest.mark.parametrize("kT, unit", [(0.616, "kcal/mol"), (2.577, "kJ/mol"), (1.0, "")])
def test_the_unit_follows_from_the_probabilities(tmp_path, kT, unit):
    path, x, f = wham(tmp_path / "w", kT)
    e = load_profile(path)
    assert np.allclose(e.x, x, atol=1e-5) and np.allclose(e.y, f, atol=1e-5) and e.unit == unit


def test_two_columns_have_no_unit_and_a_bin_without_data_is_a_gap(tmp_path):
    (tmp_path / "t").write_text("distance energy\n3.0, 1.0\n2.0, 0.0\n\n4.0, 2.5\n5.0, 2.0\n")
    e = load_profile(str(tmp_path / "t"))
    assert e.x.tolist() == [2, 3, 4, 5] and e.y.tolist() == [0, 1, 2.5, 2] and e.unit == ""
    e = load_profile(wham(tmp_path / "w", bad=(0, 9, 20))[0])
    assert len(e.x) == 19 and np.isnan(e.y).sum() == 1


@pytest.mark.parametrize("text", ["", "no numbers here\n", "1 2\n2 3\n", "1\n2\n3\n4\n5\n"])
def test_what_is_no_profile_is_said(tmp_path, text):
    (tmp_path / "x").write_text(text)
    with pytest.raises(LoadError, match="profile"):
        load_profile(str(tmp_path / "x"))


def test_the_dot_follows_the_bond(run, tmp_path):
    s, lig, inter = loaded = run.load()
    project = replace(run, energy_path=wham(tmp_path / "w")[0])
    energy, film = project.load_energy(s, inter), build_film(run, loaded)
    a, b = (np.asarray(chart(s, inter, f.told, f.moment, 1080, energy=energy)).astype(int) for f in (next(f for f in film if f.told is not None), film[-1]))
    assert a.shape == b.shape and a.shape[0] <= SIZE[1] * 1080 and a.shape[1] <= SIZE[0] * 1080
    gold = lambda im: np.argwhere((np.abs(im[60:, :, :3] - [201, 138, 0]).max(2) < 30) & (im[60:, :, 3] > 200))[:, 1].mean()
    assert gold(b) - gold(a) > 100  # Ru-Cl goes from 2.4 to 5.4


def test_the_energy_is_named_on_its_axis_and_no_frame_is_numbered(run, tmp_path, monkeypatch):
    s, _, inter = run.load()
    texts, write = [], ImageDraw.ImageDraw.text
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", lambda pen, at, text, *a, **k: (texts.append(text), write(pen, at, text, *a, **k)))
    chart(s, inter, 0, 0, 1080, energy=load_profile(wham(tmp_path / "w")[0]))
    assert "Free energy\n(kcal/mol)" in texts and not [t for t in texts if "Frame" in t]
    chart(s, inter, 0, 0, 1080)
    assert [t for t in texts if "Frame" in t]  # there the frames are the axis


def test_a_profile_of_something_else_is_refused(run, tmp_path):
    s, _, inter = run.load()
    other = wham(tmp_path / "w", low=-3, high=1)[0]
    with pytest.raises(LoadError, match="Ru.CL"):
        replace(run, energy_path=other).load_energy(s, inter)
    assert main(["make", run.structure_path, "--trajectory", run.trajectory_path, "--energy-profile", other, "-o", str(tmp_path / "no")]) == 1
    assert not (tmp_path / "no").exists()
    still = Project("tests/data/3PTB.pdb", energy_path=other)
    with pytest.raises(LoadError, match="No bond"):
        still.load_energy(*still.load()[::2])


def test_it_is_part_of_the_project_and_of_the_film(run, tmp_path):
    project = replace(run, energy_path=wham(tmp_path / "w")[0])
    project.save(tmp_path / "p.json")
    assert Project.open(tmp_path / "p.json").energy_path == project.energy_path
    folder = lambda p: RenderJob(p, str(tmp_path), "draft").frame_dir
    before = folder(project)
    assert before != folder(run)
    wham(tmp_path / "w", high=7.0)
    assert folder(replace(project)) != before


def test_the_box_is_of_frosted_glass(run):
    s, _, inter = run.load()
    panel, at = chart(s, inter, 0, 0, 720), (700, 380)
    stripes = Image.fromarray(np.where(np.arange(1280)[None, :, None] // 12 % 2, 255, [20, 130, 120]).astype(np.uint8).repeat(720, 0))
    inside = np.s_[at[1] + 20:at[1] + panel.height - 20, at[0] + panel.width - 14:at[0] + panel.width - 4]  # nothing is written there
    glass = np.asarray(on_glass(stripes, panel, at, 1)).astype(int)
    assert glass[inside].min() > 205 and np.ptp(glass[inside], axis=1).max() < 12  # pale, and no stripes behind the words
    assert (glass[:200] == np.asarray(stripes)[:200]).all()  # the rest as it was
    assert (glass[at[1] + panel.height + 8, at[0] + 100:at[0] + 300] < np.asarray(stripes)[0, at[0] + 100:at[0] + 300]).any()  # a shadow
    assert (np.asarray(on_glass(stripes, panel, at, 0)) == np.asarray(stripes)).all()


def test_in_the_window_the_box_looks_the_same_when_the_closing_card_comes(run):
    """There the film is shown live, and from the closing card on as a finished picture."""
    from types import SimpleNamespace

    from easyfilm.app.viewer import Viewer
    from easyfilm.render.cards import Cards
    from easyfilm.render.pymol_renderer import PymolRenderer
    p, size, shown = replace(run, closing=True), (640, 360), []
    loaded = p.load()
    film = build_film(p, loaded)
    k = next(k for k, f in enumerate(film) if f.closing)
    v = SimpleNamespace(renderer=PymolRenderer(*loaded, "draft", 4, size), card=None, devicePixelRatioF=lambda: 1.0, width=lambda: size[0], height=lambda: size[1],
                        _show_picture=lambda img, at: shown.append((img, at)))
    v.renderer.glass = False  # as Viewer.load does
    Viewer.set_texts(v, True, False, "", None, Cards(p, *loaded))
    for f in film[k - 1:k + 1]:
        v.renderer._camera(f)
        v.renderer._apply(f)
        Viewer._show_chart(v, f)
    (box, (x, y)), (whole, _) = shown
    assert whole.size == size and box.width < size[0]
    off = np.abs(np.asarray(box.convert("RGB"), int) - np.asarray(whole.convert("RGB").crop((x, y, x + box.width, y + box.height)), int))
    assert np.quantile(off, 0.99) < 12


def test_the_dot_is_at_the_length_that_is_written(run, tmp_path):
    """The number changes a few times a second, to be readable; between two of them the dot must not say something else."""
    s, _, inter = run.load()
    energy = load_profile(wham(tmp_path / "w")[0])
    n = len(s.motion.xyz)
    assert all((np.asarray(chart(s, inter, k, k, 360, energy=energy)) == np.asarray(chart(s, inter, k, min(k + 3, n - 1), 360, energy=energy))).all() for k in range(0, n, 5))
