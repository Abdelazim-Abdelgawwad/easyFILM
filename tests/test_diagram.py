"""The 2D picture of a ligand and its contacts."""
import itertools
import multiprocessing
import os
import signal

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from easyfilm.cli import main
from easyfilm.model.interactions import contact_key
from easyfilm.model.skeleton import Skeleton, skeleton
from easyfilm.project import Project
from easyfilm.render.diagram import ATOM, LARGEST, SMALLEST, WIDEST, Contact, _Pen, _Places, diagram
from easyfilm.render.flat import crossing, lay_flat
from easyfilm.render.job import DiagramJob


def made(elements, xyz, bonds, hydrogens=None):
    return Skeleton(list(elements), np.array(xyz, float), sorted(bonds), hydrogens or {}, hydrogens is not None)


def benzene():
    t = np.radians(60 * np.arange(6))
    return made("CCCCCC", np.c_[1.39 * np.cos(t), 1.39 * np.sin(t), 0 * t], [tuple(sorted((k, (k + 1) % 6))) for k in range(6)], dict.fromkeys(range(6), 1))


def test_double_bonds_follow_from_the_valences():
    o = benzene().orders()
    assert list(o.values()) == [2, 2, 2] and len({i for b in o for i in b}) == 6
    # an acetate on a metal: C=O is the oxygen that is free, whatever the lengths in the file say
    acetate = made(["C", "C", "O", "O", "Fe"], [[0, 0, 0], [1.5, 0, 0], [2.1, 1.05, 0], [2.1, -1.09, 0], [3.9, 1.3, 0]], [(0, 1), (1, 2), (1, 3), (2, 4)], {0: 3})
    assert acetate.orders() == {(1, 3): 2}
    # nitric oxide and carbon monoxide on ruthenium
    bound = made(["Ru", "N", "O", "C", "O"], [[0, 0, 0], [1.75, 0, 0], [2.95, 0, 0], [0, 1.87, 0], [0, 3.03, 0]], [(0, 1), (1, 2), (0, 3), (3, 4)], {})
    assert bound.orders() == {(1, 2): 2, (3, 4): 3}


def test_nitro_and_ammonium():
    nitro = made("CNOO", [[0, 0, 0], [1.47, 0, 0], [2.05, 1.07, 0], [2.05, -1.07, 0]], [(0, 1), (1, 2), (1, 3)], {0: 3})
    assert list(nitro.orders().values()) == [2] and nitro.charged[1] == "+" and sorted(nitro.charged) in ([1, 2], [1, 3])
    methyls = [[1.5, 0, 0], [-0.5, 1.41, 0], [-0.5, -0.7, 1.22], [-0.5, -0.7, -1.22]]
    ammonium = made("NCCCC", [[0, 0, 0], *methyls], [(0, k) for k in range(1, 5)], dict.fromkeys(range(1, 5), 3))
    assert ammonium.orders() == {} and ammonium.charged == {0: "+"}


@pytest.mark.parametrize("name", ["3FXZ", "5GWI"])
def test_rings_are_regular_and_no_bond_crosses_another(name):
    s, lig, _ = Project(f"tests/data/{name}.pdb").load()
    k = skeleton(s, lig)
    flat = lay_flat(k)
    for ring in k.rings:
        p = flat.xy[ring]
        sides = np.linalg.norm(p - np.roll(p, 1, 0), axis=1)
        if not any(k.metal(i) for i in ring):
            assert np.ptp(sides) < 0.12 and np.ptp(np.linalg.norm(p - p.mean(0), axis=1)) < 0.12
        else:  # on one circle, its two metal bonds equal
            m = next(n for n, i in enumerate(ring) if k.metal(i))
            assert abs(sides[m] - sides[(m + 1) % len(ring)]) < 0.15
    for a, b in itertools.combinations(k.bonds, 2):
        assert set(a) & set(b) or not crossing(*flat.xy[list(a + b)])
    apart = np.linalg.norm(flat.xy[:, None] - flat.xy[None], axis=2)[np.triu_indices(len(flat.xy), 1)]
    assert apart.min() > 1.0


def test_two_metals_and_a_ring_bound_by_its_face():
    ring = lambda x: [[x, 1.2 * np.cos(t), 1.2 * np.sin(t)] for t in np.radians(72 * np.arange(5))]
    bonds = [(a + o, b + o) for o in (1, 6) for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (0, 4))]
    ferrocene = made(["Fe", *"CCCCCCCCCC"], [[0, 0, 0], *ring(1.65), *ring(-1.65)], bonds + [(0, k) for k in range(1, 11)], dict.fromkeys(range(1, 11), 1))
    assert sorted(map(len, ferrocene.faces.values())) == [5, 5] and len(ferrocene.bonds) == 12  # one bond to each middle
    assert not ferrocene.orders()
    flat = lay_flat(ferrocene)
    (a, b) = ferrocene.faces
    u, v = flat.xy[a] - flat.xy[0], flat.xy[b] - flat.xy[0]
    assert u @ v < 0  # on two sides
    two = made(["Pt", "Cl", "Cl", "Pt", "O", "O"], [[0, 0, 0], [1.6, 1.6, 0], [1.6, -1.6, 0], [3.2, 0, 0], [-1.4, 1.4, 0], [4.6, 1.4, 0]], [(0, 1), (0, 2), (1, 3), (2, 3), (0, 4), (3, 5)], {})
    p = lay_flat(two).xy
    assert np.linalg.norm(p[0] - p[3]) > 2


def test_picture_in_every_format_and_readable(tmp_path):
    s, lig, inter = Project("tests/data/3FXZ.pdb").load()
    made = diagram(s, lig, inter, range(len(inter)), str(tmp_path / "a.png"))
    im = Image.open(tmp_path / "a.png")
    assert round(im.info["dpi"][0]) == 600 and im.width <= WIDEST * 600 + 2
    assert min(made.sizes) >= SMALLEST  # points, in print
    for kind, start in (("pdf", b"%PDF"), ("svg", b"<?xml")):
        diagram(s, lig, inter, range(len(inter)), str(tmp_path / f"a.{kind}"))
        assert (tmp_path / f"a.{kind}").read_bytes().startswith(start)


def test_only_what_is_ticked_and_every_label_has_its_place(tmp_path):
    s, lig, inter = Project("tests/data/3FXZ.pdb").load()
    made = diagram(s, lig, inter, range(len(inter)), str(tmp_path / "a.png"))
    boxes = list(made.places.values())
    for (a, half), (b, other) in itertools.combinations(boxes, 2):
        assert (np.abs(a - b) > half + other).any()
    for at, half in boxes:
        assert (np.abs(made.flat.xy - at) > half).any(1).all()  # no atom under a label
    one = diagram(s, lig, inter, [0], str(tmp_path / "b.png"))
    assert len(one.places) == 1 and len(boxes) > 1
    none = diagram(s, lig, inter, [], str(tmp_path / "c.png"))
    assert not none.places


def test_crystal_geometry_does_not_break_a_ring():
    s, lig, _ = Project("tests/data/3FXZ.pdb").load()  # one carbon of its pyridine looks saturated by its angles
    k = skeleton(s, lig)
    double = {i for b, n in k.orders().items() if n == 2 for i in b}
    aromatic = [r for r in k.rings if len(r) == 6 and not any(k.metal(i) for i in r)]
    assert len(aromatic) == 5 and all(i in double for r in aromatic for i in r)


def test_job_draws_what_the_project_shows(tmp_path):
    p = Project("tests/data/3PTB.pdb")
    s, _, inter = p.load()
    p.hidden = {contact_key(s, x) for x in inter}
    j = DiagramJob(p, str(tmp_path / "d.svg"))
    j.start()
    r = j.wait()
    assert r.ok and r.picture == str(tmp_path / "d.svg") and (tmp_path / "d.svg").read_bytes().startswith(b"<?xml")
    assert [x.name for x in tmp_path.iterdir()] == ["d.svg"]


def test_command(tmp_path):
    assert main(["make", "tests/data/3PTB.pdb", "--diagram", "svg", "-o", str(tmp_path)]) == 0 and (tmp_path / "3PTB_2D.svg").exists()
    assert main(["make", "tests/data/3PTB.pdb", "--diagram", "-o", str(tmp_path)]) == 0
    assert Image.open(tmp_path / "3PTB_2D.png").width > 1500


def test_no_contact_runs_over_a_metal():
    """It would look like a contact of the metal: a residue near atoms on several sides of it."""
    t = np.radians(60 * np.arange(6))
    xy = np.vstack([[0, 0], 1.8 * np.c_[np.cos(t), np.sin(t)], 3.3 * np.c_[np.cos(t), np.sin(t)]])
    bonds = [(0, k) for k in range(1, 7)] + [(k, k + 6) for k in range(1, 7)]
    contacts = [Contact("hbond", "GLN75", xy[k], (k,), ["2.86"]) for k in (1, 3, 11)]
    r = _Places(contacts, xy, bonds, 1 / LARGEST, xy[:1]).residues["GLN75"]
    middle = r.middle[r.chosen]
    for c in contacts:
        u = np.clip(-c.at @ (middle - c.at) / ((middle - c.at) @ (middle - c.at)), 0, 1)
        assert np.linalg.norm(c.at + u * (middle - c.at)) > ATOM / 72 / LARGEST  # the disc of the metal


@pytest.mark.parametrize("scale", [LARGEST, 0.13])  # inches for one unit: a small and a very large ligand
def test_metal_bonds_reach_the_letters(scale):
    s, lig, _ = Project("tests/data/3FXZ.pdb").load()
    k = skeleton(s, lig)
    flat, dpi = lay_flat(k), 300
    middle, half = (flat.xy.min(0) + flat.xy.max(0)) / 2, np.ptp(flat.xy, axis=0).max() / 2 + 1
    fig = Figure(figsize=(2 * half * scale, 2 * half * scale), dpi=dpi)
    canvas, ax = FigureCanvasAgg(fig), fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=middle[0] + np.array([-half, half]), ylim=middle[1] + np.array([-half, half]))
    ax.axis("off")
    pen = _Pen(k, flat, None, scale, ax, set())
    pen.bonds()
    pen.atoms()
    canvas.draw()
    pixels = np.asarray(canvas.buffer_rgba())[..., :3].astype(int)
    m = next(i for i in range(len(k.element)) if k.metal(i))
    for i in k.near[m]:
        if k.element[i] == "N":
            steps = flat.xy[m] + (flat.xy[i] - flat.xy[m]) * np.linspace(0, 1, 1000)[:, None]
            x, y = ax.transData.transform(steps).T.astype(int)
            white = (pixels[len(pixels) - 1 - y, x].min(1) > 240)[400:]  # past the name of the metal
            gap = white.sum() / 1000 * np.linalg.norm(flat.xy[i] - flat.xy[m]) * scale * 72
            assert gap < 0.3 * pen.letter  # points


def test_the_drawing_does_not_depend_on_the_number_of_processors(monkeypatch):
    before = signal.signal(signal.SIGTERM, lambda *_: None)  # as the command line does; the helpers must end all the same
    s, lig, _ = Project("tests/data/3PTB.pdb").load()
    k = skeleton(s, lig)
    shapes = []
    for cores in ({0}, {0, 1, 2}):
        monkeypatch.setattr(os, "sched_getaffinity", lambda _: cores)
        shapes.append(lay_flat(k).xy)
        assert multiprocessing.active_children() == []
    signal.signal(signal.SIGTERM, before)
    assert (shapes[0] == shapes[1]).all()
