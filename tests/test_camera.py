from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest

from easyfilm.film.camera import best_views, better_side, blockers, clear, directions, overview, score_view, turned
from easyfilm.film.scene import Camera, FrameScene
from easyfilm.model.interactions import find_interactions
from easyfilm.model.ligands import Ligand, find_ligands, isolate
from easyfilm.model.structure import Structure, load

NAMES = ["3FXZ", "5GWI", "3PTB"]


@lru_cache
def system(name):
    s = load(f"tests/data/{name}.pdb")
    s, lig = isolate(s, find_ligands(s)[0])
    return s, lig, find_interactions(s, lig)


@lru_cache
def views(name):
    return best_views(*system(name))


def heavy_target(s, lig):
    keep = np.isin(s.kind, ["protein", "nucleic", "lipid"])
    keep[list(lig.atoms)] = False
    return s.xyz[keep]


@pytest.mark.parametrize("name", NAMES)
def test_ligand_is_visible_from_the_best_view(name):
    from easyfilm.render.pymol_renderer import PymolRenderer
    s, lig, inter = system(name)
    cam = views(name)[0]
    r = PymolRenderer(s, lig, inter, "draft", threads=4, size=(320, 180))
    sc = FrameScene(0, cam, dict(target=1.0, surface=0.0, residues=1.0, ligand=1.0, faded=0.0),
                    faded=frozenset(blockers(s, lig, inter, [cam])))
    assert r.visible_fraction(sc) >= 0.6


@pytest.mark.parametrize("name", NAMES)
def test_best_view_beats_random_ones(name):
    s, lig, inter = system(name)
    rnd = np.random.default_rng(1).normal(size=(200, 3))
    rnd /= np.linalg.norm(rnd, axis=1)[:, None]
    best = score_view(s, lig, inter, views(name)[0].rotation[2])
    assert best > np.median(score_view(s, lig, inter, rnd))


@pytest.mark.parametrize("name", NAMES)
def test_ligand_and_contacts_fill_the_frame_but_stay_inside(name):
    s, lig, inter = system(name)
    for cam in views(name):
        on = cam.to_screen(s.xyz[list(lig.atoms)])
        size = max(np.ptp(on[:, 0]) / (2 * 16 / 9), np.ptp(on[:, 1]) / 2)
        assert 0.15 <= size <= 0.6
        contacts = cam.to_screen(s.xyz[[i for x in inter for i in x.target_atoms]])
        both = np.vstack([on, contacts])
        assert (np.abs(both[:, 0]) < 0.9 * 16 / 9).all() and (np.abs(both[:, 1]) < 0.9).all()


@pytest.mark.parametrize("name", NAMES)
def test_views_are_different_and_repeatable(name):
    a, b = views(name), best_views(*system(name))
    assert len(a) == 5
    for x, y in zip(a, b):
        assert np.array_equal(x.rotation, y.rotation) and x.distance == y.distance
        assert np.allclose(x.rotation @ x.rotation.T, np.eye(3)) and np.linalg.det(x.rotation) > 0.99
    d = np.array([x.rotation[2] for x in a])
    assert (np.degrees(np.arccos(np.clip(d @ d.T, -1, 1)))[~np.eye(5, dtype=bool)] >= 29.9).all()


@pytest.mark.parametrize("name", NAMES)
def test_overview_shows_everything(name):
    s, lig, _ = system(name)
    for angle in (-60, 0, 25):
        p = overview(s, lig, turned(views(name)[0], angle)).to_screen(heavy_target(s, lig))
        assert (np.abs(p[:, 0]) < 16 / 9).all() and (np.abs(p[:, 1]) < 1).all()
        assert max(np.abs(p[:, 0]).max() / (16 / 9), np.abs(p[:, 1]).max()) > 0.6


def test_ligand_closed_in_on_all_sides():
    """Every direction is blocked: the blocking parts must be found for the one that is chosen."""
    shell = np.vstack([directions(400) * 9, directions(700) * 12])
    core = np.array([[x, y, 0.0] for x in (-2.8, -1.4, 0, 1.4, 2.8) for y in (-1.2, 0, 1.2)])
    n, m = len(core), len(shell)
    s = Structure(np.vstack([core, shell]), np.array(["C"] * (n + m)), np.array(["C"] * n + ["CA"] * m),
                  np.array(["LIG"] * n + ["GLY"] * m), np.array(["L"] * n + ["A"] * m),
                  np.array(["1"] * n + [str(k) for k in range(m)]), np.array([""] * (n + m)), np.ones(n + m),
                  np.zeros(n + m), np.array(["other"] * n + ["protein"] * m), set())
    lig = Ligand(tuple(range(n)), "LIG", "")
    cam = best_views(s, lig, [])[0]
    ghosts = blockers(s, lig, [], [cam])
    rest = np.array([k >= n and (s.chain[k], s.resid[k]) not in ghosts for k in range(n + m)])
    assert ghosts and rest.any()
    p, q = (s.xyz[rest] - cam.center) @ cam.rotation.T, (core - cam.center) @ cam.rotation.T
    for atom in q:
        front = p[p[:, 2] > atom[2]]
        assert np.linalg.norm(front[:, :2] - atom[:2], axis=1).min() > 1.5


def test_turning_keeps_centre_and_distance():
    cam = views("3FXZ")[0]
    t = turned(cam, 90)
    assert np.allclose(t.rotation[2], cam.rotation[0]) or np.allclose(t.rotation[2], -cam.rotation[0])
    assert np.allclose(t.rotation[1], cam.rotation[1]) and t.distance == cam.distance


def test_flat_ligand_is_never_filmed_edge_on():
    """The rings of 3FXZ and benzamidine stay open during the whole close-up."""
    from easyfilm.film.camera import openness
    from easyfilm.film.timeline import build_film, spans
    from easyfilm.project import Project
    for name in ("3FXZ", "3PTB"):
        p = Project(f"tests/data/{name}.pdb")
        s, lig, inter = loaded = p.load()
        film = build_film(p, loaded)
        path = np.array([film[k].camera.rotation[2] for k in range(spans(600)["interactions"][0], 600, 30)])
        assert openness(s.xyz[list(lig.atoms)], path).min() > 0.5, name  # the camera before this rule went down to 0.43 and 0.33


def test_the_camera_turns_to_the_better_side():
    """A wall of protein on one side: the film goes to the other one."""
    seen = lambda d: np.asarray(d)[:, 0]  # good to the right, bad to the left
    cam = Camera(np.eye(3), np.zeros(3), 40.0)
    right = turned(cam, 40).rotation[2][0] > 0
    assert better_side(seen, cam) == (1 if right else -1)


def test_share_of_the_points_with_nothing_before_them():
    points, wall = np.array([[0.0, 0, 0], [10, 0, 0]]), np.array([[0.0, 0, 5]])
    assert clear(points, wall, np.array([[0.0, 0, 1], [0, 0, -1]])) == pytest.approx([0.5, 1.0])


def test_dna_alone_lies_across_the_screen():
    """A base seen face-on is DNA seen from its end."""
    from easyfilm.film.camera import best_views, long_axis
    from easyfilm.model.ligands import Ligand
    from easyfilm.model.structure import Structure
    rng, n = np.random.default_rng(0), 400
    xyz = np.vstack([rng.normal(0, [20, 6, 6], (n, 3)), [[0, 10, 0], [1.5, 10, 0], [0, 11.5, 0]]])
    m = n + 3
    s = Structure(xyz, np.array(["C"] * m), np.array(["C1'"] * m), np.array(["DA"] * n + ["LIG"] * 3), np.array(["A"] * m), np.array([str(k) for k in range(m)]),
                  np.full(m, ""), np.ones(m), np.zeros(m), np.array(["nucleic"] * n + ["other"] * 3), set())
    assert abs(long_axis(s)[0]) > 0.98
    cam = best_views(s, Ligand((n, n + 1, n + 2), "LIG", ""), [], 1)[0]
    assert abs(cam.rotation[2] @ long_axis(s)) < 0.6 and abs(cam.rotation[1] @ long_axis(s)) < 0.05
    assert long_axis(replace(s, kind=np.array(["protein"] * n + ["other"] * 3))) is None


def test_equal_sides_are_decided_by_the_end_and_not_by_the_rounding():
    """The swing of a trajectory is as long before as after: both ways see the same, and a last digit must not turn the film around."""
    cam, end = Camera(np.eye(3), np.zeros(3), 40.0), turned(Camera(np.eye(3), np.zeros(3), 40.0), -20).rotation[2]
    for error in (1e-6, -1e-6):
        calls = []

        def score(d):
            calls.append(0)
            return np.atleast_2d(d) @ end + error * len(calls)
        assert better_side(score, cam, (20, 20)) == -1
