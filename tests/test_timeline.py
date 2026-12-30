import json
from dataclasses import replace

import numpy as np
import pytest

from easyfilm.film.camera import best_views
from easyfilm.film.scene import Camera
from easyfilm.film.timeline import SHOTS, build_film
from easyfilm.model.interactions import contact_key
from easyfilm.model.structure import LoadError
from easyfilm.project import Project


def project(name="3FXZ", **changes):
    return Project(f"tests/data/{name}.pdb", **changes)


@pytest.fixture(scope="module")
def film():
    return build_film(project())


def start(shot, n=600):
    return round(sum(w for _, w in SHOTS[:[k for k, _ in SHOTS].index(shot)]) * n)


def angle(a, b):
    return np.degrees(np.arccos(np.clip((np.trace(a.rotation @ b.rotation.T) - 1) / 2, -1, 1)))


def test_length_and_numbering(film):
    assert [s.index for s in film] == list(range(600))
    assert len(build_film(project(length_s=8))) == 240
    with pytest.raises(ValueError):
        build_film(project(length_s=7.9))


def keys(*numbers):
    s, _, inter = project().load()
    return {contact_key(s, inter[k]) for k in numbers}


def test_hidden_interactions_never_show():
    film = build_film(project(hidden=keys(0, 4)))
    assert all(s.interactions.get(k, 0) == 0 for s in film for k in (0, 4))
    assert film[-1].interactions[1] == 1


def test_kinds_appear_one_after_another(film):
    inter = project().load()[2]
    first = {}
    for s in film:
        for k, a in s.interactions.items():
            if a > 0:
                first.setdefault(inter[k].kind, s.index)
    assert list(first) == ["hbond", "hydrophobic"] and first["hydrophobic"] - first["hbond"] >= 15
    assert first["hbond"] >= start("interactions")
    assert all(a == 1 for a in film[start("orbit")].interactions.values()) and len(film[-1].interactions) == len(inter)


def test_the_users_view_is_used_exactly():
    lig = project().load()
    middle = lig[0].xyz[list(lig[1].atoms)].mean(0)
    view = Camera(np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]]), middle + [5.0, 2, 3], 47.0)
    s = build_film(project(user_view=view))[start("orbit")]
    some = middle + np.random.default_rng(1).normal(size=(50, 3)) * 5
    assert np.allclose(s.camera.rotation, view.rotation)
    assert np.allclose(s.camera.to_screen(some)[:, :2], view.to_screen(some)[:, :2])


def test_automatic_view_is_the_best_view(film):
    s, lig, inter = project().load()
    best = best_views(s, lig, inter)
    assert angle(film[start("orbit")].camera, best[0]) < 0.1
    assert angle(build_film(project(view_index=1))[start("orbit")].camera, best[1]) < 0.1


def test_no_interactions_still_gives_a_film():
    film = build_film(project(hidden=keys(*range(7))))
    assert len(film) == 600 and not any(a for s in film for a in s.interactions.values())


@pytest.mark.parametrize("name,length", [("3FXZ", 20), ("5GWI", 20), ("3PTB", 8)])
def test_movement_is_calm(name, length):
    film = build_film(project(name, length_s=length))
    turn = np.array([angle(a.camera, b.camera) for a, b in zip(film, film[1:])]) * 30
    assert turn.max() < 25  # degrees per second
    assert np.abs(np.diff(turn)).max() < 2.5  # no jerk
    zoom = np.diff(np.log([s.camera.distance for s in film])) * 30
    assert np.abs(zoom).max() < 2.5 and np.abs(np.diff(zoom)).max() < 0.25
    for a, b in zip(film, film[1:]):
        for old, new in [*((a.opacity[k], b.opacity[k]) for k in a.opacity),
                         *((a.interactions.get(k, 0), v) for k, v in b.interactions.items())]:
            assert abs(old - new) <= 0.1 + 1e-9
    assert np.abs(np.diff([s.front for s in film])).max() < 6 and np.abs(np.diff([s.back for s in film])).max() < 6


def test_beads_travel_steadily(film):
    flow = np.array([s.flow for s in film])
    assert (np.diff(flow) > 0).all() and np.ptp(np.diff(flow)) < 1e-9


def test_a_project_of_an_earlier_version_opens(tmp_path):
    """It still has the water option."""
    (tmp_path / "p.json").write_text(json.dumps(Project("x.pdb").as_dict() | dict(water=True)))
    assert Project.open(tmp_path / "p.json").structure_path.endswith("x.pdb")


def test_project_file_survives(tmp_path):
    view = Camera(np.eye(3), np.array([1.0, 2, 3]), 47.0)
    p = project(length_s=12.5, hidden={"a", "b"}, user_view=view, view_index=2, ligand_label="x", altloc="B")
    p.save(tmp_path / "project.json")
    q = Project.open(tmp_path / "project.json")
    assert replace(q, user_view=None, structure_path="") == replace(p, user_view=None, structure_path="")
    assert np.array_equal(q.user_view.rotation, view.rotation) and q.user_view.distance == 47.0


def test_moved_structure_file_is_named(tmp_path):
    p = Project(str(tmp_path / "gone.pdb"))
    p.save(tmp_path / "project.json")
    with pytest.raises(LoadError, match="gone.pdb"):
        Project.open(tmp_path / "project.json").load()


def test_named_ligand_is_loaded():
    from easyfilm.model.ligands import find_ligands
    from easyfilm.model.structure import load
    want = find_ligands(load("tests/data/5GWI.pdb"))[2]
    lig = project("5GWI", ligand_label=want.label, altloc=want.altloc).load()[1]
    assert (lig.label, lig.altloc) == (want.label, want.altloc)
    with pytest.raises(LoadError, match="NOPE"):
        project("5GWI", ligand_label="NOPE").load()


def test_no_ligand_is_explained(apo_path):
    with pytest.raises(LoadError, match="No ligand found"):
        Project(apo_path).load()


def test_a_residue_bonded_to_the_ligand_is_never_glass():
    p = Project("tests/data/5GWI.pdb")
    s, lig, inter = p.load()
    assert ("D", "13") in build_film(p, (s, lig, inter))[-1].faded  # it hides a part of the ligand
    n7 = next(i for i in np.flatnonzero((s.chain == "D") & (s.resid == "13")) if s.name[i] == "N7")
    bond = replace(inter[0], kind="metal", ligand_atoms=lig.atoms[:1], target_atoms=(int(n7),))
    film = build_film(p, (s, lig, (*inter, bond)))
    assert ("D", "13") not in film[-1].faded
    assert film[0].interactions == {len(inter): 1.0}  # and the bond is there from the start


def test_a_picked_residue_is_shown_and_saved(tmp_path):
    from easyfilm.film.timeline import build_film
    from easyfilm.model.structure import LoadError
    from easyfilm.project import Project
    p = Project("tests/data/3PTB.pdb", picked={"A:30"}, length_s=8)
    p.save(str(tmp_path / "p.json"))
    p = Project.open(str(tmp_path / "p.json"))
    assert p.picked == {"A:30"} and all(("A", "30") in f.partners for f in build_film(p))
    (tmp_path / "p.json").write_text((tmp_path / "p.json").read_text().replace('"A:30"', "7"))
    with pytest.raises(LoadError):
        Project.open(str(tmp_path / "p.json"))


def test_the_atom_under_the_mouse():
    from easyfilm.film.scene import Camera, atom_at
    cam = Camera(np.eye(3), np.zeros(3), 50.0)
    xyz = np.array([[0, 0, -5.0], [0, 0, 5], [5, 0, 0]])
    x, y = cam.to_screen(xyz)[2, :2]
    assert atom_at(cam, xyz, 0, 0, 10, 90) == 1 and atom_at(cam, xyz, 0, 0, 48, 90) == 0  # cut away in front
    assert atom_at(cam, xyz, x, y, 10, 90) == 2 and atom_at(cam, xyz, 0.5, 0.5, 10, 90) is None
