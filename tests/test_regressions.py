"""One test for each problem the final review of stage 1 found."""
import json
import os
from dataclasses import replace

import numpy as np
import pytest

from easyfilm.film.camera import best_views
from easyfilm.film.scene import Camera
from easyfilm.film.timeline import build_film, spans
from easyfilm.model.interactions import contact_key, find_interactions
from easyfilm.model.ligands import find_ligands, isolate, ligand_from_selection
from easyfilm.model.structure import LoadError, Structure, load
from easyfilm.project import Project


# 1. two ligands of one structure, or two settings, never overwrite each other's film
def test_films_of_two_ligands_have_two_names(tmp_path):
    from easyfilm.render.job import RenderJob

    def make(**k):
        j = RenderJob(Project("tests/data/5GWI.pdb", **k), str(tmp_path), "draft", size=(64, 36), frames=[500, 501], review=False)
        j.start()
        r = j.wait()
        assert r.ok, r.error
        return r.mp4

    a, b, c = make(ligand_label="A:1301"), make(ligand_label="B:1302"), make(ligand_label="A:1301", length_s=21)
    assert len({a, b, c}) == 3 and all(map(os.path.exists, (a, b, c)))
    assert "A1301" in os.path.basename(a) and "B1302" in os.path.basename(b)
    assert make(ligand_label="A:1301") == a  # the same film again replaces itself


# 2. UNK in a HETATM record is a ligand, as in docking output
def test_unknown_hetatm_residue_is_a_ligand(tmp_path):
    text = open("tests/data/3PTB.pdb").read().replace("BEN A", "UNK A")
    (tmp_path / "dock.pdb").write_text("".join(l + "\n" for l in text.splitlines() if not l.startswith("CONECT")))
    assert find_ligands(load(str(tmp_path / "dock.pdb")))[0].label.startswith("UNK")


# 3. ligands of one and two atoms
@pytest.mark.parametrize("name,where", [("3PTB", ("A", "480")), ("5GWI", ("A", "1303"))])
def test_a_metal_ion_as_ligand(name, where):
    s = load(f"tests/data/{name}.pdb")
    s, lig = isolate(s, ligand_from_selection(s, *where))
    cams = best_views(s, lig, find_interactions(s, lig))
    assert len(cams) == 5 and all(np.isfinite(c.rotation).all() and np.isfinite(c.distance) for c in cams)
    film = build_film(Project(f"tests/data/{name}.pdb", ":".join(where)))
    assert len(film) == 600 and all(np.isfinite(x.camera.rotation).all() for x in film)


def test_a_metal_ion_is_not_reported_as_too_small():
    from easyfilm.check.checks import check_camera
    p = Project("tests/data/3PTB.pdb", "A:480")
    loaded = p.load()
    assert check_camera(build_film(p, loaded), loaded[0].xyz[list(loaded[1].atoms)]) == []


# 6. a view accepted far from the ligand: same picture, but the ligand is not cut away
def test_users_view_from_far_away():
    p = Project("tests/data/3FXZ.pdb")
    s, lig, inter = loaded = p.load()
    best = best_views(s, lig, inter)[0]
    view = Camera(best.rotation, best.center - 40 * best.rotation[2], 200.0)
    film = build_film(replace(p, user_view=view), loaded)
    now = film[spans(600)["orbit"][0]]
    atoms = s.xyz[list(lig.atoms)]
    assert np.allclose(now.camera.to_screen(s.xyz)[:, :2], view.to_screen(s.xyz)[:, :2])
    assert abs(((atoms.mean(0) - now.camera.center) @ now.camera.rotation[2])) < 0.01
    seen = 2 * now.camera.distance * np.tan(np.radians(10))
    assert now.front >= seen and now.back >= seen


# 8. contacts left out are remembered by name, not by position in a list
def test_left_out_contacts_have_names(tmp_path):
    p = Project("tests/data/3FXZ.pdb")
    s, lig, inter = p.load()
    p.hidden = {contact_key(s, inter[2]), "hbond|LEU B999|O|N"}
    p.save(tmp_path / "p.json")
    q = Project.open(tmp_path / "p.json")
    assert q.hidden == p.hidden
    assert q.shown(s, inter) == [k for k in range(len(inter)) if k != 2]
    assert q.lost(s, inter) == ["hbond|LEU B999|O|N"]
    assert len({contact_key(s, x) for x in inter}) == len(inter)


def test_frames_depend_on_the_structure_file(tmp_path):
    from easyfilm.render.job import RenderJob
    path = tmp_path / "a.pdb"
    path.write_text(open("tests/data/3PTB.pdb").read())
    before = RenderJob(Project(str(path)), str(tmp_path), "draft").frame_dir
    path.write_text(open("tests/data/3PTB.pdb").read().replace("2.00", "2.01"))
    assert RenderJob(Project(str(path)), str(tmp_path), "draft").frame_dir != before


# 9. other molecules are shown; 4 (minor): a contact left out takes its residue with it
def test_other_molecules_and_only_the_shown_residues_are_drawn(tmp_path):
    from pymol import cmd
    from easyfilm.render.pymol_renderer import PymolRenderer
    p = Project("tests/data/5GWI.pdb")
    s, lig, inter = loaded = p.load()
    r = PymolRenderer(*loaded, "draft", 4, (64, 36))
    found = set()
    cmd.iterate("others", "found.add((resn, chain, resi))", space={"found": found})
    assert ("MG", "A", "1303") in {("MG", c, i) for n, c, i in found if n == "MG"}
    assert len({x for x in found if x[0] in ("N2N", "N2R")}) == 1  # the copy at the other site, in one version
    assert not any(n == "HOH" for n, *_ in found)
    p.hidden = {contact_key(s, x) for x in inter if x.residue != inter[0].residue}
    r.draw(build_film(p, loaded)[500], str(tmp_path / "a.png"))
    left = set()
    cmd.iterate("residues", "left.add(resi)", space={"left": left})
    assert len(left) == 1 and list(left)[0] in inter[0].residue


# minor 1: the carbon of a carboxylate that holds a metal with both oxygens is no metal bond
def test_bidentate_carboxylate_has_two_metal_bonds():
    xyz = np.array([[0, 0, 0], [2.4, 1.1, 0], [2.4, -1.1, 0], [2.78, 0, 0], [4.3, 0, 0]])
    s = Structure(xyz, np.array(["Ca", "O", "O", "C", "C"]), np.array(["CA", "OD1", "OD2", "CG", "CB"]),
                  np.array(["CA"] + ["ASP"] * 4), np.array(["B"] + ["A"] * 4), np.array(["1"] + ["5"] * 4), np.array([""] * 5),
                  np.ones(5), np.zeros(5), np.array(["ion"] + ["protein"] * 4), {(0, 1), (0, 2), (0, 3), (1, 3), (2, 3), (3, 4)})
    lig = ligand_from_selection(s, "B", "1")
    assert [s.name[x.target_atoms[0]] for x in find_interactions(s, lig) if x.kind == "metal"] == ["OD1", "OD2"]


def test_broken_project_files_are_explained(tmp_path):
    good = dict(structure_path="tests/data/3PTB.pdb", ligand_label="", altloc="", length_s=20, hidden=[], user_view=None, view_index=0)
    for bad in (dict(length_s="20"), dict(length_s=float("inf")), dict(view_index=-1), dict(hidden=[3]),
                dict(user_view=dict(rotation=[[1, 0], [0, 1]], center=[0, 0, 0], distance=5))):
        (tmp_path / "p.json").write_text(json.dumps(good | bad))
        with pytest.raises(LoadError, match="Cannot read project"):
            Project.open(tmp_path / "p.json")


# the camera prefers views in which the ligand does not cover its own contacts
def test_contacts_are_not_behind_the_ligand():
    p = Project("tests/data/3FXZ.pdb")
    s, lig, inter = p.load()
    cam = best_views(s, lig, inter)[0]
    atoms = cam.to_screen(s.xyz[list(lig.atoms)])
    clear = 0
    bonds = [x for x in inter if x.kind == "hbond"]
    for x in bonds:
        m = (s.xyz[list(x.ligand_atoms)].mean(0) + s.xyz[list(x.target_atoms)].mean(0)) / 2
        q = cam.to_screen(m[None])[0]
        others = ~np.isin(lig.atoms, x.ligand_atoms)
        front = atoms[others & (atoms[:, 2] > q[2] + 1.0)]
        clear += not len(front) or np.linalg.norm(front[:, :2] - q[:2], axis=1).min() * cam.distance * np.tan(np.radians(10)) > 1.0
    assert len(bonds) == 4 and clear >= 3
