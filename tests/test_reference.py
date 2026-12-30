"""Docked pose in its own file, and the crystal ligand as reference. The "docked" files are made from PDB entries."""
import json
from dataclasses import replace

import numpy as np
import pytest

from easyfilm.film.timeline import build_film, spans
from easyfilm.model.reference import load_reference, rmsd
from easyfilm.model.structure import LoadError, load
from easyfilm.project import Project

AMBER = {"HIS": "HIE", "CYS": "CYX", "ASP": "ASH", " DA": "DA5", " DG": " DG"}
TILT = np.array([[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]])


def atoms(path):
    return [l for l in open(path) if l.startswith(("ATOM", "HETATM"))]


def moved(line, act):
    x = act(np.array([float(line[k:k + 8]) for k in (30, 38, 46)]))
    return line[:30] + "".join(f"{v:8.3f}" for v in x) + line[54:]


def write(path, lines):
    path.write_text("".join(lines) + "END\n")
    return str(path)


def protein_only(path, source="tests/data/3FXZ.pdb"):
    """As from a docking program: no chain letters, numbered from 1, Amber names."""
    out, last, n = [], None, 0
    for l in atoms(source):
        if l.startswith("ATOM") and l[16] in " A":
            n += l[21:27] != last
            last = l[21:27]
            out.append(l[:16] + " " + AMBER.get(l[17:20], l[17:20]) + "  " + f"{n:4d} " + l[27:])
    return write(path, out)


def pose(path, act=lambda x: x, source="tests/data/3FXZ.pdb", name="FLL", where="A 294"):
    """The ligand with other atom names, in another order, moved by `act`."""
    out = []
    for k, l in enumerate(reversed([l for l in atoms(source) if l[17:20] == name and l[16] in " A"])):
        out.append(moved(l[:12] + f" X{k:<2d} mol {where} " + l[27:], act))
    return write(path, out)


@pytest.fixture
def docked(tmp_path):
    return Project(protein_only(tmp_path / "protein.pdb"), pose_path=pose(tmp_path / "pose.pdb", lambda x: x + [0, 0.6, 0.8]))


def test_two_files_give_the_same_contacts_as_one(tmp_path):
    p = Project(protein_only(tmp_path / "protein.pdb"), pose_path=pose(tmp_path / "pose.pdb"))
    one, two = Project("tests/data/3FXZ.pdb").load()[2], p.load()[2]
    assert [(x.kind, round(x.distance, 2)) for x in one] == [(x.kind, round(x.distance, 2)) for x in two]


def test_the_pose_never_shares_a_residue_number_with_the_protein(tmp_path):
    s, lig, _ = Project("tests/data/3PTB.pdb", pose_path=pose(tmp_path / "p.pdb", source="tests/data/3PTB.pdb", name="BEN", where="A 100")).load()
    own = {(s.chain[i], s.resid[i]) for i in lig.atoms}
    assert len(lig.atoms) == 9 and not own & {(c, r) for i, (c, r) in enumerate(zip(s.chain, s.resid)) if i not in lig.atoms}


def test_a_complex_as_pose_is_refused():
    with pytest.raises(LoadError, match="docked structure"):
        Project("tests/data/3PTB.pdb", pose_path="tests/data/3FXZ.pdb").load()


def test_rmsd_of_a_ligand_only_reference(docked, tmp_path):
    s, lig, _ = docked.load()
    r = load_reference(pose(tmp_path / "ref.pdb"), s, lig)
    assert r.rmsd == pytest.approx(1.0, abs=0.002) and len(r.structure.xyz) == 42


def test_equivalent_atoms_do_not_count(tmp_path):
    """Benzamidine turned by half a turn about its axis lies on itself."""
    s, lig, _ = Project("tests/data/3PTB.pdb").load()
    own = s.subset(np.isin(np.arange(len(s.xyz)), lig.atoms))
    xyz = dict(zip(own.name, own.xyz))
    for a, b in (("C2", "C6"), ("C3", "C5"), ("N1", "N2")):
        xyz[a], xyz[b] = xyz[b], xyz[a]
    assert rmsd(own, replace(own, xyz=np.array([xyz[n] for n in own.name]))) == pytest.approx(0, abs=1e-6)


def test_a_complete_reference_is_placed_by_its_protein(docked, tmp_path):
    s, lig, _ = docked.load()
    away = write(tmp_path / "away.pdb", [moved(l, lambda x: TILT @ x + [30, -20, 55]) for l in atoms("tests/data/3FXZ.pdb")])
    for path in ("tests/data/3FXZ.pdb", away):
        r = load_reference(path, s, lig)
        assert r.rmsd == pytest.approx(1.0, abs=0.01)
        assert not r.note


def test_two_sites_and_dna(tmp_path):
    """5GWI: two protein chains, DNA, a ligand at both sites; the copy at the docked site is taken."""
    act = lambda x: TILT @ x + [5, 5, 5]
    p = Project(protein_only(tmp_path / "protein.pdb", "tests/data/5GWI.pdb"))
    source = tmp_path / "one.pdb"
    site = [l for l in atoms("tests/data/5GWI.pdb") if l[17:20] in ("N2N", "N2R") and l[21:26] == "B1302"]
    name = site[0][17:20]
    write(source, [l[:16] + " " + l[17:] for l in site if l[17:20] == name and l[16] in (" ", site[0][16])])
    p.pose_path = pose(tmp_path / "pose.pdb", source=source, name=name)
    away = write(tmp_path / "away.pdb", [moved(l, act) for l in atoms("tests/data/5GWI.pdb")])
    s, lig, _ = p.load()
    r = load_reference(away, s, lig)
    assert r.rmsd < 0.05 and "B 1302" in r.label and len(r.choices) >= 3
    other = next(c for c in r.choices if "B 1302" not in c)
    assert load_reference(away, s, lig, other).rmsd > 10


def test_another_protein_is_refused(docked):
    s, lig, _ = docked.load()
    with pytest.raises(LoadError, match="cannot be placed"):
        load_reference("tests/data/3PTB.pdb", s, lig)


def test_another_molecule_gets_no_rmsd(docked, tmp_path):
    s, lig, _ = docked.load()
    short = [l for l in atoms("tests/data/3FXZ.pdb") if l[12:20].split() != ["F1", "FLL"] and l[76:78].strip() != "F"]
    r = load_reference(write(tmp_path / "short.pdb", short), s, lig)
    assert r.rmsd is None and "no RMSD" in r.note


def test_a_reference_far_away_is_reported(docked, tmp_path):
    s, lig, _ = docked.load()
    r = load_reference(pose(tmp_path / "far.pdb", lambda x: x + [40, 0, 0]), s, lig)
    assert "40" in r.note


def test_crystal_fades_in_near_the_end(docked):
    loaded = docked.load()
    without = [x.opacity["reference"] for x in build_film(docked, loaded)]
    seen = np.array([x.opacity["reference"] for x in build_film(replace(docked, reference_path="tests/data/3FXZ.pdb"), loaded)])
    a, b = spans(600)["orbit"]
    assert not any(without) and not seen[:a].any() and (seen[-90:] == 1).all() and (np.diff(seen) >= 0).all() and np.diff(seen).max() < 0.1


def test_project_file(docked, tmp_path):
    p = replace(docked, reference_path="tests/data/3FXZ.pdb", show_rmsd=True)
    p.save(tmp_path / "p.json")
    assert Project.open(tmp_path / "p.json").as_dict() == p.as_dict()
    old = p.as_dict()
    for k in ("pose_path", "reference_path", "reference_ligand", "show_rmsd"):
        del old[k]
    (tmp_path / "old.json").write_text(json.dumps(old))
    assert Project.open(tmp_path / "old.json").reference_path == ""
    (tmp_path / "bad.json").write_text(json.dumps(p.as_dict() | dict(reference_path=3)))
    with pytest.raises(LoadError):
        Project.open(tmp_path / "bad.json")


def test_picture(docked, tmp_path):
    from PIL import Image
    from easyfilm.render.pymol_renderer import PymolRenderer
    p = replace(docked, reference_path="tests/data/3FXZ.pdb")
    loaded = p.load()
    r = PymolRenderer(*loaded, "draft", 6, (320, 180), p.load_reference(*loaded[:2]), show_rmsd=True)
    film, pic = build_film(p, loaded), {}
    for k, scene in dict(before=film[430], after=film[-1], none=replace(film[-1], opacity=film[-1].opacity | dict(reference=0.0))).items():
        r.draw(scene, str(tmp_path / f"{k}.png"))
        pic[k] = np.asarray(Image.open(tmp_path / f"{k}.png")).astype(int)
    changed = np.abs(pic["after"] - pic["none"]).max(2) > 40
    assert changed[:120].sum() > 40       # the crystal ligand
    assert changed[135:, :130].sum() > 60  # the labels
    assert r.visible_fraction(film[-1]) > 0.6  # the crystal ligand does not count as something in the way


def test_film_from_three_files(docked, tmp_path):
    from easyfilm.render.job import RenderJob
    ref = pose(tmp_path / "ref.pdb")
    p = replace(docked, reference_path=ref, length_s=8)
    job = RenderJob(p, str(tmp_path / "out"), "draft", size=(64, 36), frames=[238, 239], review=False)
    before = job.frame_dir
    job.start()
    r = job.wait()
    assert r.ok, r.error
    assert "protein_pose" in r.mp4
    pose(tmp_path / "ref.pdb", lambda x: x + 0.5)
    assert RenderJob(p, str(tmp_path / "out"), "draft", size=(64, 36)).frame_dir != before


def test_element_is_read_from_the_name_when_the_column_is_cut(tmp_path):
    """Seen in docking output: Cl1 with element C, Ir1 with element I."""
    lines = ["HETATM    1 %-4s mol A   1    %8.3f%8.3f%8.3f  1.00  0.00           %s\n" % (n, 3.0 * k, 0, 0, e)
             for k, (n, e) in enumerate(((" Cl1", "C"), (" Ir1", "I"), (" C1 ", "C"), (" CA ", "C"), (" N1 ", "N")))]
    assert list(load(write(tmp_path / "a.pdb", lines)).element) == ["Cl", "Ir", "C", "C", "N"]


def test_both_ligands_are_in_the_picture_at_the_end(docked, tmp_path):
    p = replace(docked, reference_path=pose(tmp_path / "far.pdb", lambda x: x + [25, 10, 0]))
    s, lig, _ = loaded = p.load()
    r = p.load_reference(s, lig)
    film = build_film(p, loaded, r)
    for x in film[-60:]:
        q = x.camera.to_screen(np.vstack([r.structure.xyz, s.xyz[list(lig.atoms)]]))
        assert (abs(q[:, 0]) < 16 / 9).all() and (abs(q[:, 1]) < 1).all()
        assert (q[:, 2] < x.front).all() and (q[:, 2] > -x.back).all()
    near = build_film(docked, loaded)
    a = spans(600)["orbit"][0]
    assert film[a].camera.distance == pytest.approx(near[a].camera.distance)  # only the end is wider
    d = np.array([x.camera.distance for x in film])
    assert np.abs(np.diff(np.log(d))).max() * 30 < 1.0


def test_a_near_reference_hardly_moves_the_camera(docked):
    p = replace(docked, reference_path="tests/data/3FXZ.pdb")
    film = build_film(p)
    assert film[-1].camera.distance < 1.15 * film[spans(600)["orbit"][0]].camera.distance
