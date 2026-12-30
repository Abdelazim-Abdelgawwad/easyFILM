"""A made-up run of 3FXZ: it tumbles through a small box, and the chloride leaves the ruthenium half way."""
import warnings
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from easyfilm.check.checks import check_camera
from easyfilm.film.timeline import FPS, build_film, in_frame, spans, with_contacts
from easyfilm.model.interactions import contact_key
from easyfilm.model.structure import LoadError, load
from easyfilm.model.trajectory import load_trajectory
from easyfilm.project import Project
from easyfilm.render.job import RenderJob
from easyfilm.render.pymol_renderer import PymolRenderer

PDB, N, BOX = "tests/data/3FXZ.pdb", 60, 70.0


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    import MDAnalysis
    path = str(tmp_path_factory.mktemp("run") / "run.xtc")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = MDAnalysis.Universe(PDB)
        first = u.atoms.positions.copy()
        ru, cl = (int(u.select_atoms(f"element {e}").indices[0]) for e in ("Ru", "Cl"))
        rng = np.random.default_rng(1)
        with MDAnalysis.Writer(path, len(first)) as w:
            for k in range(N):
                x = first + rng.normal(0, 0.05, first.shape)
                if k >= N // 2:
                    x[cl] += 3.0 * (first[cl] - first[ru]) / np.linalg.norm(first[cl] - first[ru])
                a = 0.1 * k
                x = (x - first.mean(0)) @ [[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]] + 3.0 * k
                u.atoms.positions = x % BOX  # every atom on its own back into the box
                u.dimensions = [BOX, BOX, BOX, 90, 90, 90]
                w.write(u.atoms)
    return Project(PDB, trajectory_path=path)


def test_molecules_are_whole_together_and_held_still(run):
    s, lig, _ = run.load()
    still = load(PDB)
    where = {r: k for k, r in enumerate(zip(still.chain, still.resid, still.altloc, still.name))}
    old = still.xyz[[where[k] for k in zip(s.chain, s.resid, s.altloc, s.name)]]
    leaves = np.array([str(e).upper() == "CL" for e in s.element])
    pairs = np.random.default_rng(0).choice(np.flatnonzero(~leaves), (400, 2))
    dist = lambda x: np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1)
    for x in s.motion.xyz[::7]:
        assert np.abs(dist(x) - dist(old)).max() < 0.3
    assert np.linalg.norm(s.motion.xyz[:, ~leaves] - s.motion.xyz[0, ~leaves], axis=2).max() < 0.5


def test_a_bond_that_breaks_goes_and_the_others_stay(run):
    s, lig, inter = run.load()
    metal = [k for k, x in enumerate(inter) if x.kind == "metal"]
    assert len(metal) == 1 and inter[metal[0]].share == pytest.approx(0.5) and "of the ligand" in inter[metal[0]].residue
    track = s.motion.tracks[metal[0]]
    assert track[:N // 2 - 4].min() > 0.99 and track[N // 2 + 4:].max() < 0.01
    ru = next(i for i in lig.atoms if str(s.element[i]).upper() == "RU")
    assert sum(ru in b for b in s.bonds) == 5  # without the chloride
    still = Project(PDB)
    a, _, crystal = still.load()
    always = {contact_key(s, x) for x in inter if x.share > 0.9}
    assert {contact_key(a, x) for x in crystal if x.kind == "hbond"} & always


def test_the_film_plays_the_run_and_slows_down_where_the_bond_breaks(run):
    s, lig, inter = loaded = run.load()
    film = build_film(run, loaded)
    span = spans(len(film))
    m = np.array([f.moment for f in film])
    assert not m[:span["interactions"][0]].any() and m[-1] == N - 1 and (np.diff(m) >= 0).all()
    play = np.diff(m)[span["interactions"][0]:span["orbit"][1] - 1]
    assert play.min() < 0.3 * play.max() and abs(m[span["interactions"][0]:][play.argmin()] - N / 2) < 3
    k = next(k for k, x in enumerate(inter) if x.kind == "metal")
    assert film[span["interactions"][0]].interactions[k] > 0.9 and k not in film[-1].interactions
    assert all(k not in f.interactions for f in with_contacts(film, s, inter, [j for j in range(len(inter)) if j != k]))
    own = in_frame(s, lig, inter)
    assert not check_camera(film, s.xyz[own], lambda t: s.motion.at(t)[own])


def test_the_camera_shows_the_bond_that_breaks_in_one_slow_move(run):
    s, lig, inter = loaded = run.load()
    film = build_film(run, loaded)
    k = next(k for k, x in enumerate(inter) if x.kind == "metal")
    f = next(f for f in film if f.moment >= N / 2 - 1)
    bond = s.motion.at(f.moment)[[inter[k].ligand_atoms[0], inter[k].target_atoms[0]]]
    assert np.linalg.norm(np.diff(bond @ f.camera.rotation[:2].T, axis=0)) > 0.8 * np.linalg.norm(np.diff(bond, axis=0))  # from the side
    zoom = np.diff(np.log([g.camera.distance for g in film]))
    assert np.abs(zoom).max() * FPS < 1.0  # never with a jump
    assert zoom[:spans(len(film))["interactions"][0]].max() < 1e-6  # on the way in only ever closer
    jump = np.linalg.norm(np.diff([g.camera.center for g in film], axis=0), axis=1)
    assert jump.max() < 0.6
    R = np.array([g.camera.rotation for g in film])
    speed = np.degrees(np.arccos(np.clip((np.einsum("kij,kij->k", R[1:], R[:-1]) - 1) / 2, -1, 1))) * 30
    play = spans(len(film))["interactions"][0]
    assert np.ptp(speed[play:]) < 0.5  # the same slow turn all the time
    for g in [g for g in film[play::20] if not g.closer]:  # the whole ligand and the bond
        assert np.abs(g.camera.to_screen(s.motion.at(g.moment)[in_frame(s, lig, inter)])[:, :2] / [16 / 9, 1]).max() < 1


def test_the_camera_goes_closer_where_the_bond_changes_and_back(run):
    s, lig, inter = loaded = run.load()
    k = next(k for k, x in enumerate(inter) if x.kind == "metal")
    ends = [inter[k].ligand_atoms[0], inter[k].target_atoms[0]]
    for own in (None, build_film(run, loaded)[-1].camera):  # also with the view of the user
        film = build_film(replace(run, user_view=own), loaded)
        change = next(f for f in film if f.moment >= N / 2)
        assert change.closer == 1 and change.camera.distance < 0.8 * film[-1].camera.distance and film[-1].closer == 0
        for f in film:
            if f.closer > 0.5:
                assert np.abs(f.camera.to_screen(s.motion.at(f.moment)[ends])[:, :2] / [16 / 9, 1]).max() < 0.8


def test_the_distance_told_is_the_one_in_the_file(run):
    from easyfilm.render.chart import chart, curves
    s, lig, inter = loaded = run.load()
    (name, values, _), = curves(s, inter)
    before = {str(e).upper(): x for e, x in zip(load(PDB).element, load(PDB).xyz)}
    bond = np.linalg.norm(before["RU"] - before["CL"])
    assert name.startswith("FLL") and " Ru\u2013CL" in name.upper().replace("RU", "Ru")
    assert np.abs(values[:N // 2] - bond).max() < 0.3 and np.abs(values[N // 2:] - bond - 3).max() < 0.3
    film = build_film(run, loaded)
    told = [f.told for f in film]
    assert all(t == int(t) and abs(t - f.moment) < 4 for t, f in zip(told, film)) and max(np.bincount(np.cumsum(np.diff(told) != 0))) >= 6
    assert np.asarray(chart(s, inter, film[400].told, film[400].moment, 360)).any()
    assert chart(*Project(PDB).load()[::2], None, None, 360) is None  # nothing changes: nothing to tell


def test_the_curve_is_in_the_picture_unless_it_is_not_wanted(run, tmp_path):
    s, lig, inter = loaded = run.load()
    film, pictures = build_film(run, loaded), []
    for on in (True, False):
        PymolRenderer(s, lig, inter, "draft", 4, (320, 180), distances=on).draw(film[-1], str(tmp_path / "x.png"))
        pictures.append(np.asarray(Image.open(tmp_path / "x.png")).astype(int))
    changed = np.argwhere(np.abs(pictures[0] - pictures[1]).max(2) > 20)
    low, high = changed.min(0), changed.max(0)
    assert len(changed) > 100 and (high[0] < 90 or low[0] > 90) and (high[1] < 160 or low[1] > 160)  # in one corner only


def test_the_ligand_can_have_a_name_of_its_own(run, tmp_path):
    from easyfilm.cli import main
    from easyfilm.render.chart import curves
    from easyfilm.render.job import RenderJob
    s, lig, inter = loaded = run.load()
    (old, *_), = curves(s, inter)
    (new, *_), = curves(s, inter, "Ru-dien")
    assert new == "Ru-dien " + old.split(" ", 1)[1]  # only the ligand; the rest is as before
    film, pictures = build_film(run, loaded), []
    for name in ("", "Ru-dien"):
        PymolRenderer(s, lig, inter, "draft", 4, (320, 180), ligand_name=name).draw(film[-1], str(tmp_path / "x.png"))
        pictures.append(np.asarray(Image.open(tmp_path / "x.png")).astype(int))
    assert np.abs(pictures[0] - pictures[1]).max() > 50
    named = replace(run, ligand_name="Ru-dien")
    named.save(tmp_path / "p.json")
    assert Project.open(tmp_path / "p.json").ligand_name == "Ru-dien"
    assert RenderJob(named, str(tmp_path), "draft").frame_dir != RenderJob(run, str(tmp_path), "draft").frame_dir
    for bad in ("Pt\u207a", "a\nb", "x" * 31):  # no such letter in the font, two lines, too long
        replace(run, ligand_name=bad).save(tmp_path / "bad.json")
        with pytest.raises(LoadError):
            Project.open(tmp_path / "bad.json")
        assert main(["make", run.structure_path, "--trajectory", run.trajectory_path, "--ligand-name", bad, "-o", str(tmp_path / "no")]) == 1
    assert not (tmp_path / "no").exists()


def test_a_real_bond_is_there_from_the_first_frame(run):
    s, lig, inter = loaded = run.load()
    film = build_film(run, loaded)
    k = next(k for k, x in enumerate(inter) if x.kind == "metal")
    assert all(f.interactions.get(k) == 1 for f in film[:spans(len(film))["interactions"][0]])
    assert set(film[0].interactions) == {k}  # the other contacts come later


def test_the_picture_moves_with_the_run(run, tmp_path):
    s, lig, inter = loaded = run.load()
    film = build_film(run, loaded)
    r = PymolRenderer(s, lig, inter, "draft", 4, (160, 90))
    for f in (film[300], film[-1]):
        r.draw(f, str(tmp_path / "x.png"))
        from pymol import cmd
        for name, atoms in r.drawn.items():
            assert np.allclose(cmd.get_coords(name, 1), s.motion.at(f.moment)[atoms], atol=1e-3)
            assert [a.name for a in cmd.get_model(name).atom] == list(s.name[atoms])


def test_what_does_not_fit_is_said(run, tmp_path):
    for p in (replace(run, reference_path=PDB), replace(run, structure_path="tests/data/5GWI.pdb"), replace(run, trajectory_path=PDB[:-3] + "nc"), Project("x.parm7")):
        with pytest.raises((LoadError, OSError)):
            p.load()
    run.save(tmp_path / "p.json")
    assert Project.open(tmp_path / "p.json").trajectory_path == run.trajectory_path
    assert RenderJob(run, str(tmp_path), "draft").frame_dir != RenderJob(Project(PDB), str(tmp_path), "draft").frame_dir


def test_the_users_view_is_the_one_on_the_screen(run):
    """The camera goes with the ligand; a view chosen late in the run must not have that way added twice."""
    from easyfilm.app.window import own_view
    s, lig, inter = loaded = run.load()
    s.motion.xyz[:, list(lig.atoms)] += np.linspace(0, 1, len(s.motion.xyz))[:, None, None] * np.array([12.0, 0, 0])
    k = 400
    film = build_film(run, loaded)
    seen = replace(film[k].camera, distance=film[k].camera.distance * 1.2)

    def place(film):
        c = film[k].camera
        return (s.motion.at(film[k].moment)[list(lig.atoms)].mean(0) - c.center) @ c.rotation.T / c.distance
    here = (s.motion.at(film[k].moment)[list(lig.atoms)].mean(0) - seen.center) @ seen.rotation.T / seen.distance
    new = build_film(replace(run, user_view=own_view(seen, s, lig, film[k].moment)), loaded)
    assert np.abs(place(new) - here)[:2].max() < 0.06


def _converted(tmp_path, pdb, kind, box=None, cut=None):
    """The same system as a trajectory of two frames, with a topology of another kind; `cut`: move the box border through this residue."""
    import MDAnalysis
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = MDAnalysis.Universe(pdb)
        if box:
            u.dimensions = [box] * 3 + [90.0] * 3
            u.atoms.positions -= u.select_atoms(cut).center_of_geometry()
            u.atoms.wrap(compound="atoms")
        top, run = str(tmp_path / f"top.{kind}"), str(tmp_path / "run.xtc")
        u.atoms.write(top)
        with MDAnalysis.Writer(run, len(u.atoms)) as w:
            w.write(u.atoms)
            w.write(u.atoms)
    return Project(top, trajectory_path=run)


@pytest.mark.parametrize("name", ["3FXZ", "3PTB", "5GWI"])
def test_a_topology_without_elements(tmp_path, name):
    """GROMACS gro files have only names. A metal taken for another element would lose all its bonds."""
    want = load(f"tests/data/{name}.pdb")
    got, _ = _converted(tmp_path, f"tests/data/{name}.pdb", "gro").read()
    key = lambda s: {tuple(np.round(x, 1)): e for x, e, k in zip(s.xyz, s.element, s.kind) if k not in ("water", "ion")}
    want, got = key(want), key(got)
    same = [want[k] == e for k, e in got.items() if k in want]
    assert len(same) > 0.8 * len(want) and all(same)


def test_blank_elements_are_filled_and_the_others_kept():
    import MDAnalysis
    from easyfilm.model.trajectory import _elements
    u = MDAnalysis.Universe.empty(6, n_residues=2, atom_resindex=[0, 0, 0, 1, 1, 1], trajectory=True)
    for k, v in dict(names=["Ru1", "C1", "CD1", "O", "H1", "EPW"], elements=["", "C", "", "O", "H", ""], masses=[101.07, 12.0, 112.41, 16.0, 1.0, 0.0],
                     resnames=["MOL", "WAT"]).items():
        u.add_TopologyAttr(k, v)
    u.atoms.positions = np.arange(18).reshape(6, 3) * 3.0
    assert _elements(u, np.array(["other"] * 3 + ["water"] * 3)).tolist() == ["Ru", "C", "Cd", "O", "H", "X"]


def test_bonds_of_a_pdb_topology_across_the_box(tmp_path):
    """A PDB file lists only a few bonds, and the box may cut the ligand in the first frame."""
    s = load("tests/data/3PTB.pdb")
    solid = s.subset(np.isin(s.kind, ["protein", "other"]))
    whole, lig, _ = _converted(tmp_path, "tests/data/3PTB.pdb", "pdb", box=70.0, cut="resname BEN").load()
    assert len(lig.atoms) == 9
    count = lambda t: sum(t.kind[a] == "protein" and t.kind[b] == "protein" for a, b in t.bonds)
    assert abs(count(whole) - count(solid)) <= 2


def test_insertion_codes_stay(tmp_path):
    s, found = _converted(tmp_path, "tests/data/3PTB.pdb", "pdb").read()
    assert found[0].label == "BEN  chain A 1" and "184A" in s.resid


def test_a_contact_that_changes_its_atoms_is_one_contact(run):
    """The nearest pair of carbons changes from frame to frame; the residue is there all the time."""
    from easyfilm.model.ligands import isolate
    from easyfilm.model.trajectory import follow
    s, found = run.read()
    s, lig = isolate(s, found[0])
    xyz = s.motion.xyz.copy()
    one, two = (int(np.flatnonzero((s.resid == "396") & (s.name == n))[0]) for n in ("CD1", "CD2"))
    xyz[::2, [one, two]] = xyz[::2, [two, one]]
    _, inter = follow(replace(s, motion=replace(s.motion, xyz=xyz)), lig)
    assert [i.share for i in inter if i.residue == "LEU A396" and i.kind == "hydrophobic"] == [1.0]


def test_a_file_that_is_still_being_copied_is_named_as_such(tmp_path):
    part = tmp_path / "all.dcd.filepart"
    part.write_bytes(b"x")
    with pytest.raises(LoadError, match="still being copied"):
        load_trajectory(str(part), str(part))


def test_water_and_free_ions_are_left_out_but_a_bound_ion_stays(tmp_path):
    atoms = [("ATOM", "O5'", "DG", 0, "O"), ("ATOM", "C5'", "DG", 1.4, "C"), ("HETATM", "MG", "MG", -2.1, "MG"), ("HETATM", "MG", "MG", 30, "MG"),
             ("HETATM", "NA", "Na+", -2.4, "NA"), ("HETATM", "CL", "Cl-", 20, "CL"), ("HETATM", "O", "WAT", 10, "O")]
    path = tmp_path / "wet.pdb"
    path.write_text("".join(f"{k:6s}{n:5d} {a:<4s} {r:>3s} A{n:4d}    {x:8.3f}{0:8.3f}{0:8.3f}  1.00  0.00          {e:>2s}\n" for n, (k, a, r, x, e) in enumerate(atoms, 1)) + "END\n")
    s = load_trajectory(str(path), str(path))
    assert list(s.element) == ["O", "C", "Mg"]


def test_the_molecules_are_calm_except_where_a_bond_changes():
    from easyfilm.model.trajectory import calming
    x = np.random.default_rng(0).normal(0, 1, (300, 5, 3)).astype(np.float32)
    x[150:] += 5
    y = np.tensordot(calming(300, [149]), x, 1)
    step = np.linalg.norm(np.diff(y, axis=0), axis=2).mean(1)
    assert step[20:110].max() < 0.1 and np.abs(y[143] - y[156]).mean() > 4  # the change itself is not smeared
    assert np.allclose(calming(4, []).sum(1), 1)
