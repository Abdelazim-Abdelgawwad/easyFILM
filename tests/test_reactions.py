"""Bonds that form or break without a metal: made-up runs of a small ligand between a few residues."""
import warnings
from dataclasses import replace

import numpy as np
import pytest

from easyfilm.check.checks import check_camera
from easyfilm.film.camera import bond_seen
from easyfilm.film.timeline import _changes, _sticks, build_film
from easyfilm.model.interactions import residue_name
from easyfilm.model.ligands import find_ligands
from easyfilm.model.structure import Structure, load
from easyfilm.model.trajectory import Motion, follow, reacts
from easyfilm.project import Project
from easyfilm.render.chart import curves

N = 60
#  number, name, element, residue, resid, kind, place
ATOMS = [
    ("C1", "C", "LIG", "1", "other", (0, 0, 0)), ("C2", "C", "LIG", "1", "other", (1.4, 0, 0)), ("C3", "C", "LIG", "1", "other", (2.1, 1.2, 0)),
    ("C4", "C", "LIG", "1", "other", (1.4, 2.4, 0)), ("C5", "C", "LIG", "1", "other", (0, 2.4, 0)), ("N6", "N", "LIG", "1", "other", (-0.7, 1.2, 0)),
    ("CL", "Cl", "LIG", "1", "other", (-0.9, -1.55, 0)), ("H6", "H", "LIG", "1", "other", (-1.7, 1.2, 0)),
    ("CA", "C", "CYS", "10", "protein", (0, 0, 6.0)), ("CB", "C", "CYS", "10", "protein", (0, 0, 4.8)), ("SG", "S", "CYS", "10", "protein", (0, 0, 3.4)),
    ("CB", "C", "ASP", "20", "protein", (-6.7, 1.2, 0)), ("CG", "C", "ASP", "20", "protein", (-5.2, 1.2, 0)), ("OD1", "O", "ASP", "20", "protein", (-4.2, 1.2, 0.6)), ("OD2", "O", "ASP", "20", "protein", (-4.9, 1.2, -1.2)),
    ("CB", "C", "SER", "30", "protein", (2.1, 5.8, 0)), ("OG", "O", "SER", "30", "protein", (1.4, 5.4, 0)),
    ("C1", "C", "SAM", "40", "other", (6.6, 1.2, 0)), ("C2", "C", "SAM", "40", "other", (5.2, 1.2, 0)),
]
AT = {f"{r}:{n}": k for k, (n, _, r, *_) in enumerate(ATOMS)}
BONDS = ["LIG:C1 LIG:C2", "LIG:C2 LIG:C3", "LIG:C3 LIG:C4", "LIG:C4 LIG:C5", "LIG:C5 LIG:N6", "LIG:C1 LIG:N6", "LIG:C1 LIG:CL", "LIG:N6 LIG:H6",
         "CYS:CA CYS:CB", "CYS:CB CYS:SG", "ASP:CB ASP:CG", "ASP:CG ASP:OD1", "ASP:CG ASP:OD2", "SER:CB SER:OG", "SAM:C1 SAM:C2"]


def made(moves, extra=(), noise=0.03):
    """moves: [(atoms, way, first sample, last sample)]"""
    name, element, resname, resid, kind, place = (np.array(x) for x in zip(*ATOMS))
    xyz = place + np.random.default_rng(0).normal(0, noise, (N, len(ATOMS), 3))
    for atoms, way, a, b in moves:
        xyz[:, [AT[x] for x in atoms.split()]] += np.clip((np.arange(N) - a) / max(1, b - a), 0, 1)[:, None, None] * np.array(way)
    n = len(ATOMS)
    bonds = {tuple(sorted(AT[x] for x in b.split())) for b in [*BONDS, *extra]}
    return Structure(xyz[0], element, name, resname, np.full(n, "A"), resid, np.full(n, ""), np.ones(n), np.zeros(n), kind, bonds,
                     Motion(xyz.astype(np.float32), np.arange(N), ({*()},) * N))


def changes(s):
    """({bond: samples where it changes}, structure, ligand, contacts)"""
    lig = next(x for x in find_ligands(s) if "LIG" in x.label)
    s, inter = follow(s, lig)
    found = {}
    for k, c in _changes(s, inter):
        ends = [f"{s.resname[i]}:{s.name[i]}" for i in inter[k].ligand_atoms + inter[k].target_atoms]
        found.setdefault(" ".join(sorted(ends)), []).append(c)
    return found, s, lig, inter


CYS = ("CYS:CA CYS:CB CYS:SG", (0, 0, -1.6), 25, 35)
SER = ("SER:CB SER:OG", (0, -1.55, 0), 45, 50)


def test_an_amino_acid_that_attacks_the_ligand():
    found, s, lig, inter = changes(made([CYS]))
    assert list(found) == ["CYS:SG LIG:C1"] and abs(found["CYS:SG LIG:C1"][0] - 32) < 4
    x = next(x for x in inter if x.kind == "covalent")
    assert x.residue == "CYS A10" and [c[0] for c in curves(s, inter)] == ["LIG1 C1\u2013CYS10 SG"]


def test_a_new_bond_is_drawn_in_the_colours_of_its_atoms():
    from easyfilm.render.look import COLORS
    from easyfilm.render.pymol_renderer import PymolRenderer
    s = made([CYS])
    _, s, lig, inter = changes(s.subset(s.resname != "SAM"))  # no cofactor in this one
    r = PymolRenderer(s, lig, inter, "draft", 4, (160, 90))
    a, b = r._ends(next(x for x in inter if x.kind == "covalent"))
    assert a == pytest.approx(COLORS["ef_ligC"], abs=0.01) and b == pytest.approx(COLORS["ef_S"], abs=0.01)


def test_residues_are_named_without_a_chain_that_tells_nothing():
    s = made([])
    assert residue_name(s, AT["ASP:CG"]) == "ASP20"
    s.chain[:8] = "B"  # the ligand has its own, the protein is still one
    assert residue_name(s, AT["ASP:CG"]) == "ASP20"
    s.chain[8:11] = "C"
    assert residue_name(s, AT["ASP:CG"]) == "ASP20 (A)"
    s.resname[11:15] = "DG5"
    assert residue_name(s, AT["ASP:CG"]) == "DG5 20 (A)"  # the first guanine of a strand, as Amber calls it


def test_two_bonds_that_form_one_after_the_other():
    found, s, lig, inter = changes(made([CYS, SER]))
    assert set(found) == {"CYS:SG LIG:C1", "LIG:C4 SER:OG"} and found["LIG:C4 SER:OG"][0] > found["CYS:SG LIG:C1"][0] + 5
    (_, _, a), (_, _, b) = curves(s, inter)
    assert a != b
    film = build_film(Project("x"), (s, lig, inter))
    for change in (c[0] for c in found.values()):
        f = next(f for f in film if f.moment >= change + 0.5)
        assert f.closer == 1
        ends = next(inter[k].ligand_atoms + inter[k].target_atoms for k, c in _changes(s, inter) if c == change)
        assert np.abs(f.camera.to_screen(s.motion.at(f.moment)[list(ends)])[:, :2] / [16 / 9, 1]).max() < 0.8


def seen(s, lig, inter):
    """How well every bond that changes is seen, at its worst moment in the film."""
    film, worst = build_film(Project("x"), (s, lig, inter)), []
    for k, change in _changes(s, inter):
        ends = [inter[k].ligand_atoms[0], inter[k].target_atoms[0]]
        others = np.setdiff1d(np.flatnonzero(s.element != "H"), ends)
        thin = np.isin(others, _sticks(s, lig, inter))
        worst.append(min(bond_seen([(*x[ends], x[others[thin]], x[others[~thin]])], f.camera.rotation[2])[0]
                         for f in film[::20] if f.moment > change for x in [s.motion.at(f.moment)]))
    return worst


@pytest.mark.parametrize("ser", [SER, (SER[0], SER[1], 25, 35)])
def test_both_bonds_can_be_seen(ser):
    """Not one of them perfectly and the other behind the ligand."""
    _, *made_up = changes(made([CYS, ser]))
    assert len(worst := seen(*made_up)) == 2 and min(worst) > 0.5


def test_both_bonds_can_be_seen_inside_a_protein():
    s = load("tests/data/3PTB.pdb")
    atom = lambda resid, name: int(np.flatnonzero((s.resid == resid) & (s.name == name) & (s.kind != "water"))[0])
    ben = lambda name: int(np.flatnonzero((s.resname == "BEN") & (s.name == name))[0])
    xyz = np.repeat(s.xyz[None], N, 0).astype(np.float32)
    share = dict(CA=0.33, CB=0.66, OD2=0.5)  # the side chain comes along; the other oxygen stays behind
    for resid, end, to, first in (("190", "OG", "N2", 15), ("189", "OD1", "N1", 40)):
        way = s.xyz[ben(to)] - s.xyz[atom(resid, end)]
        way = way * (1 - 1.45 / np.linalg.norm(way))
        for name in {"190": ("CA", "CB", "OG"), "189": ("CA", "CB", "CG", "OD1", "OD2")}[resid]:
            xyz[:, atom(resid, name)] += np.clip((np.arange(N) - first) / 5, 0, 1)[:, None] * way * share.get(name, 1)
    s = replace(s, motion=Motion(xyz, np.arange(N), ({*()},) * N))
    lig = next(x for x in find_ligands(s) if "BEN" in x.label)
    s, inter = follow(s, lig)
    assert len(worst := seen(s, lig, inter)) == 2 and min(worst) > 0.4  # no direction gives more than 0.5 here


def test_two_bonds_that_form_together():
    found, *_ = changes(made([CYS, (SER[0], SER[1], 25, 35)]))
    assert set(found) == {"CYS:SG LIG:C1", "LIG:C4 SER:OG"}


def test_a_group_that_leaves_while_another_comes():
    found, s, lig, _ = changes(made([CYS, ("LIG:CL", (-1.2, -2.0, 0), 25, 35)]))
    assert set(found) == {"CYS:SG LIG:C1", "LIG:C1 LIG:CL"}
    assert not any(set(b) == {AT["LIG:C1"], AT["LIG:CL"]} for b in s.bonds)  # or it would be drawn as a long stick


def test_a_proton_that_goes_to_an_amino_acid():
    found, *_ = changes(made([("LIG:H6", (-1.5, 0, 0.4), 25, 35)]))
    assert set(found) == {"LIG:H6 LIG:N6", "ASP:OD1 LIG:H6"} and abs(found["LIG:H6 LIG:N6"][0] - found["ASP:OD1 LIG:H6"][0]) <= 1


def test_a_bond_with_a_cofactor():
    found, *_ = changes(made([("SAM:C1 SAM:C2", (-1.55, 0, 0), 25, 35)]))
    assert set(found) == {"LIG:C3 SAM:C2"}


def test_a_bond_between_two_amino_acids_next_to_the_ligand():
    found, s, lig, inter = changes(made([("CYS:CA CYS:CB CYS:SG", (0, 0, 2), 0, 0), ("ASP:CB ASP:CG ASP:OD1 ASP:OD2", (4.2, -1.2, 3.1), 25, 35)]))
    assert set(found) == {"ASP:OD1 CYS:SG"}


def test_the_topology_of_the_product():
    """It lists the bond that is only there at the end."""
    found, s, *_ = changes(made([CYS], extra=["CYS:SG LIG:C1"]))
    assert list(found) == ["CYS:SG LIG:C1"]
    found, s, *_ = changes(made([], extra=["CYS:SG LIG:C1"]))
    assert not found and (AT["LIG:C1"], AT["CYS:SG"]) not in s.bonds


def test_nothing_reacts_in_an_ordinary_run():
    close = ("ASP:CB ASP:CG ASP:OD1 ASP:OD2", (0.9, 0, -0.6), 0, 20)  # a short hydrogen bond, 1.6 A
    found, s, lig, inter = changes(made([close], noise=0.05))
    assert not found and not any(x.kind == "covalent" for x in inter) and not reacts(s, lig)


def test_the_ligand_that_reacts_is_the_first_choice():
    s = made([CYS])
    lig = next(x for x in find_ligands(s) if "LIG" in x.label)
    assert reacts(s, lig)


def test_water_that_reacts_is_kept(tmp_path):
    import MDAnalysis
    s = made([])
    n = len(ATOMS)
    keep = [k for k in range(n) if ATOMS[k][0] != "H6"]
    lines = [(ATOMS[k][0], ATOMS[k][1], ATOMS[k][2], int(ATOMS[k][3]), ATOMS[k][5]) for k in keep]
    for r, z in ((50, -3.2), (51, -9)):
        lines += [("O", "O", "WAT", r, (0, 0, z)), ("H1", "H", "WAT", r, (0.76, 0, z - 0.59)), ("H2", "H", "WAT", r, (-0.76, 0, z - 0.59))]
    top = tmp_path / "x.pdb"
    top.write_text("CRYST1   60.000   60.000   60.000  90.00  90.00  90.00 P 1           1\n" + "".join(
        f"{'HETATM' if r in ('LIG', 'SAM', 'WAT') else 'ATOM  '}{k + 1:5d} {a:<4s} {r:3s} A{i:4d}    {x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}  1.00  0.00          {e.upper():>2s}\n"
        for k, (a, e, r, i, x) in enumerate(lines)) + "END\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = MDAnalysis.Universe(str(top))
        first = u.atoms.positions.copy()
        near = u.select_atoms("resid 50").indices
        with MDAnalysis.Writer(str(tmp_path / "x.dcd"), len(first)) as w:
            for k in range(N):
                x = first.copy()
                x[near, 2] += 1.75 * np.clip((k - 25) / 10, 0, 1)
                u.atoms.positions = x % 60
                w.write(u.atoms)
    p = Project(str(top), trajectory_path=str(tmp_path / "x.dcd"), ligand_label="A:1")
    s, lig, inter = p.load()
    assert set(s.resid[s.kind == "water"]) == {"50"}  # and not the other one
    k, change = _changes(s, inter)[0]
    assert inter[k].residue == "WAT A50" and abs(change - 32) < 4
    from pymol import cmd

    from easyfilm.render.pymol_renderer import PymolRenderer
    PymolRenderer(s, lig, inter, "draft", 4, (160, 90))
    assert cmd.count_atoms("others and resn WAT and elem O and rep sticks") == 1


def test_the_proton_that_moves_is_drawn():
    from pymol import cmd

    from easyfilm.render.pymol_renderer import PymolRenderer
    s = made([("LIG:H6", (-1.5, 0, 0.4), 25, 35)])
    _, s, lig, inter = changes(s)
    PymolRenderer(s, lig, inter, "draft", 4, (160, 90))
    assert cmd.count_atoms("lig and elem H") == 1


def test_a_cofactor_that_reacts_is_drawn_like_the_ligand():
    from pymol import cmd

    from easyfilm.render.pymol_renderer import PymolRenderer
    _, s, lig, inter = changes(made([("SAM:C1 SAM:C2", (-1.55, 0, 0), 25, 35)]))
    PymolRenderer(s, lig, inter, "draft", 4, (160, 90))
    assert float(cmd.get_bond("stick_radius", "others")[0][1][0][2]) == pytest.approx(float(cmd.get("stick_radius", "lig")))


def test_the_closing_card_turns_to_where_the_new_bond_is_not_behind_a_neighbour():
    """A bond between two atoms, with a third one, bonded to the first, whose stick crosses it in the last picture."""
    from easyfilm.film.scene import Camera, FrameScene
    from easyfilm.film.timeline import LOOK, _closing, _to_new_bonds
    _, s, lig, inter = changes(made([CYS]))
    k = next(k for k, _ in _changes(s, inter))
    x, i, j = s.motion.at(N - 1), inter[k].ligand_atoms[0], inter[k].target_atoms[0]
    n = AT["LIG:C2"]
    along, beside = x[j] - x[i], x[n] - x[i]
    view = 0.8 * beside - 0.75 * along  # from here the neighbour's stick lies over the bond
    view /= np.linalg.norm(view)
    up = np.cross(view, along)
    up /= np.linalg.norm(up)
    last = FrameScene(0, Camera(np.array([np.cross(up, view), up, view]), x[i], 40.0), {}, moment=N - 1)

    def apart(cam):
        """Least distance on the screen between the outer half of the bond and the neighbour's stick, in Angstrom."""
        flat = lambda a, b, f: (x[a] + np.outer(f, x[b] - x[a])) @ cam.rotation[:2].T
        return np.linalg.norm(flat(i, j, np.linspace(0.5, 1, 9))[:, None] - flat(i, n, np.linspace(0, 1, 9))[None], axis=2).min()
    held = x[list(lig.atoms)]
    look = _to_new_bonds(s, lig, inter, last, held, 16 / 9)
    end = _closing(last, 0.0, held, 16 / 9, look)[-1].camera
    assert 0 < np.hypot(*look) <= LOOK[1] and apart(last.camera) < 0.1 and apart(end) > 0.5
    gone = replace(s, motion=replace(s.motion, tracks=tuple(t[::-1] for t in s.motion.tracks)))  # the bond breaks: nothing new to show
    assert _to_new_bonds(gone, lig, inter, last, held, 16 / 9) == (0.0, 0.0)


def test_the_closing_card_is_close_to_the_new_bond_with_the_whole_residue():
    s = made([CYS])
    s.xyz[AT["LIG:CL"]] += (0, -16, 0)  # an end of the ligand far from the bond does not keep the camera away
    s.motion.xyz[:, AT["LIG:CL"]] += (0, -16, 0)
    _, s, lig, inter = changes(s)
    film = build_film(Project("x", closing=True), (s, lig, inter))
    end, x = film[-1].camera, s.motion.at(N - 1)
    residue = [AT[f"CYS:{n}"] for n in ("CA", "CB", "SG")]
    ring = [AT[f"LIG:{n}"] for n in ("C1", "C2", "C3", "C4", "C5", "N6")]
    across, up, _ = end.to_screen(x[residue + ring]).T
    assert across.min() > -0.2 and across.max() < 0.9 * 16 / 9 and np.abs(up).max() < 0.95  # beside the words, away from the edge
    assert end.distance < 0.7 * film[-121].camera.distance
    assert not check_camera(film, x[residue + ring])
    whole = list(lig.atoms)
    assert np.abs(end.to_screen(x[whole])[:, :2] / [16 / 9, 1]).max() > 1  # its far end is out of the picture, and that is no fault
    assert not [f for f in check_camera(film, s.xyz[whole], lambda m: s.motion.at(m)[whole]) if f.check == "frame"]
