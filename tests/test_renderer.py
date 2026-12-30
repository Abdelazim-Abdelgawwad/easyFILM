from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest
from PIL import Image

from easyfilm.film.scene import Camera, FrameScene
from easyfilm.model.interactions import find_interactions
from easyfilm.model.ligands import find_ligands, isolate
from easyfilm.model.structure import load
from easyfilm.project import Project
from easyfilm.render.pymol_renderer import PymolRenderer

SIZE = (320, 180)


@lru_cache
def system(name):
    s = load(f"tests/data/{name}.pdb")
    s, lig = isolate(s, find_ligands(s)[0])
    return s, lig, find_interactions(s, lig)


def renderer(name, size=SIZE):
    return PymolRenderer(*system(name), "draft", threads=4, size=size)


def scene(name, distance=60.0, front=8.0, **opacity):
    s, lig, inter = system(name)
    cam = Camera(np.eye(3), s.xyz[list(lig.atoms)].mean(0), distance)
    full = {"target": 1.0, "surface": 0.0, "residues": 1.0, "ligand": 1.0, "faded": 0.0} | opacity
    return FrameScene(0, cam, full, {k: 1.0 for k in range(len(inter))}, frozenset(), front)


def pixels(r, sc, path):
    r.draw(sc, str(path))
    im = Image.open(path)
    assert im.mode == "RGB"
    return np.asarray(im).astype(int)


def test_draw_size_white_corners_repeatable_and_no_leftovers(tmp_path):
    r = renderer("3FXZ")
    whole = scene("3FXZ", distance=350.0, front=None)
    a = pixels(r, whole, tmp_path / "a.png")
    assert a.shape == (180, 320, 3) and (a[[0, 0, -1, -1], [0, -1, 0, -1]] == 255).all()
    assert (a < 200).any()
    pixels(r, scene("3FXZ", target=0.3), tmp_path / "other.png")
    again = pixels(r, whole, tmp_path / "b.png")
    assert np.abs(a - again).max() <= 40 and (a != again).any(2).sum() < 20  # PyMOL rounds up to 5 edge pixels differently; a leftover changes 76 or more
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.png", "b.png", "other.png"]


def test_ligand_is_drawn(tmp_path):
    r = renderer("3FXZ")
    on, off = (pixels(r, scene("3FXZ", ligand=v), tmp_path / f"{v}.png") for v in (1.0, 0.0))
    assert ((on != off).any(2)).mean() > 0.005


def test_all_six_metal_bonds_are_in_pymol():
    from pymol import cmd
    renderer("3FXZ")
    m = cmd.get_model("lig")
    ru = next(k for k, a in enumerate(m.atom) if a.symbol == "Ru")
    assert sum(ru in b.index for b in m.bond) == 6


def test_protein_and_dna_have_different_colours():
    from pymol import cmd
    renderer("5GWI")
    seen = {}
    for kind, sel in (("protein", "target and polymer.protein"), ("nucleic", "target and polymer.nucleic")):
        seen[kind] = set()
        cmd.iterate(sel, "seen.add(color)", space={"seen": seen[kind]})
    assert seen["protein"] and seen["nucleic"] and not seen["protein"] & seen["nucleic"]


def test_only_the_asked_interactions_are_drawn(tmp_path):
    r, sc = renderer("3FXZ"), scene("3FXZ", residues=0.0)
    none = pixels(r, replace(sc, interactions={}), tmp_path / "0.png")
    one = pixels(r, replace(sc, interactions={0: 1.0}), tmp_path / "1.png")
    both = pixels(r, replace(sc, interactions={0: 1.0, 1: 1.0}), tmp_path / "2.png")
    assert (none != one).any() and (one != both).any()
    hidden = pixels(r, replace(sc, interactions={0: 0.0}), tmp_path / "3.png")
    assert np.abs(none - hidden).max() <= 8 < np.abs(none - one).max()  # PyMOL rounds a few edge pixels differently


@pytest.mark.parametrize("key", ["surface", "ligand", "residues", "target"])
def test_no_flicker_when_something_fades_in(tmp_path, key):
    """The earlier films popped when a nearly clear surface was switched on or off."""
    r = renderer("3FXZ", size=(240, 135))
    im = [pixels(r, scene("3FXZ", **{key: k / 100}), tmp_path / f"{k}.png") for k in range(11)]
    step = np.array([np.abs(a - b).mean() for a, b in zip(im, im[1:])])
    for k in range(1, 9):
        assert step[k] <= 3 * max(step[k - 1], step[k + 1]) + 0.02, (k, step)
    assert step[0] <= 3 * step[1] + 0.02, step


@pytest.mark.parametrize("key", ["ligand", "residues", "target", "faded"])
def test_no_pop_when_something_becomes_solid(tmp_path, key):
    r = renderer("3FXZ", size=(240, 135))
    s = system("3FXZ")[0]
    ghosts = frozenset(zip(s.chain[:900].tolist(), s.resid[:900].tolist())) if key == "faded" else frozenset()
    im = [pixels(r, replace(scene("3FXZ", **{key: k / 100}), faded=ghosts), tmp_path / f"{k}.png") for k in range(94, 101)]
    step = np.array([np.abs(a - b).mean() for a, b in zip(im, im[1:])])
    assert step[-1] <= 3 * step[-2] + 0.02, step


def test_porcelain_colours():
    from pymol import cmd
    renderer("5GWI")

    def rgb(sel):
        seen = set()
        cmd.iterate(sel, "seen.add(color)", space={"seen": seen})
        return [np.array(cmd.get_color_tuple(c)) for c in seen]

    protein, dna = rgb("target and polymer.protein"), rgb("target and polymer.nucleic")
    assert all(np.ptp(c) < 0.1 and c.min() > 0.75 for c in protein)  # near white, no hue
    assert all(np.ptp(c) > 0.3 for c in dna)
    assert min(np.abs(a - b).max() for a in rgb("lig and elem C") for b in rgb("lig and elem N")) > 0.35


def test_beads_move_and_close_the_loop(tmp_path):
    r, sc = renderer("3FXZ"), scene("3FXZ")
    a, b, c = (pixels(r, replace(sc, flow=f), tmp_path / f"{f}.png") for f in (0.0, 0.5, 1.0))
    assert np.abs(a - b).max() > 40 and np.abs(a - c).max() <= 8


def test_haze_ends_in_white(tmp_path):
    """What lies behind the back plane is gone and nothing just before it stands out."""
    r = renderer("5GWI")
    sc = replace(scene("5GWI", residues=0.0, ligand=0.0), interactions={}, back=30.0)
    shown = pixels(r, sc, tmp_path / "a.png")
    nearer = pixels(r, replace(sc, back=29.0), tmp_path / "b.png")
    assert np.abs(shown - nearer).max() < 40


def test_visible_fraction():
    r = renderer("3FXZ")
    beside = r.visible_fraction(scene("3FXZ"))
    assert beside <= 1.0  # shadows of the ligand on the target are not the ligand
    clear = r.visible_fraction(scene("3FXZ", target=0.0, residues=0.0))
    walled = r.visible_fraction(scene("3FXZ", surface=1.0, front=None))
    assert clear > 0.98 and walled < 0.2


def test_the_right_residues_become_ghosts(tmp_path):
    from pymol import cmd
    r, wanted = renderer("5GWI"), {("B", "770"), ("D", "13"), ("F", "9")}
    r.draw(replace(scene("5GWI"), faded=frozenset(wanted)), str(tmp_path / "a.png"))
    found = set()
    cmd.iterate("_ghosts", "found.add((chain, resi))", space={"found": found})
    assert found == wanted


def test_ghosts_stop_blocking():
    s, lig, _ = system("5GWI")
    r = renderer("5GWI")
    everything = frozenset(zip(s.chain.tolist(), s.resid.tolist()))
    sc = scene("5GWI", residues=0.0, front=None)
    assert r.visible_fraction(sc) < 0.8
    assert r.visible_fraction(replace(sc, faded=everything)) > 0.9


def test_the_live_view_becomes_the_same_camera(tmp_path):
    """'Use this view' after the molecule was turned and pushed aside."""
    from types import SimpleNamespace

    from pymol import cmd
    from easyfilm.app.viewer import Viewer
    r, sc = renderer("3FXZ"), scene("3FXZ")
    r._camera(sc)
    cmd.turn("y", 40)
    cmd.turn("x", -15)
    cmd.move("x", 4)
    cmd.move("y", -3)
    r._apply(sc)
    want = np.asarray(r._shoot(SIZE)).astype(int)
    cam = Viewer.camera(SimpleNamespace(view=SimpleNamespace(cmd=cmd)))
    got = pixels(r, replace(sc, camera=cam), tmp_path / "film.png")
    assert np.abs(want - got).mean() < 0.5


def test_a_residue_bonded_to_the_ligand_is_drawn_like_the_ligand():
    from pymol import cmd
    s, lig, inter = system("5GWI")
    n7 = next(i for i in np.flatnonzero((s.chain == "D") & (s.resid == "13")) if s.name[i] == "N7")
    r = PymolRenderer(s, lig, (*inter, replace(inter[0], kind="metal", ligand_atoms=lig.atoms[:1], target_atoms=(int(n7),))), "draft", 4, SIZE)
    for look in ("cpk", "licorice"):
        r.set_look("porcelain", look)
        base = "target and chain D and resi 13"
        assert cmd.count_atoms(f"{base} and rep sticks") == cmd.count_atoms(base)
        radius = [v for _, bonds in cmd.get_bond("stick_radius", base) for *_, v in bonds]
        assert radius and np.allclose([float(v) for v in radius], float(cmd.get("stick_radius", "lig")))
    assert cmd.count_atoms("target and chain D and resi 13 and name N1+C2+C8+C1' and rep cartoon") == 0  # no glass rings
    assert cmd.count_atoms("target and chain D and resi 13 and name P+C4' and rep cartoon") == 2  # the strand goes on


@pytest.mark.parametrize("entry, label", [("3PTB", "A:189"), ("5GWI", "D:13")])
def test_the_chain_goes_on_through_a_chosen_residue(entry, label):
    from pymol import cmd
    PymolRenderer(*Project(f"tests/data/{entry}.pdb", ligand_label=label).load(), size=SIZE)
    chain, resid = label.split(":")
    here = f"target and chain {chain} and resi {resid}"
    assert cmd.count_atoms(f"{here} and rep cartoon and name CA+P") == 1
    assert cmd.count_atoms(f"{here} and rep cartoon and name N1") == 0  # its base is drawn as the ligand


def test_a_base_is_glass_or_sticks_never_both():
    """DA12 and DG13 of 5GWI touch the ligand: once they are sticks, no glass base may lie over them."""
    from pymol import cmd
    r = renderer("5GWI")
    rings = lambda name: cmd.count_atoms(f"{name} and chain D and resi 12+13 and name N1+C2+C8+C1' and rep cartoon")
    on = lambda: set(cmd.get_names("objects", 1))
    r._apply(scene("5GWI", residues=0.0))
    assert rings("target") == 0 and rings("glass") == 8 and "glass" in on()  # the DNA has no gap before the sticks come
    assert cmd.count_atoms("target and chain D and resi 12+13 and name P+C4' and rep cartoon") == 4  # the strand goes on
    r._apply(scene("5GWI"))
    assert "residues" in on() and "glass" not in on()
    assert {"sugar", "links"} <= on()
    assert rings("sugar") == 2 and cmd.count_atoms("sugar and name N9") == 0  # glass for the sugars only (their C1')
    r._apply(scene("5GWI", target=0.0, residues=0.0))
    assert "glass" not in on()
    r._apply(replace(scene("5GWI", residues=0.0), partners=frozenset()))
    assert rings("target") == 8 and "glass" not in on()  # no sticks any more: the DNA as it was
    halves = r._apply(scene("5GWI", residues=0.5))
    assert "glass" not in on()
    for switch, _ in halves:
        switch(False)
    assert "glass" in on()  # the two pictures that are mixed


def test_the_closing_card_leaves_the_protein_alone(monkeypatch):
    """Making the cartoon of 5GWI anew takes seconds: it is only switched off. What is bonded to the ligand stays."""
    from pymol import cmd
    s, lig, inter = system("5GWI")
    n7 = next(i for i in np.flatnonzero((s.chain == "D") & (s.resid == "13")) if s.name[i] == "N7")
    r = PymolRenderer(s, lig, (*inter, replace(inter[0], kind="metal", ligand_atoms=lig.atoms[:1], target_atoms=(int(n7),))), "draft", 4, SIZE)
    seen = []
    monkeypatch.setattr(r, "_shoot", lambda size: seen.append(set(cmd.get_names("objects", 1))) or Image.new("RGB", size))
    monkeypatch.setattr(cmd, "rebuild", lambda *a, **k: pytest.fail("rebuilt"))
    r._without_target(scene("5GWI"))
    assert len(seen) == 2 and all("kept" in x and not x & {"target", "others", "glass"} for x in seen)
    assert cmd.count_atoms("kept and rep sticks") == cmd.count_atoms("target and chain D and resi 13") == cmd.count_atoms("kept")
    assert "kept" not in cmd.get_names("objects", 1)


def ends(r, names):
    """Atoms of DNA drawn in these objects that miss a bond they have in the structure."""
    from pymol import cmd
    at, drawn = {}, set()
    for name in names.split():
        here = {}
        cmd.iterate(f"{name} and rep sticks", "here[index] = (chain, resi, name)", space=dict(here=here))
        at |= dict.fromkeys(here.values())
        for b in cmd.get_model(f"{name} and rep sticks").bond:
            a = cmd.get_model(f"{name} and rep sticks").atom
            drawn.add(frozenset((x.chain, x.resi, x.name) for x in (a[k] for k in b.index)))
    s, key = r.s, lambda i: (str(r.s.chain[i]), str(r.s.resid[i]), str(r.s.name[i]))
    return {(key(i)[1], key(i)[2]) for b in s.bonds for i, j in (b, b[::-1])
            if s.kind[i] == "nucleic" and "H" not in (s.element[i], s.element[j]) and key(i) in at and frozenset((key(i), key(j))) not in drawn}


def test_a_base_keeps_every_bond_down_to_its_strand():
    """Sticks for the base; its sugar like the rest of the DNA, joined by the real bonds. If the sugar touches the ligand it is sticks too."""
    from pymol import cmd
    s, lig, inter = system("5GWI")
    r = renderer("5GWI")
    ring = {"C1'", "C2'", "C3'", "C4'", "O4'"}  # drawn by the glass of the sugar
    assert {n for _, n in ends(r, "residues links")} - ring <= {"P"}  # which is inside the strand
    one = {"D/12/C1'-N9", "D/12/C4'-C5'", "D/12/C5'-O5'", "D/12/O5'-P", "D/12/C3'-O3'"}
    model = cmd.get_model("links and resi 12")
    assert one <= {f"{a.chain}/{a.resi}/" + "-".join(sorted((a.name, b.name))) for a, b in ((model.atom[i], model.atom[j]) for i, j in (x.index for x in model.bond))}
    sugar = next(i for i in np.flatnonzero((s.chain == "D") & (s.resid == "13")) if s.name[i] == "C2'")
    r = PymolRenderer(s, lig, (*inter, replace(inter[0], kind="hydrophobic", target_atoms=(int(sugar),))), "draft", 4, SIZE)
    assert r.held == {("D", "12")}
    assert {n for i, n in ends(r, "residues") if i != "12"} <= {"P"}


def test_an_amino_acid_in_a_sheet_is_joined_to_its_ribbon():
    """The flat ribbon of a sheet passes beside the atoms: the real bonds of the backbone go to it. In a helix or a loop it goes through them."""
    from pymol import cmd
    s, lig, inter = system("3FXZ")
    r = renderer("3FXZ")
    assert r.sheets
    chain, resid = next(x for x in sorted(r.sheets) if (s.name[(s.chain == x[0]) & (s.resid == x[1])] == "CB").any() and (x[0], str(int(x[1]) - 1)) in r.sheets and (x[0], str(int(x[1]) + 1)) in r.sheets)
    cb = next(i for i in np.flatnonzero((s.chain == chain) & (s.resid == resid)) if s.name[i] == "CB")
    r = PymolRenderer(s, lig, (replace(inter[0], kind="hydrophobic", target_atoms=(int(cb),)),), "draft", 4, SIZE)
    model = cmd.get_model("links")
    n = int(resid)
    assert {frozenset((model.atom[i].resi + model.atom[i].name, model.atom[j].resi + model.atom[j].name)) for i, j in (b.index for b in model.bond)} == {
        frozenset(x) for x in ((f"{n - 1}C", f"{n}N"), (f"{n}N", f"{n}CA"), (f"{n}CA", f"{n}C"), (f"{n}C", f"{n + 1}N"))}
    on = lambda: set(cmd.get_names("objects", 1))
    r._apply(replace(scene("3FXZ"), interactions={}))
    assert "links" in on()
    r._apply(replace(scene("3FXZ", residues=0.0), interactions={}))
    assert "links" not in on()
    r._apply(replace(scene("3FXZ"), partners=frozenset(), interactions={}))
    assert "links" not in on()
