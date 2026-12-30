"""The user's choice of how the protein and the ligand are drawn."""
import json
import time
from dataclasses import replace

import gemmi
import numpy as np
import pytest

from easyfilm.model.structure import LoadError
from easyfilm.film.timeline import build_film, with_look
from easyfilm.project import Project
from easyfilm.render.job import RenderJob
from easyfilm.render.look import LIGAND_COLORS, LIGAND_LOOKS, PROTEIN_LOOKS
from easyfilm.render.pymol_renderer import SKIN_WIDTH, SURFACE_FLOOR, PymolRenderer
from test_renderer import SIZE, pixels, renderer, scene, system


def test_every_look_gives_another_picture_and_the_first_comes_back(tmp_path):
    r = renderer("3FXZ")
    sc = scene("3FXZ")
    first = pixels(r, sc, tmp_path / "x.png")
    seen = [first]
    for looks in [(p, "licorice") for p in list(PROTEIN_LOOKS)[1:]] + [("porcelain", x) for x in list(LIGAND_LOOKS)[1:]]:
        r.set_look(*looks)
        im = pixels(r, scene("3FXZ", surface=PROTEIN_LOOKS[looks[0]][4]), tmp_path / "x.png")
        assert all((np.abs(im - x).max(2) > 10).mean() > 0.003 for x in seen), looks
        seen.append(im)
    r.set_look("porcelain", "licorice")
    assert (np.abs(pixels(r, sc, tmp_path / "x.png") - first).max(2) > 10).sum() < 5


def test_the_carbons_of_the_ligand_take_the_colour_chosen_and_nothing_else_does():
    from pymol import cmd
    r = renderer("3FXZ")

    def colors(which):
        out = []
        cmd.iterate(which, "out.append(color)", space=dict(out=out))
        return {cmd.get_color_tuple(c) for c in out}
    others = colors("not (lig and elem C)")
    for name, rgb in LIGAND_COLORS.items():
        r.set_look("porcelain", "cpk", name)
        assert len(colors("lig and elem C")) == 1 and np.allclose(list(colors("lig and elem C"))[0], rgb, atol=0.01)
        assert colors("not (lig and elem C)") == others and r.carbon == rgb
    r.set_look("porcelain", "licorice")
    assert r.carbon == LIGAND_COLORS["violet"]


def test_glass_lets_the_background_through_and_stays_glass_after_ghosts(tmp_path):
    r = renderer("3FXZ")
    sc = scene("3FXZ", ligand=0.0, residues=0.0)
    r.set_look("glass", "licorice")
    glass = pixels(r, sc, tmp_path / "g.png")
    s = r.s
    ghosts = frozenset(list(zip(s.chain[r.target], s.resid[r.target]))[:400])
    r.draw(replace(sc, faded=ghosts), str(tmp_path / "x.png"))
    after = pixels(r, replace(sc, faded=ghosts, opacity=sc.opacity | dict(faded=1.0)), tmp_path / "x.png")
    assert (np.abs(after - glass).max(2) > 10).mean() < 0.002


def test_the_glass_surface_stays_all_through_the_film_and_is_clearer_near_the_ligand():
    p = Project("tests/data/3FXZ.pdb", protein_look="surface")
    a = [s.opacity["surface"] for s in build_film(p)]
    assert min(a) >= SURFACE_FLOOR and a[0] == PROTEIN_LOOKS["surface"][4] > a[-1]
    assert max(abs(np.diff(a))) < 0.01
    glass = build_film(replace(p, protein_look="glass"))
    assert not any(s.opacity["surface"] for s in glass)
    assert [s.opacity["surface"] for s in with_look(glass, "surface")] == a


def test_the_surface_is_one_closed_skin_and_the_same_in_the_window_and_in_the_film(tmp_path):
    """PyMOL's own surface was jagged and full of gaps at draft quality, which is also what the window shows."""
    sc = scene("3FXZ", distance=250.0, front=None, target=0.0, residues=0.0, ligand=0.0, surface=1.0)
    sc = replace(sc, interactions={})
    draft, final = (pixels(PymolRenderer(*system("3FXZ"), q, 4, SIZE), sc, tmp_path / "s.png") for q in ("draft", "final"))
    assert (np.abs(draft - final).max(2) > 10).mean() < 0.001
    skin = (final < 250).any(2)
    rows = [np.flatnonzero(np.diff(np.r_[0, row, 0].astype(int))) for row in skin if row.any()]
    assert skin.mean() > 0.05 and np.mean([len(x) for x in rows]) < 3.5  # hardly any holes along a line of the picture


def test_the_skin_of_a_large_protein_is_made_at_once():
    """PyMOL's own density took 7 s for 5GWI, and the window stood still."""
    r = renderer("5GWI", (32, 18))
    start = time.time()
    r._surface()
    assert time.time() - start < 1.5
    at = r.s.xyz[r.skin][::500]  # one gaussian per atom, against the plain sum
    grid, low, step = r._density()
    k = np.round((at - low) / step).astype(int)
    d2 = ((low + k * step)[:, None] - r.s.xyz[r.skin][None]) ** 2
    z = np.array([gemmi.Element(str(e)).atomic_number for e in r.s.element[r.skin]])
    plain = (z * np.exp(-d2.sum(2) / (2 * SKIN_WIDTH ** 2))).sum(1) / (2 * np.pi * SKIN_WIDTH ** 2) ** 1.5
    assert np.allclose(grid[tuple(k.T)], plain, rtol=0.03)


def test_only_the_protein_gets_a_surface_so_a_ligand_inside_dna_can_be_seen():
    r = renderer("5GWI", (32, 18))
    assert set(r.s.kind[r.skin]) == {"protein"}


def test_looks_are_saved_checked_and_change_the_pictures(tmp_path):
    p = Project("tests/data/3FXZ.pdb", protein_look="glass", ligand_look="spheres", ligand_color="dark")
    p.save(tmp_path / "p.json")
    q = Project.open(tmp_path / "p.json")
    assert (q.protein_look, q.ligand_look, q.ligand_color) == ("glass", "spheres", "dark")
    d = p.as_dict()
    for k in ("protein_look", "ligand_look", "ligand_color"):
        (tmp_path / "bad.json").write_text(json.dumps(d | {k: "neon"}))
        with pytest.raises(LoadError):
            Project.open(tmp_path / "bad.json")
        (tmp_path / "old.json").write_text(json.dumps({a: b for a, b in d.items() if a != k}))
        Project.open(tmp_path / "old.json")
    folders = {RenderJob(x, str(tmp_path), "draft").frame_dir for x in (p, replace(p, protein_look="porcelain"), replace(p, ligand_look="licorice"), replace(p, ligand_color="violet"))}
    assert len(folders) == 4
