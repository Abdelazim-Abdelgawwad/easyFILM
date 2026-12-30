import csv
from functools import lru_cache

import numpy as np
import pytest

from easyfilm.model.interactions import find_interactions, to_csv
from easyfilm.model.ligands import find_ligands, isolate, ligand_from_selection
from easyfilm.model.structure import load


@lru_cache
def run(src):
    s = load(src if "/" in src else f"tests/data/{src}.pdb")
    s, lig = isolate(s, find_ligands(s)[0])
    return s, lig, find_interactions(s, lig)


def pairs(src, kind):
    s, _, inter = run(src)
    return {(str(s.name[a]), i.residue) for i in inter if i.kind == kind for a in i.ligand_atoms}


def test_isolate_removes_the_other_drug_version():
    s = load("tests/data/5GWI.pdb")
    lig = next(x for x in find_ligands(s) if x.label == "N2R  chain A 1301")
    r, new = isolate(s, lig)
    assert "N2N" not in set(r.resname) and new.label == lig.label
    assert list(r.name[list(new.atoms)]) == list(s.name[list(lig.atoms)])
    assert np.array_equal(r.xyz[list(new.atoms)], s.xyz[list(lig.atoms)])


def test_3fxz_hbonds():
    h = pairs("3FXZ", "hbond")
    assert {("N22", "GLU A345"), ("O41", "LEU A347"), ("O1", "LEU A347")} <= h
    assert ("O14", "ILE A276") not in h  # CO oxygen to backbone O: acceptor to acceptor


def test_3fxz_own_metal_bonds_not_listed():
    assert pairs("3FXZ", "metal") == set()


def test_metal_to_his(his_ru_path):
    assert ("RU20", "HIS A900") in pairs(his_ru_path, "metal")
    assert not any(r == "HIS A900" for _, r in pairs(his_ru_path, "hbond"))


def test_3ptb_known_contacts():
    assert {("N1", "ASP A189"), ("N2", "ASP A189"), ("N1", "GLY A219"), ("N2", "SER A190")} <= pairs("3PTB", "hbond")


def test_5gwi_stacks_on_dna():
    assert any(r.split()[0] in {"DA", "DC", "DG", "DT"} for _, r in pairs("5GWI", "pi_stack"))


def test_no_hydrogens_marks_inferred():
    hb = [i for i in run("3PTB")[2] if i.kind == "hbond"]
    assert hb and all(i.inferred for i in hb)


def test_no_charge_no_salt_bridge():
    assert pairs("3PTB", "salt_bridge") == set()


@pytest.mark.parametrize("src", ["3FXZ", "5GWI", "3PTB"])
def test_distances_are_measured(src):
    s, _, inter = run(src)
    for i in inter:
        a, b = s.xyz[list(i.ligand_atoms)].mean(0), s.xyz[list(i.target_atoms)].mean(0)
        assert abs(np.linalg.norm(a - b) - i.distance) < 0.01


def test_csv(tmp_path):
    s, _, inter = run("3PTB")
    to_csv(s, inter, tmp_path / "i.csv")
    rows = list(csv.DictReader(open(tmp_path / "i.csv")))
    assert len(rows) == len(inter) and rows[0]["type"] == inter[0].kind
    assert float(rows[0]["distance_A"]) == pytest.approx(inter[0].distance, abs=0.005)


# ---------- synthetic pairs, just inside and just outside each cut-off ----------
HEX = [(1.39 * np.cos(t), 1.39 * np.sin(t), 0.0) for t in np.arange(6) * np.pi / 3]
PHE = ["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]
RING = [("C%d" % (k + 1), "C", p) for k, p in enumerate(HEX)]


def kinds(tmp_path, ligand, residue, target):
    """ligand/target: (atom name, element, xyz[, charge])"""
    lines, n = [], 0
    for res, rid, atoms in ((residue, 5, target), ("LIG", 1, ligand)):
        for name, el, p, *q in atoms:
            n += 1
            lines.append(f"HETATM{n:5d}  {name:<3s} {res:<3s} A{rid:4d}    {p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}  1.00  0.00          {el:>2s}{q[0] if q else ''}\n")
    f = tmp_path / "x.pdb"
    f.write_text("".join(lines))
    s = load(str(f))
    return [i.kind for i in find_interactions(s, find_ligands(s)[0])]


def move(atoms, d):
    return [(n, e, tuple(np.array(p) + d)) for n, e, p in atoms]


def turned(ring):  # stands upright on the ligand plane
    return [(n, e, (p[2], p[1], p[0])) for n, e, p in ring]


def phe(d, upright=False):
    ring = [(n, "C", p) for n, p in zip(PHE, HEX)]
    return move(turned(ring) if upright else ring, d)


@pytest.mark.parametrize("d, upright, hit", [
    ((0, 0, 5.4), False, True), ((0, 0, 5.6), False, False),
    ((0, 1.9, 3.8), False, True), ((0, 2.1, 3.8), False, False),
    ((0, 0, 5.0), True, True)])
def test_pi_stack(tmp_path, d, upright, hit):
    assert ("pi_stack" in kinds(tmp_path, RING, "PHE", phe(d, upright))) == hit


def test_pi_stack_not_at_45_degrees(tmp_path):
    c = np.sqrt(0.5)
    ring = [(n, "C", (x, y * c, y * c)) for n, (x, y, z) in zip(PHE, HEX)]
    assert "pi_stack" not in kinds(tmp_path, RING, "PHE", move(ring, (0, 0, 5.0)))


@pytest.mark.parametrize("z, hit", [(5.9, True), (6.1, False)])
def test_cation_pi(tmp_path, z, hit):
    assert ("cation_pi" in kinds(tmp_path, RING, "LYS", [("NZ", "N", (0, 0, z))])) == hit


@pytest.mark.parametrize("z, hit", [(5.4, True), (5.6, False)])
def test_salt_bridge(tmp_path, z, hit):
    asp = [("CG", "C", (0, 0, z + 0.62)), ("OD1", "O", (0, 1.08, z)), ("OD2", "O", (0, -1.08, z))]
    ligand = RING[:5] + [("N6", "N", HEX[5], "1+")]
    assert ("salt_bridge" in kinds(tmp_path, ligand, "ASP", move(asp, HEX[5]))) == hit


@pytest.mark.parametrize("d, bend, hit", [(3.9, 0, True), (4.1, 0, False), (3.5, 60, False)])
def test_halogen(tmp_path, d, bend, hit):
    cl = np.array([1.39 + 1.74, 0, 0])
    b = np.radians(bend)
    o = cl + d * np.array([np.cos(b), np.sin(b), 0])
    c = o + 1.23 * np.array([0.5, 0, 0.866])
    assert ("halogen" in kinds(tmp_path, RING + [("CL", "CL", cl)], "GLY", [("O", "O", o), ("C", "C", c)])) == hit


@pytest.mark.parametrize("d, hit", [(3.9, True), (4.1, False)])
def test_hydrophobic(tmp_path, d, hit):
    assert ("hydrophobic" in kinds(tmp_path, RING, "ALA", [("CB", "C", (1.39 + d, 0, 0))])) == hit


@pytest.mark.parametrize("d, angle, hit", [(3.4, 170, True), (3.6, 170, False), (3.4, 125, True), (2.9, 110, False)])
def test_hbond_with_hydrogens(tmp_path, d, angle, hit):
    """N-H on the ligand; the acceptor is d from N and the angle at H is `angle`."""
    n = np.array([1.39 + 1.40, 0, 0])
    beta = np.radians(180 - angle)
    # triangle N-H-A: sine rule gives the angle at N
    at_n = beta - np.arcsin(1.01 * np.sin(beta) / d)
    h = n + 1.01 * np.array([0.5, 0.866, 0])
    o = n + d * np.array([np.cos(np.pi / 3 - at_n), np.sin(np.pi / 3 - at_n), 0])
    c = o + (1.23, 0, 0)
    got = kinds(tmp_path, RING + [("N7", "N", n), ("H7", "H", h)], "GLY", [("O", "O", o), ("C", "C", c)])
    assert ("hbond" in got) == hit


@pytest.mark.parametrize("d, hit", [(3.4, True), (3.6, False)])
def test_hbond_without_hydrogens(tmp_path, d, hit):
    n = np.array([1.39 + 1.40, 0, 0])
    o = n + d * np.array([0.5, 0.866, 0])
    assert ("hbond" in kinds(tmp_path, RING + [("N7", "N", n)], "GLY", [("O", "O", o), ("C", "C", o + (1.23, 0, 0))])) == hit


def test_covalent_bond_to_protein(tmp_path):
    got = kinds(tmp_path, RING, "CYS", [("SG", "S", (1.39 + 1.8, 0, 0)), ("CB", "C", (1.39 + 2.5, 1.7, 0))])
    assert got == ["covalent"]


def test_methylenedioxy_ring_is_not_aromatic():
    """The O-CH2-O ring of the 5GWI drug is flat and its bonds are short, but it has an sp3 carbon."""
    assert not any(name == "C11" for name, _ in pairs("5GWI", "pi_stack"))


def of_residue(entry, chain, resid):
    whole = load(f"tests/data/{entry}.pdb")
    return find_interactions(*isolate(whole, ligand_from_selection(whole, chain, resid)))


def test_a_chosen_residue_shows_its_contacts_with_the_drug():
    drug = {(x.kind, x.residue) for x in of_residue("3PTB", "A", "189")}
    assert ("hbond", "BEN A1") in drug and ("hbond", "VAL A17") in drug
    assert "pi_stack" in {x.kind for x in of_residue("5GWI", "D", "13") if x.residue.startswith("N2")}


def test_the_chain_of_a_chosen_residue_is_no_contact():
    assert "covalent" not in {x.kind for x in of_residue("3PTB", "A", "189") + of_residue("5GWI", "D", "13")}
    assert [x.residue for x in of_residue("3PTB", "A", "191") if x.kind == "covalent"] == ["CYS A220"]  # a disulfide is
