import numpy as np
import pytest

from easyfilm.model.structure import LoadError, load


def test_3fxz_basics():
    s = load("tests/data/3FXZ.pdb")
    assert len(s.xyz) == 2539 and not np.isin(s.element, ["H", "D"]).any()
    assert set(s.kind[s.resname == "TPO"]) == {"protein"}  # modified residue, HETATM in the file
    assert (s.resname == "FLL").sum() == 42


def test_metal_bonds_ru():
    s = load("tests/data/3FXZ.pdb")
    ru = int(np.flatnonzero(s.element == "Ru")[0])
    near = {s.name[a if b == ru else b] for a, b in s.bonds if ru in (a, b)}
    assert near == {"C13", "N15", "N16", "N21", "N23", "CL17"}  # C24 at 2.81 A is not bonded


def test_5gwi_alternates():
    s = load("tests/data/5GWI.pdb")
    a, b = s.without_alternate("A"), s.without_alternate("B")
    assert "N2N" not in set(a.resname) and "N2R" in set(a.resname)
    assert "N2R" not in set(b.resname) and "N2N" in set(b.resname)
    assert not any({s.altloc[i], s.altloc[j]} == {"A", "B"} for i, j in s.bonds)
    assert {"protein", "nucleic", "ion", "other"} <= set(s.kind)


def test_without_alternate_keeps_bonds_on_the_same_atoms():
    s = load("tests/data/5GWI.pdb")
    a = s.without_alternate("A")
    assert len(a.xyz) == np.isin(s.altloc, ["", "A"]).sum()
    ids = lambda t, i: (t.chain[i], t.resid[i], t.name[i], t.altloc[i])
    full = {frozenset((ids(s, i), ids(s, j))) for i, j in s.bonds}
    assert a.bonds and all(frozenset((ids(a, i), ids(a, j))) in full for i, j in a.bonds)


def test_backbone_is_bonded_and_waters_are_not():
    s = load("tests/data/3FXZ.pdb")
    names = [frozenset((s.name[i], s.name[j])) for i, j in s.bonds if s.resid[i] != s.resid[j]]
    assert names.count(frozenset("CN")) > 250
    assert not any(s.kind[i] == "water" for pair in s.bonds for i in pair)


def test_mmcif_gives_the_same_atoms(tmp_path):
    import gemmi
    g = gemmi.read_structure("tests/data/3FXZ.pdb")
    g.make_mmcif_document().write_file(str(tmp_path / "x.cif"))
    p, c = load("tests/data/3FXZ.pdb"), load(str(tmp_path / "x.cif"))
    assert list(p.name) == list(c.name) and list(p.chain) == list(c.chain) and list(p.resid) == list(c.resid)
    assert np.allclose(p.xyz, c.xyz, atol=1e-3) and p.bonds == c.bonds


@pytest.mark.parametrize("text", ["", "not a pdb\n"])
def test_bad_file(tmp_path, text):
    p = tmp_path / "x.pdb"
    p.write_text(text)
    with pytest.raises(LoadError):
        load(str(p))


def test_missing_file():
    with pytest.raises(LoadError, match="nowhere.pdb"):
        load("nowhere.pdb")


def atom_line(n, name, res, chain, resid, x, elem, alt=" ", occ=1.0):
    return f"HETATM{n:5d}  {name:<3s}{alt}{res:<4s}{chain}{resid:4d}    {x:8.3f}   0.000   0.000{occ:6.2f}  0.00          {elem:>2s}\n"


def test_kinds_by_name(tmp_path):
    p = tmp_path / "x.pdb"
    names = ["POPC", "CLR", "HID", "TIP3", "FLL"]
    p.write_text("".join(atom_line(2 * i + k, "C%d" % k, n, "A", i + 1, 10 * i + k * 1.5, "C") for i, n in enumerate(names) for k in (0, 1)))
    s = load(str(p))
    assert dict(zip(s.resname, s.kind)) == dict(zip(names, ["lipid", "lipid", "protein", "water", "other"]))
    assert set(s.chain) == {"A"}


def test_residue_without_the_kept_alternate_keeps_its_best_one(tmp_path):
    """Residue 2 only has B and C: choosing A for the ligand must not delete it."""
    p = tmp_path / "x.pdb"
    p.write_text(atom_line(1, "C1", "FLL", "A", 1, 0, "C", "A", 0.5) + atom_line(2, "C1", "FLL", "A", 1, 0.5, "C", "B", 0.5)
                 + atom_line(3, "CB", "ALA", "A", 2, 9, "C", "B", 0.3) + atom_line(4, "CB", "ALA", "A", 2, 9.4, "C", "C", 0.7))
    assert list(load(str(p)).without_alternate("A").altloc) == ["A", "C"]
    assert list(load(str(p)).without_alternate("").altloc) == ["A", "C"]
