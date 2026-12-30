import pytest

from easyfilm.model.ligands import find_ligands, ligand_from_selection
from easyfilm.model.structure import load


def test_3fxz():
    L = find_ligands(load("tests/data/3FXZ.pdb"))
    assert [x.label for x in L] == ["FLL  chain A 1"] and len(L[0].atoms) == 42


def test_5gwi_two_sites_two_alternates():
    L = find_ligands(load("tests/data/5GWI.pdb"))
    assert {(x.label, x.altloc) for x in L} == {
        ("N2R  chain A 1301", "A"), ("N2N  chain A 1302", "B"),
        ("N2R  chain B 1301", "A"), ("N2N  chain B 1302", "B")}  # Mg is not a ligand


def test_3ptb():
    assert find_ligands(load("tests/data/3PTB.pdb"))[0].label == "BEN  chain A 1"


def test_apo(apo_path):
    assert find_ligands(load(apo_path)) == []


def test_stops_at_protein(his_ru_path):
    s = load(his_ru_path)
    lig = find_ligands(s)[0]
    assert not any(s.kind[i] == "protein" for i in lig.atoms) and len(lig.atoms) == 41


def test_selection_by_hand():
    s = load("tests/data/3PTB.pdb")
    lig = ligand_from_selection(s, "A", "189")
    assert set(s.resname[list(lig.atoms)]) == {"ASP"} and lig.label == "ASP  chain A 189"
    with pytest.raises(ValueError, match="A:9999"):
        ligand_from_selection(s, "A", "9999")


def test_selection_by_hand_takes_the_whole_complex_and_one_alternate():
    s = load("tests/data/5GWI.pdb")
    lig = ligand_from_selection(s, "A", "1301")
    assert set(s.altloc[list(lig.atoms)]) == {"A"} and lig == next(x for x in find_ligands(s) if x.label == lig.label)


def test_metal_in_its_own_residue_belongs_to_the_ligand(tmp_path):
    t = open("tests/data/3FXZ.pdb").read().split("\n")
    t = [l[:17] + " RU A   2 " + l[27:] if l.startswith("HETATM") and l[12:16].strip() == "RU20" else l for l in t]
    p = tmp_path / "x.pdb"
    p.write_text("\n".join(t))
    s = load(str(p))
    lig = find_ligands(s)[0]
    assert len(lig.atoms) == 42 and "Ru" in s.element[list(lig.atoms)] and lig.label == "FLL  chain A 1"


def _small(tmp_path, text, name="small.pdb"):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


CISPLATIN = "".join(f"HETATM{k:5d} {n:<4s} {r:>3s} X 900    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {e:>2s}\n" for r in ["CPT"] for k, (n, e, x, y, z) in enumerate(
    [("PT1", "PT", 0, 0, 0), ("N1", "N", 2.05, 0, 0), ("N2", "N", 0, 2.05, 0), ("CL1", "CL", -2.33, 0, 0), ("CL2", "CL", 0, -2.33, 0)], 1))


def test_a_small_metal_complex_is_a_ligand(tmp_path):
    found = find_ligands(load(_small(tmp_path, CISPLATIN)))
    assert [len(x.atoms) for x in found] == [5]


def test_a_ligand_with_the_name_of_a_nucleotide_or_unknown(tmp_path):
    for name in ("RU3", "UNK"):
        with open("tests/data/3FXZ.pdb") as f:
            text = f.read().replace("FLL", name)
        text = "\n".join(line.replace("HETATM", "ATOM  ") if line[17:20] == name else line for line in text.splitlines())
        s = load(_small(tmp_path, text))
        assert find_ligands(s)[0].label.startswith(name)
