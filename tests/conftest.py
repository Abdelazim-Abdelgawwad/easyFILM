import numpy as np
import pytest


@pytest.fixture
def apo_path(tmp_path):
    p = tmp_path / "apo.pdb"
    p.write_text("".join(l for l in open("tests/data/3PTB.pdb") if not l.startswith(("HETATM", "CONECT"))))
    return str(p)


@pytest.fixture
def his_ru_path(tmp_path):
    """3FXZ with the chloride on Ru replaced by the NE2 of a histidine 2.1 A away."""
    lines = [l for l in open("tests/data/3FXZ.pdb") if not l.startswith("CONECT")]
    atom = lambda n: next(np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
                          for l in lines if l.startswith("HETATM") and l[17:20] == "FLL" and l[12:16].strip() == n)
    ru, cl = atom("RU20"), atom("CL17")
    u = (cl - ru) / np.linalg.norm(cl - ru)
    v = np.cross(u, [0, 0, 1.0]); v /= np.linalg.norm(v)
    ring = {"NE2": (0, 0), "CE1": (0.80, 1.05), "ND1": (2.05, 0.65), "CG": (2.05, -0.70), "CD2": (0.80, -1.10), "CB": (3.25, -1.60)}
    out = [l for l in lines if l[17:20] != "FLL" or l[12:16].strip() != "CL17"]
    end = next(i for i, l in enumerate(out) if l.startswith("END") or l.startswith("MASTER"))
    his = []
    for k, (n, (x, y)) in enumerate(ring.items()):
        q = ru + (2.1 + x) * u + y * v
        his.append(f"ATOM  {9000 + k:5d}  {n:<3s} HIS A 900    {q[0]:8.3f}{q[1]:8.3f}{q[2]:8.3f}  1.00 20.00           {n[0]}\n")
    p = tmp_path / "his.pdb"
    p.write_text("".join(out[:end] + his + out[end:]))
    return str(p)
