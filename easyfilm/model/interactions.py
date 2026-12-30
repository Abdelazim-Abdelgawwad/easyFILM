"""Ligand-target interactions from geometry alone: no bond orders needed, so metal complexes work."""
import csv
from dataclasses import dataclass

import gemmi
import numpy as np

from . import cutoffs as C
from .ligands import is_buffer
from .structure import Structure, near

KINDS = ("metal", "covalent", "hbond", "salt_bridge", "pi_stack", "cation_pi", "halogen", "hydrophobic")

# side chain and base atoms; backbone and phosphate are handled in _roles
DONORS = {
    "ASN": "ND2", "GLN": "NE2", "ARG": "NE NH1 NH2", "LYS": "NZ", "HIS": "ND1 NE2", "TRP": "NE1", "SER": "OG",
    "THR": "OG1", "TYR": "OH", "DA": "N6", "A": "N6", "DG": "N1 N2", "G": "N1 N2", "DC": "N4", "C": "N4",
    "DT": "N3", "U": "N3", "ASP": "", "GLU": "", "ALA": "", "GLY": "", "VAL": "", "LEU": "", "ILE": "", "PRO": "",
    "PHE": "", "MET": "", "CYS": "",
}
ACCEPTORS = {
    "ASN": "OD1", "GLN": "OE1", "ASP": "OD1 OD2", "GLU": "OE1 OE2", "HIS": "ND1 NE2", "SER": "OG", "THR": "OG1",
    "TYR": "OH", "DA": "N1 N3 N7", "A": "N1 N3 N7", "DG": "O6 N3 N7", "G": "O6 N3 N7", "DC": "O2 N3", "C": "O2 N3",
    "DT": "O2 O4", "U": "O2 O4",
}


@dataclass(frozen=True)
class Interaction:
    kind: str
    ligand_atoms: tuple
    target_atoms: tuple
    residue: str
    distance: float  # between the two atoms, or between the two centres when a side has several
    inferred: bool
    share: float | None = None  # of the frames of a trajectory; the distance is then the mean while it is there


class _Chem:
    """Neighbours and roles around the binding site."""

    def __init__(self, s, lig, limits):
        self.s, self.xyz, self.limits = s, s.xyz, C.limits(limits)
        self.nb = {}
        for a, b in s.bonds:
            self.nb.setdefault(a, []).append(b)
            self.nb.setdefault(b, []).append(a)
        self.metal = np.array([gemmi.Element(e).is_metal for e in s.element])
        self.isH = np.isin(s.element, ["H", "D"])
        lig = np.array(lig.atoms)
        self.lig = lig[~self.isH[lig]]
        polymer = np.isin(s.kind, ["protein", "nucleic", "lipid"])
        mask = polymer & ~self.isH
        if polymer[lig].all():  # a residue was chosen: what it does with the drug and with structural metals counts as well
            quiet = np.isin(s.resname, [r for r in set(s.resname[s.kind == "other"]) if is_buffer(r)])
            mask |= (s.kind == "other") & ~quiet & ~self.isH | (s.kind == "ion") & self.metal
        mask[lig] = False
        target = np.flatnonzero(mask)
        close = np.unique(near(self.xyz[self.lig], self.xyz[target], 9.0)[1])
        self.target = target[close]  # 9 A: the longest distance that can be chosen plus a ring radius and a half
        self.lig_has_h = bool(self.isH[lig].any())
        self.residues_with_h = {(s.chain[i], s.resid[i]) for i in np.flatnonzero(self.isH)}
        self.lig_set = set(lig.tolist())

    def heavy(self, i):
        return [j for j in self.nb.get(i, []) if not self.isH[j]]

    def hydrogens(self, i):
        return [j for j in self.nb.get(i, []) if self.isH[j]]

    def knows_h(self, i):
        return self.lig_has_h if i in self.lig_set else (self.s.chain[i], self.s.resid[i]) in self.residues_with_h

    def residue(self, i):
        return f"{self.s.resname[i]} {self.s.chain[i]}{self.s.resid[i]}"

    def dist(self, i, j):
        return float(np.linalg.norm(self.xyz[i] - self.xyz[j]))

    def angle(self, a, b, c):
        return _angle(self.xyz[a] - self.xyz[b], self.xyz[c] - self.xyz[b])

    def roles(self, i):
        """(can donate, can accept) for an N or O."""
        s, name, res = self.s, self.s.name[i], self.s.resname[i]
        if i not in self.lig_set and res in DONORS:
            donor, acceptor = name in DONORS[res].split(), name in ACCEPTORS.get(res, "").split()
            if s.kind[i] == "protein":
                donor |= name == "N" and res != "PRO"
                acceptor |= name in ("O", "OXT")
            else:
                donor |= name == "O2'"
                acceptor |= name[-1] in "'*" or name in ("OP1", "OP2", "O1P", "O2P")
        else:
            donor, acceptor = self._roles_from_geometry(i)
        if self.knows_h(i):
            donor = bool(self.hydrogens(i))
        return donor, acceptor

    def _roles_from_geometry(self, i):
        near_i = self.heavy(i)
        if self.s.element[i] == "O":
            if len(near_i) == 1:
                j = near_i[0]
                if self.metal[j]:
                    return True, False  # water or hydroxide on the metal
                return self.s.element[j] == "C" and self.dist(i, j) >= C.CARBONYL_MAX, True
            return False, len(near_i) < 3  # ether; without neighbours (broken input) still an acceptor
        on_metal = any(self.metal[j] for j in near_i)
        total = len(near_i) + len(self.hydrogens(i))
        if total >= 4:
            return bool(self.hydrogens(i)), False
        if len(near_i) == 3:
            a, b, c = self.xyz[near_i]
            normal = np.cross(b - a, c - a)
            sp3 = abs((self.xyz[i] - a) @ normal) / np.linalg.norm(normal) > C.PYRAMIDAL
            return sp3, sp3 and not on_metal
        if len(near_i) == 1 and self.s.element[near_i[0]] == "C" and self.dist(i, near_i[0]) < C.NITRILE_MAX:
            return False, True
        return True, not on_metal and total < 3

    def rings(self, atoms):
        """Flat aromatic rings of 5 or 6 atoms, as index tuples."""
        ok = {int(i) for i in atoms if self.s.element[i] in ("C", "N", "O", "S")}
        nb = {i: [j for j in self.heavy(i) if j in ok] for i in ok}
        found = {}

        def walk(path):
            for j in nb[path[-1]]:
                if j == path[0] and len(path) in (5, 6):
                    found.setdefault(frozenset(path), tuple(path))
                elif j > path[0] and j not in path and len(path) < 6:
                    walk(path + [j])

        for i in ok:
            walk([i])
        return sorted(r for r in found.values() if self._aromatic(r))

    def _aromatic(self, ring):
        elements = self.s.element[list(ring)]
        if np.isin(elements, ["O", "S"]).sum() > (1 if len(ring) == 5 else 0):
            return False  # two such atoms (methylenedioxy) or one in a six-ring means an sp3 or non-aromatic ring
        around = {j for i in ring for j in self.nb[i] if not self.metal[j]}
        if any(len([j for j in self.nb[i] if not self.metal[j]]) > 3 for i in ring):
            return False
        centre, normal = self.plane(ring)
        if np.abs((self.xyz[list(around)] - centre) @ normal).max() > C.SUBSTITUENT_PLANARITY:
            return False
        if np.abs((self.xyz[list(ring)] - centre) @ normal).max() > C.RING_PLANARITY:
            return False
        if len(ring) == 6:  # flat with flat substituents is enough: crystal bond lengths can be poorly refined (5GWI)
            return max(self.dist(ring[k], ring[k - 1]) for k in range(6)) < C.SIX_RING_BOND_MAX
        return all(self.dist(ring[k], ring[k - 1]) < (C.AROMATIC_S_BOND_MAX if "S" in elements[[k, k - 1]] else C.AROMATIC_BOND_MAX)
                   for k in range(5))

    def plane(self, ring):
        p = self.xyz[list(ring)]
        return p.mean(0), np.linalg.svd(p - p.mean(0))[2][2]


def _angle(u, v):
    return float(np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))


def find_interactions(s: Structure, lig, limits=()) -> list:
    """All ligand-target interactions. `s` must hold one version of the site (see ligands.isolate). limits: the user's own, see cutoffs.py"""
    c = _Chem(s, lig, limits)
    if not len(c.target):
        return []
    out = _bonds(c)
    taken = {i.residue for i in out}  # with the neighbours in the chain, whose atoms are always close
    out = [i for i in out if not _chain(s, i)]
    out += [i for i in _hbonds(c) if i.residue not in taken]
    pi, cation = _ring_contacts(c)
    out += _salt_bridges(c) + pi + cation + _halogens(c)
    taken |= {i.residue for i in pi}  # a stacked residue would repeat itself as hydrophobic contacts
    out += [i for i in _hydrophobic(c) if i.residue not in taken]
    return sorted(out, key=lambda i: (KINDS.index(i.kind), i.distance, i.ligand_atoms, i.target_atoms))


def _chain(s, x):
    """A peptide bond, or the one between two nucleotides: no contact of a chosen residue."""
    i, j = x.ligand_atoms[0], x.target_atoms[0]
    return s.kind[i] == s.kind[j] and {s.name[i], s.name[j]} in ({"C", "N"}, {"O3'", "P"})


def _bonds(c):
    out, target = [], set(c.target.tolist())
    for i in c.lig.tolist():
        for j in c.heavy(i):
            if j in target:
                kind = "metal" if c.metal[i] or c.metal[j] else "covalent"
                if kind == "metal" and "C" in (c.s.element[i], c.s.element[j]) and c.dist(i, j) > _radii(c.s, i, j) + C.METAL_CARBON_SLACK:
                    continue  # the carbon between two oxygens that hold the metal
                out.append(Interaction(kind, (i,), (j,), c.residue(j), c.dist(i, j), False))
    return out


def _radii(s, i, j):
    return gemmi.Element(str(s.element[i])).covalent_r + gemmi.Element(str(s.element[j])).covalent_r


def _close(c, elements_lig, elements_target, r):
    a = c.lig[np.isin(c.s.element[c.lig], elements_lig)]
    b = c.target[np.isin(c.s.element[c.target], elements_target)]
    i, j, d = near(c.xyz[a], c.xyz[b], r)
    return zip(a[i].tolist(), b[j].tolist(), d.tolist())


def _hbonds(c):
    out = []
    for i, j, d in _close(c, ["N", "O"], ["N", "O"], c.limits["hbond"]):
        (di, ai), (dj, aj) = c.roles(i), c.roles(j)
        ways = [(don, acc) for don, acc, ok in ((i, j, di and aj), (j, i, dj and ai)) if ok]
        for don, acc in ways:
            if c.knows_h(don):
                good = any(c.angle(don, h, acc) >= C.HBOND_ANGLE_AT_H for h in c.hydrogens(don))
            else:
                good = all(c.angle(n, don, acc) >= C.HBOND_ANGLE_HEAVY for n in c.heavy(don))
            if good and all(c.angle(don, acc, n) >= C.HBOND_ANGLE_HEAVY for n in c.heavy(acc)):
                out.append(Interaction("hbond", (i,), (j,), c.residue(j), d, not c.knows_h(don)))
                break
    return out


def _nearest(found, group):
    """Keep the shortest interaction of each group."""
    best = {}
    for i in found:
        if group(i) not in best or i.distance < best[group(i)].distance:
            best[group(i)] = i
    return list(best.values())


def _ring_contacts(c):
    inferred = not c.lig_has_h
    lig_rings = [(r, *c.plane(r)) for r in c.rings(c.lig)]
    target_rings = [(r, *c.plane(r)) for r in c.rings(c.target)]
    stacks, cations = [], []

    def offset(point, centre, normal):
        v = point - centre
        return np.linalg.norm(v - (v @ normal) * normal)

    for r, p, n in lig_rings:
        for q, pq, nq in target_rings:
            d = float(np.linalg.norm(p - pq))
            tilt = _angle(n, nq)
            tilt = min(tilt, 180 - tilt)
            shift = min(offset(p, pq, nq), offset(pq, p, n))
            if d <= c.limits["pi_stack"] and (tilt <= C.PI_ANGLE or tilt >= 90 - C.PI_ANGLE) and shift <= C.PI_OFFSET:
                stacks.append(Interaction("pi_stack", r, q, c.residue(q[0]), d, inferred))

    def cation_pi(charged, rings, build):
        for i in charged:
            for r, p, n in rings:
                d = float(np.linalg.norm(c.xyz[i] - p))
                if d <= c.limits["cation_pi"] and offset(c.xyz[i], p, n) <= C.PI_OFFSET:
                    cations.append(build(i, r, d))

    name = c.s.name
    plus = [i for i in c.target.tolist() if (c.s.resname[i], name[i]) in (("LYS", "NZ"), ("ARG", "CZ"))]
    cation_pi(plus, lig_rings, lambda i, r, d: Interaction("cation_pi", r, (i,), c.residue(i), d, inferred))
    cation_pi(_charged(c, 1), target_rings, lambda i, r, d: Interaction("cation_pi", (i,), r, c.residue(r[0]), d, False))
    # fused rings of one side chain or base count once per ligand ring
    return _nearest(stacks, lambda i: (i.ligand_atoms, i.residue)), _nearest(cations, lambda i: (i.ligand_atoms, i.residue))


def _charged(c, sign):
    """Ligand atoms with a formal charge written in the file. The metal is left out: its charge is shielded by its ligands."""
    return [i for i in c.lig.tolist() if c.s.charge[i] * sign > 0 and not c.metal[i]]


def _salt_bridges(c):
    s = c.s
    groups = {}
    for i in c.target.tolist():
        res, name = s.resname[i], s.name[i]
        if (res, name) in (("LYS", "NZ"), ("ARG", "CZ")):
            groups[i] = (1, (i,))
        elif (res, name) in (("ASP", "CG"), ("GLU", "CD")) or s.element[i] == "P":
            ends = tuple(j for j in c.heavy(i) if s.element[j] == "O" and len(c.heavy(j)) == 1)
            if ends:
                groups[i] = (-1, ends)
    out = []
    for sign in (1, -1):
        for i in _charged(c, sign):
            for g, atoms in groups.values():
                d = float(np.linalg.norm(c.xyz[i] - c.xyz[list(atoms)].mean(0)))
                if g == -sign and d <= c.limits["salt_bridge"]:
                    out.append(Interaction("salt_bridge", (i,), atoms, c.residue(atoms[0]), d, False))
    return _nearest(out, lambda i: i.residue)


def _halogens(c):
    out = []
    ok = lambda angle, best: abs(angle - best) <= C.HALOGEN_ANGLE_DEV
    for i, j, d in _close(c, ["Cl", "Br", "I"], ["O", "N", "S"], c.limits["halogen"]):
        carbon = [n for n in c.heavy(i) if c.s.element[n] == "C"]
        if not carbon or (c.s.element[j] != "S" and not c.roles(j)[1]):
            continue
        if ok(c.angle(carbon[0], i, j), C.HALOGEN_ANGLE_DONOR) and any(ok(c.angle(i, j, n), C.HALOGEN_ANGLE_ACCEPTOR) for n in c.heavy(j)):
            out.append(Interaction("halogen", (i,), (j,), c.residue(j), d, False))
    return out


def _hydrophobic(c):
    plain = lambda i: all(c.s.element[n] == "C" for n in c.heavy(i))
    out = [Interaction("hydrophobic", (i,), (j,), c.residue(j), d, False)
           for i, j, d in _close(c, ["C"], ["C"], c.limits["hydrophobic"]) if plain(i) and plain(j)]
    return _nearest(out, lambda i: i.residue)


def contact_key(s: Structure, x: Interaction) -> str:
    """A name for one contact that stays the same when the list around it changes."""
    names = lambda atoms: "+".join(sorted(s.name[list(atoms)]))
    return "|".join([x.kind, x.residue, names(x.ligand_atoms), names(x.target_atoms)])


def residue_name(s: Structure, i) -> str:
    """The residue of an atom as people write it: DG8. With its chain only if the target has several: DG8 (A)."""
    name, target = str(s.resname[i]), np.isin(s.kind, ["protein", "nucleic", "lipid"])
    chain = f" ({s.chain[i]})" if len(set(s.chain[target])) > 1 else ""
    return f"{name}{' ' if name[-1:].isdigit() else ''}{s.resid[i]}{chain}"


def partner_name(s: Structure, x: Interaction) -> str:
    return x.residue if x.residue.endswith("of the ligand") else residue_name(s, x.target_atoms[0])


def to_csv(s: Structure, inter: list, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["type", "ligand_atoms", "residue", "residue_atoms", "distance_A", "inferred", "share_of_frames"])
        for i in inter:
            w.writerow([i.kind, " ".join(s.name[list(i.ligand_atoms)]), i.residue, " ".join(s.name[list(i.target_atoms)]),
                        f"{i.distance:.2f}", "yes" if i.inferred else "no", "" if i.share is None else f"{i.share:.2f}"])
