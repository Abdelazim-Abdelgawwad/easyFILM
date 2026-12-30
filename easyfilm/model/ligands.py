"""Find what could be the ligand."""
from dataclasses import dataclass

import gemmi
import numpy as np

from .structure import Structure, near

MIN_HEAVY = 6
CONTACT = 4.5  # A, only used to rank candidates


@dataclass(frozen=True)
class Ligand:
    atoms: tuple
    label: str
    altloc: str


def find_ligands(s: Structure) -> list:
    """Candidates, best first. A group never crosses into protein, nucleic acid or lipid."""
    free = np.isin(s.kind, ["other", "ion"])
    target = np.flatnonzero(np.isin(s.kind, ["protein", "nucleic", "lipid"]))
    found = []
    for atoms in _groups(s, free):
        heavy = [i for i in atoms if s.element[i] not in ("H", "D")]
        if (len(heavy) < MIN_HEAVY and (len(heavy) < 3 or not _is_complex(s, atoms))) or all(is_buffer(s.resname[i]) for i in atoms):
            continue
        contacts = len(set(near(s.xyz[atoms], s.xyz[target], CONTACT)[1]))
        found += [(contacts, len(heavy), lig) for lig in _versions(s, atoms)]
    return [lig for *_, lig in sorted(found, key=lambda f: (-f[0], -f[1], f[2].label, f[2].altloc))]


def _is_complex(s, atoms):
    """A metal that holds at least two other atoms, such as cisplatin."""
    held = [a if gemmi.Element(str(s.element[a])).is_metal else b for a, b in s.bonds
            if a in atoms and gemmi.Element(str(s.element[a])).is_metal != gemmi.Element(str(s.element[b])).is_metal]
    return any(held.count(m) >= 2 for m in set(held))


def ligand_from_selection(s: Structure, chain: str, resid: str) -> Ligand:
    """The residue the user names; if it is part of a detected ligand, that whole ligand."""
    pick = set(np.flatnonzero((s.chain == chain) & (s.resid == resid)).tolist())
    if not pick:
        raise ValueError(f"No residue {chain}:{resid} in this file.")
    for lig in find_ligands(s):
        if pick & set(lig.atoms):
            return lig
    return _versions(s, sorted(pick))[0]


def is_buffer(resname) -> bool:
    return gemmi.find_tabulated_residue(str(resname)).kind == gemmi.ResidueKind.BUF


def _groups(s, allowed):
    parent = list(range(len(s.xyz)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in s.bonds:
        if allowed[a] and allowed[b]:
            parent[root(a)] = root(b)
    groups = {}
    for i in np.flatnonzero(allowed).tolist():
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())


def _versions(s, atoms):
    """One Ligand per alternate location present in the group."""
    out = []
    for alt in sorted(set(s.altloc[atoms]) - {""}) or [""]:
        own = [i for i in atoms if s.altloc[i] in ("", alt)]
        names, sizes = np.unique([f"{s.resname[i]}  chain {s.chain[i]} {s.resid[i]}" for i in own], return_counts=True)
        out.append(Ligand(tuple(own), str(names[sizes.argmax()]), str(alt)))
    return out


def isolate(s: Structure, lig: Ligand):
    """The structure with only this version of the ligand, and the ligand in its new numbering."""
    key = lambda t, i: (t.chain[i], t.resid[i], t.resname[i], t.name[i], t.altloc[i])
    keys = {key(s, i) for i in lig.atoms}
    r = s.without_alternate(lig.altloc)
    return r, Ligand(tuple(i for i in range(len(r.xyz)) if key(r, i) in keys), lig.label, lig.altloc)
