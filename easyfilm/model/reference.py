"""The crystal ligand next to the docked one: put it in the same place, and measure how far apart they are."""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import md5

import gemmi
import numpy as np

from .ligands import find_ligands, isolate
from .structure import LoadError, Structure, load, near

PIECE = 5           # residues in a shared piece of sequence
STARTS = 12         # pieces of sequence tried
SAME_PLACE = 2.0    # A between backbone atoms that lie on each other
FAR = 10.0          # A between the ligands; more is reported
LETTER = dict(HID="H", HIE="H", HIP="H", HSD="H", HSE="H", HSP="H", CYX="C", CYM="C", ASH="D", GLH="E", LYN="K")


@dataclass(frozen=True, eq=False)
class Reference:
    structure: Structure  # heavy atoms of the ligand, on the docked structure
    label: str
    choices: tuple  # labels of all ligands in the file
    rmsd: float | None  # None: not the same molecule
    note: str  # what the user should know


def load_reference(path, s, lig, choice="") -> Reference:
    """`choice` is one of the labels; "" takes the copy that is nearest to the docked ligand."""
    whole = load(path)
    found = find_ligands(whole)
    if not found:
        raise LoadError(f"No ligand found in the reference {path}.")
    if np.isin(whole.kind, ["protein", "nucleic"]).any():
        try:
            rotation, shift = superpose(whole, s)
        except ValueError:
            raise LoadError(f"The reference {path} cannot be placed on the docked structure: their proteins or nucleic acids do not match.") from None
        whole = replace(whole, xyz=whole.xyz @ rotation.T + shift)
    docked = _heavy(s, lig)
    copies = {x.label + (f", version {x.altloc}" if x.altloc else ""): x for x in found}
    if choice and choice not in copies:
        raise LoadError(f"Ligand {choice} is not in the reference {path}.")
    best = None
    for label in [choice] if choice else copies:
        mine = _heavy(*isolate(whole, copies[label]))
        r, away = rmsd(docked, mine), float(np.linalg.norm(mine.xyz.mean(0) - docked.xyz.mean(0)))
        order = (r is None, away if r is None else r)
        if best is None or order < best[0]:
            best = order, mine, label, r, away
    _, mine, label, r, away = best
    note = ["The atoms and bonds of the crystal ligand are not those of the docked one, so there is no RMSD."] * (r is None)
    note += [f"The docked and the crystal ligand are {away:.0f} Å apart."] * (away > FAR)
    return Reference(mine, label, tuple(copies), r, " ".join(note))


def _heavy(s, lig):
    mask = np.zeros(len(s.xyz), bool)
    mask[list(lig.atoms)] = True
    return s.subset(mask & ~np.isin(s.element, ["H", "D"]))


# ---------- placing ----------
def superpose(moving: Structure, fixed: Structure):
    """(rotation, shift) that put the backbone of `moving` on `fixed`. No chain names or residue numbers are used."""
    (p, a), (q, b) = _backbone(moving), _backbone(fixed)
    where = defaultdict(list)
    for j in range(len(b) - PIECE + 1):
        where[tuple(b[j:j + PIECE])].append(j)
    shared = defaultdict(list)  # difference of position -> matching residues
    for i in range(len(a) - PIECE + 1):
        for j in where[tuple(a[i:i + PIECE])]:
            shared[i - j].append(i)
    starts = [(np.eye(3), np.zeros(3))]  # first: the files may already lie on each other
    for d, _ in Counter({d: len(i) for d, i in shared.items()}).most_common(STARTS):
        i = np.unique(np.add.outer(shared[d], np.arange(PIECE)))
        starts.append(_fit(p[i], q[i - d]))
    best, count = None, 0
    for rotation, shift in starts:
        for reach in (2 * SAME_PLACE, *[SAME_PLACE] * 5):
            i, j = _pairs(p @ rotation.T + shift, q, a, b, reach)
            if len(i) < PIECE:
                break
            rotation, shift = _fit(p[i], q[j])
        if len(i) > 1.05 * count:  # the copies of a dimer fit equally well; the first start wins
            best, count = (rotation, shift), len(i)
    if count < max(2 * PIECE, 0.5 * min(len(p), len(q))):
        raise ValueError("no match")
    return best


def _backbone(s):
    seen, rows = set(), []
    for i in np.flatnonzero(((s.kind == "protein") & (s.name == "CA")) | ((s.kind == "nucleic") & (s.name == "C1'"))):
        if (s.chain[i], s.resid[i]) not in seen:
            seen.add((s.chain[i], s.resid[i]))
            rows.append(i)
    return s.xyz[rows], np.array([_letter(str(s.resname[i]), s.kind[i]) for i in rows], dtype="U2")


def _letter(name, kind):
    if kind == "nucleic":
        name = name.rstrip("35")
        return "n" + (name[0] if name in ("ADE", "GUA", "CYT", "THY", "URA") else name[-1])
    return LETTER.get(name) or gemmi.find_tabulated_residue(name).one_letter_code.upper()


def _pairs(p, q, a, b, reach):
    """Same residue type, nearest first, each used once."""
    i, j, d = near(p, q, reach)
    ok = a[i] == b[j]
    order = np.argsort(d[ok], kind="stable")
    i, j = i[ok][order], j[ok][order]
    first = np.intersect1d(np.unique(i, return_index=True)[1], np.unique(j, return_index=True)[1])
    return i[first], j[first]


def _fit(p, q):
    """Kabsch: rotation and shift with the smallest distances from p to q."""
    u, _, vt = np.linalg.svd((p - p.mean(0)).T @ (q - q.mean(0)))
    rotation = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return rotation, q.mean(0) - rotation @ p.mean(0)


# ---------- measuring ----------
def rmsd(a: Structure, b: Structure):
    """Without moving anything. Atoms are matched by element and bonds; of all equivalent matches the best counts.
    None if the molecules differ. Bonds to metals are left out only if they are what differs."""
    for metals in (True, False):
        na, nb = _neighbours(a, metals), _neighbours(b, metals)
        ka, kb = _classes(a, na), _classes(b, nb)
        if sorted(ka) == sorted(kb):
            total = _match(a.xyz, b.xyz, na, nb, ka, kb)
            if total is not None:
                return float(np.sqrt(total / len(ka)))
    return None


def _neighbours(s, metals):
    out = [set() for _ in s.xyz]
    metal = [gemmi.Element(str(e)).is_metal for e in s.element]
    for i, j in s.bonds:
        if metals or not (metal[i] or metal[j]):
            out[i].add(j)
            out[j].add(i)
    return out


def _classes(s, neighbours):
    """Atoms with different surroundings get different names."""
    k = [str(e).upper() for e in s.element]
    for _ in range(len(k)):
        new = [md5(f"{k[i]}({','.join(sorted(k[j] for j in neighbours[i]))})".encode()).hexdigest() for i in range(len(k))]
        if len(set(new)) == len(set(k)):
            return new
        k = new
    return k


def _match(p, q, na, nb, ka, kb):
    """Smallest sum of squared distances over all matches that keep the bonds (depth first, cut at the best so far)."""
    square = ((p[:, None] - q[None]) ** 2).sum(2)
    order, seen = [], set()
    for root in sorted(range(len(p)), key=lambda i: ka.count(ka[i])):  # start where there is least choice
        line = [root]
        for i in line:
            if i not in seen:
                seen.add(i)
                order.append(i)
                line += sorted(na[i])
    best, to, used = [np.inf], {}, set()

    def step(n, total):
        if total >= best[0]:
            return
        if n == len(order):
            best[0] = total
            return
        i = order[n]
        known = [to[k] for k in na[i] if k in to]
        for j in sorted(nb[known[0]] if known else range(len(q)), key=lambda j: square[i, j]):
            if j not in used and ka[i] == kb[j] and all(j in nb[k] for k in known):
                to[i] = j
                used.add(j)
                step(n + 1, total + square[i, j])
                used.discard(j)
                del to[i]
    step(0, 0.0)
    return None if np.isinf(best[0]) else best[0]
