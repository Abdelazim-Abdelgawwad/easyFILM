"""Load a structure file into plain numpy arrays."""
from dataclasses import dataclass, replace

import gemmi
import numpy as np

BOND_TOLERANCE = 0.4  # A over the sum of covalent radii (Cordero et al., Dalton Trans. 2008, 2832; radii from gemmi)

WATER = {"HOH", "WAT", "DOD", "TIP", "TIP3", "TIP4", "TP3", "SOL", "SPC", "OPC"}
PROTEIN = {"HID", "HIE", "HIP", "HSD", "HSE", "HSP", "CYX", "CYM", "ASH", "GLH", "LYN", "ACE", "NME", "NMA"}  # Amber, CHARMM
NUCLEIC = {f"{d}{b}{e}" for d in ("", "D", "R") for b in "ACGTU" for e in ("3", "5")} | {"ADE", "GUA", "CYT", "THY", "URA"}
LIPID = (
    {f"{t}{h}" for t in ("PO", "DO", "DP", "DM", "DL", "DS", "SO", "PL", "DY") for h in ("PC", "PE", "PG", "PS", "PA")}
    | {"PSM", "SSM", "CHL1", "CHOL", "POPI", "SAPI", "TOCL", "TOCL2"}  # CHARMM
    | {"PC", "PE", "PS", "PGR", "PH-", "PA", "OL", "MY", "LAL", "ST", "AR", "DHA", "CHL"}  # Amber Lipid21
    | {"CLR", "POV", "PC1", "PCW", "PEE", "PTY", "PEF", "PGV", "LHG", "CDL", "PEK", "PLM", "OLA", "OLC", "OLB", "MYR", "STE"}  # PDB
)


class LoadError(Exception):
    pass


@dataclass(frozen=True, eq=False)
class Structure:
    xyz: np.ndarray
    element: np.ndarray
    name: np.ndarray
    resname: np.ndarray
    chain: np.ndarray
    resid: np.ndarray  # str, includes the insertion code
    altloc: np.ndarray  # "" if none
    occupancy: np.ndarray
    charge: np.ndarray
    kind: np.ndarray  # protein nucleic lipid water ion other
    bonds: set
    motion: object = None  # trajectory.Motion of the same atoms, if there is one

    def subset(self, mask) -> "Structure":
        new = np.cumsum(mask) - 1
        arrays = {k: v[mask] for k, v in self.__dict__.items() if k not in ("bonds", "motion")}
        return Structure(**arrays, motion=self.motion and self.motion.subset(mask), bonds={(int(new[a]), int(new[b])) for a, b in self.bonds if mask[a] and mask[b]})

    def without_alternate(self, keep: str) -> "Structure":
        """One conformation. A residue that has no `keep` version shows its most occupied one,
        unless that would overlap the kept atoms (two ligands sharing one site)."""
        mask = self.altloc == ""
        groups = {}
        for i in np.flatnonzero(~mask):
            groups.setdefault((self.chain[i], self.resid[i]), []).append(i)
        rest = []
        for atoms in groups.values():
            atoms = np.array(atoms)
            chosen = atoms[self.altloc[atoms] == keep]
            mask[chosen] = True
            if not len(chosen):
                best = min(set(self.altloc[atoms]), key=lambda a: (-self.occupancy[atoms[self.altloc[atoms] == a]].mean(), a))
                rest.append(atoms[self.altloc[atoms] == best])
        for atoms in rest:
            kept = np.flatnonzero(mask & (self.altloc != ""))
            if not len(near(self.xyz[atoms], self.xyz[kept], 1.0)[0]):
                mask[atoms] = True
        return self.subset(mask)


def join(target: Structure, pose: Structure):
    """A docked pose from its own file, added to the structure it was docked to. Also the number of its first atom."""
    if (pose.kind == "lipid").all():  # a fatty acid or cholesterol, docked
        pose = replace(pose, kind=np.full(len(pose.kind), "other"))
    if np.isin(pose.kind, ["protein", "nucleic", "lipid"]).any():
        raise LoadError("The docked pose must hold only the ligand. Open a file with both as the docked structure.")
    pose = pose.subset(pose.kind != "water")
    # a ligand still in the pocket gives way to the docked one
    old = {(target.chain[i], target.resid[i]) for i in near(target.xyz, pose.xyz, 1.5)[0] if target.kind[i] == "other"}
    target = target.subset(np.array([r not in old for r in zip(target.chain, target.resid)]))
    chain = pose.chain
    if set(zip(target.chain, target.resid)) & set(zip(pose.chain, pose.resid)):  # one residue number, two residues
        free = next(c for c in "LXYZABCDEFGHIJKMNOPQRSTUVWabcdefghijklmnopqrstuvwxyz0123456789" if c not in set(target.chain))
        chain = np.full(len(chain), free)
    n = len(target.xyz)
    both = {k: np.concatenate([v, chain if k == "chain" else getattr(pose, k)]) for k, v in target.__dict__.items() if k not in ("bonds", "motion")}
    s = Structure(**both, bonds=target.bonds | {(a + n, b + n) for a, b in pose.bonds})
    radius = np.array([gemmi.Element(str(e)).covalent_r for e in s.element])
    i, j, d = near(target.xyz, pose.xyz, 2 * radius.max() + BOND_TOLERANCE)
    ok = (d < radius[i] + radius[j + n] + BOND_TOLERANCE) & (target.kind[i] != "water")
    s.bonds.update(zip(i[ok].tolist(), (j[ok] + n).tolist()))
    return s, n


def near(a, b, r):
    """All pairs closer than r: (index in a, index in b, distance). Grid search."""
    if not len(a) or not len(b):
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    lo = np.minimum(a.min(0), b.min(0))
    ca, cb = (np.floor((x - lo) / r).astype(np.int64) + 1 for x in (a, b))
    dims = np.maximum(ca.max(0), cb.max(0)) + 2
    step = np.array([dims[1] * dims[2], dims[2], 1])
    kb = cb @ step
    order = np.argsort(kb, kind="stable")
    ii, jj = [], []
    for offset in np.ndindex(3, 3, 3):
        k = (ca + np.array(offset) - 1) @ step
        first = np.searchsorted(kb[order], k, "left")
        n = np.searchsorted(kb[order], k, "right") - first
        ii.append(np.repeat(np.arange(len(a)), n))
        jj.append(order[np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(first, n)])
    i, j = np.concatenate(ii), np.concatenate(jj)
    d = np.linalg.norm(a[i] - b[j], axis=1)
    ok = d < r
    return i[ok], j[ok], d[ok]


def _names(chain, res):
    """Four-letter names (POPC, TIP3) sit in the column gemmi reads as the start of a two-letter chain."""
    long = res.name + chain.name[:1]
    if len(chain.name) == 2 and len(long) == 4 and long in WATER | LIPID:
        return chain.name[1:].strip(), long
    return chain.name, res.name


def _element(at) -> str:
    """Some programs cut the element column to one letter; a name like Cl1 or Ir1 (not CL1) still tells."""
    two = at.name[:2]
    if len(two) == 2 and two[0] == at.element.name and two[1].islower() and gemmi.Element(two).name == two:
        return two
    return at.element.name


def kind_of(name, size, hetero=False) -> str:
    if name in ("UNK", "UNL", "UNX") and hetero:  # docking output calls the ligand "unknown"
        return "ion" if size == 1 else "other"
    if name in WATER:
        return "water"
    if name in PROTEIN:
        return "protein"
    if name in NUCLEIC:
        return "nucleic"
    if name in LIPID:
        return "lipid"
    kind = gemmi.find_tabulated_residue(name).kind
    if kind in (gemmi.ResidueKind.AA, gemmi.ResidueKind.AAD, gemmi.ResidueKind.PAA, gemmi.ResidueKind.MAA):
        return "protein"
    if kind in (gemmi.ResidueKind.DNA, gemmi.ResidueKind.RNA):
        return "nucleic"
    return "ion" if size == 1 else "other"


def load(path: str) -> Structure:
    """First model of a PDB or mmCIF file."""
    try:
        st = gemmi.read_structure(path)
    except (OSError, RuntimeError, ValueError) as e:
        raise LoadError(f"Cannot read {path}: {e}") from e
    if not len(st) or not st[0].count_atom_sites():
        raise LoadError(f"{path} contains no atoms.")
    rows, serial, index = [], {}, {}
    for chain in st[0]:
        for res in chain:
            cname, rname = _names(chain, res)
            kind = kind_of(rname, len(res), res.het_flag == "H" or not any(at.name == "CA" for at in res))
            if len(res) > 1 and any(at.element.is_metal for at in res):  # RU3 can be uridine or a ruthenium complex
                kind = "other"
            for at in res:
                alt = at.altloc.replace("\0", "")
                index[chain.name, str(res.seqid), res.name, at.name, alt] = serial[at.serial] = len(rows)
                rows.append((at.pos.tolist(), _element(at), at.name, rname, cname, str(res.seqid), alt, at.occ, at.charge, kind))
    cols = [np.array(c) for c in zip(*rows)]
    s = Structure(*cols, bonds=set())
    s.bonds.update(_bonds(s, st, serial, index))
    return s


def _bonds(s, st, serial, index):
    radius = np.array([gemmi.Element(e).covalent_r for e in s.element])
    i, j, d = near(s.xyz, s.xyz, 2 * radius.max() + BOND_TOLERANCE)
    ok = (i < j) & (d > 0.4) & (d < radius[i] + radius[j] + BOND_TOLERANCE)
    pairs = list(zip(i[ok].tolist(), j[ok].tolist()))
    listed = []  # bonds written in the file, unless they reach into a symmetry copy
    for con in st.connections:
        if con.type != gemmi.ConnectionType.Hydrog and con.asu != gemmi.Asu.Different:
            ends = [index.get((p.chain_name, str(p.res_id.seqid), p.res_id.name, p.atom_name, p.altloc.replace("\0", ""))) for p in (con.partner1, con.partner2)]
            listed.append(ends)
    for a, others in st.conect_map.items():
        listed += [[serial.get(a), serial.get(b)] for b in others]
    pairs += [tuple(sorted(p)) for p in listed if None not in p and np.linalg.norm(s.xyz[p[0]] - s.xyz[p[1]]) < 3.5]
    for a, b in pairs:
        same = s.chain[a] == s.chain[b] and s.resid[a] == s.resid[b]
        clash = s.altloc[a] and s.altloc[b] and s.altloc[a] != s.altloc[b]
        if a != b and not clash and (same or "water" not in (s.kind[a], s.kind[b])):
            yield a, b
