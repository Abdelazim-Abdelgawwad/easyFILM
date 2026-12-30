"""An MD trajectory as a few hundred calm frames: molecules whole and together, the site held still, contacts followed.
What is seen is smoothed. Contacts, bonds and distances come from the frames as they are in the file."""
import os
import warnings
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import lru_cache

import gemmi
import numpy as np
from scipy.spatial import cKDTree

from .cutoffs import METAL_CARBON_SLACK
from .interactions import Interaction, contact_key, find_interactions, partner_name
from .structure import BOND_TOLERANCE, LoadError, Structure, kind_of, near

LISTS_ALL_BONDS = (".prmtop", ".parm7", ".top", ".psf", ".tpr")
TOPOLOGIES = (".prmtop", ".parm7", ".top", ".psf", ".gro", ".tpr")  # with .pdb, what a trajectory can go with
SAMPLES = 300       # frames used, evenly spread over the trajectory
CALM, EXACT = 12.0, 2.0  # samples: width of the smoothing of what is seen, and the same where a bond changes
SITE = 15.0         # A around the ligand: the backbone that is held still
OFTEN = 0.3         # share of the frames from which a contact is shown; a real bond always is
BREAKS = 0.4        # A further than a bond may form before it counts as broken, so it does not blink
FORMS, FORMS_H = 0.3, 0.2  # A over the covalent radii at which a bond without a metal forms; short hydrogen bonds stay longer than the second
SHARED = 1.0        # A over the covalent radii: a proton further from its last atom is with none
AROUND = 6.0        # A from the ligand: where bonds are looked for that form or break
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


@dataclass(frozen=True, eq=False)
class Motion:
    xyz: np.ndarray  # samples x atoms x 3
    frames: np.ndarray  # number of each sample in the file
    bonds: tuple = ()  # per sample: the bonds that are there, of those that may change
    met: dict = field(default_factory=dict)  # residue: {kind of contact: the samples it is there in}, also those too rare to show
    tracks: tuple = ()  # per interaction: how much of it is seen in each sample
    lengths: tuple = ()  # per interaction: of a real bond its length in each sample, as in the file; else None

    def subset(self, mask):
        new = np.cumsum(mask) - 1
        return replace(self, xyz=self.xyz[:, mask], bonds=tuple({(int(new[a]), int(new[b])) for a, b in x if mask[a] and mask[b]} for x in self.bonds))

    def at(self, moment):
        """The coordinates between two samples."""
        k = int(min(moment, len(self.xyz) - 1))
        u, after = moment - k, min(k + 1, len(self.xyz) - 1)
        return self.xyz[k] if u == 0 else (1 - u) * self.xyz[k] + u * self.xyz[after]

    def seen(self, k, moment):
        return float(np.interp(moment, np.arange(len(self.xyz)), self.tracks[k]))


def _universe(topology, trajectory):
    import MDAnalysis
    kind = {".top": "ITP" if not _is_amber(topology) else "TOP"}.get(os.path.splitext(topology)[1].lower())
    return MDAnalysis.Universe(topology, trajectory, to_guess=(), **({"topology_format": kind} if kind else {}))


def load_trajectory(topology, trajectory, more=()):
    """The first frame, without solvent, and the motion of the same atoms. more: frames of the file to read besides the evenly spread ones"""
    for path in (topology, trajectory):
        if path.lower().endswith((".filepart", ".part", ".crdownload")):  # WinSCP, browsers
            raise LoadError(f"{os.path.basename(path)} is still being copied. Open it when the copy is complete.")
    try:
        return _load(topology, trajectory, os.path.getmtime(topology), os.path.getmtime(trajectory), more=tuple(more))
    except LoadError:
        raise
    except Exception as e:  # MDAnalysis and its readers raise many kinds
        raise LoadError(f"Cannot read {os.path.basename(trajectory)} with {os.path.basename(topology)}: {str(e) or type(e).__name__}") from e


@lru_cache(1)  # opening a file asks for it several times
def _load(topology, trajectory, *_, more=()):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = _universe(topology, trajectory)
        s, keep = _structure(u)
        total = len(u.trajectory)
        frames = np.unique([*np.linspace(0, total - 1, SAMPLES).round().astype(int), *more])
        if len(wet := _reacting_solvent(u, s, keep, frames)):
            s, keep = _structure(u, wet)
        u.trajectory[0]
        near_bonds = set() if topology.lower().endswith(LISTS_ALL_BONDS) and s.bonds else _by_distance(s, u.atoms.positions[keep], u.dimensions)
        xyz, boxes = np.empty((len(frames), len(keep), 3), np.float32), np.zeros((len(frames), 3, 3))
        for k, f in enumerate(frames):
            ts = u.trajectory[int(f)]
            xyz[k] = ts.positions[keep]
            if ts.dimensions is not None and np.all(ts.dimensions[:3] > 1):
                boxes[k] = ts.triclinic_dimensions
    if not np.isfinite(xyz).all():
        raise LoadError("The trajectory holds coordinates that are not numbers.")
    s = replace(s, xyz=xyz[0].astype(float), bonds=s.bonds | near_bonds)
    if boxes.any(axis=(1, 2)).all():
        _together(s, xyz, boxes)
    s = replace(s, xyz=xyz[0].astype(float), motion=Motion(xyz, frames, _metal_bonds(s, xyz)))
    s.bonds.update(s.motion.bonds[0])
    return s


def _is_amber(path):
    with open(path, errors="replace") as f:
        return f.read(8).startswith("%VERSION")


def _reacting_solvent(u, s, keep, frames):
    """Atoms of the water molecules and ions that come as near to a possible ligand as only a bond is."""
    from MDAnalysis.lib.distances import capped_distance
    own = np.flatnonzero(s.kind == "other")
    rest = np.setdiff1d(np.arange(len(u.atoms)), keep)
    element = np.array([gemmi.Element(str(e)).name for e in _elements(u, np.full(len(u.atoms), "ion"))[rest]]) if len(own) and len(rest) else np.zeros(0)
    rest, element = rest[element != "X"], element[element != "X"]
    if not len(rest):
        return []
    r, q = (np.array([gemmi.Element(str(e)).covalent_r for e in x]) for x in (s.element[own], element))
    both_h = np.isin(s.element[own], ["H", "D"]), np.isin(element, ["H", "D"])
    metal = _is_metal(s)[own]
    found = set()
    for f in frames:
        ts = u.trajectory[int(f)]
        box = ts.dimensions if ts.dimensions is not None and np.all(ts.dimensions[:3] > 1) else None
        (i, j), d = (x.T for x in capped_distance(ts.positions[keep[own]], ts.positions[rest], 3.0, box=box))
        ok = (d < r[i] + q[j] + np.where(both_h[0][i] | both_h[1][j], FORMS_H, np.where(metal[i], BOND_TOLERANCE, FORMS))) & ~(both_h[0][i] & both_h[1][j]) & ~(metal[i] & both_h[1][j])
        found |= set(rest[j[ok]].tolist())
    return np.flatnonzero(np.isin(u.atoms.resindices, u.atoms.resindices[sorted(found)])) if found else []


def _structure(u, also=()):
    """(our Structure of everything but solvent, its atoms in the file). also: atoms of the solvent to keep"""
    a = u.atoms
    size = np.bincount(a.resindices)
    amino = np.zeros(len(size), bool)
    amino[a.resindices[a.names == "CA"]] = True
    kind = np.array([kind_of(str(r.resname), int(size[r.resindex]), not amino[r.resindex]) for r in u.residues])[a.resindices]
    element = _elements(u, kind)
    is_metal = np.array([gemmi.Element(str(e)).is_metal for e in element])
    # sodium, chloride and their like are solvent; zinc or magnesium stays if it sits in the molecule
    molecule = ~np.isin(kind, ["water", "ion"])
    metal = np.flatnonzero((kind == "ion") & is_metal & ~np.isin(element, ["Li", "Na", "K", "Rb", "Cs"]))
    held = molecule.copy()
    solid = np.flatnonzero(molecule & (element != "H"))
    held[metal[np.unique(near(a.positions[metal], a.positions[solid], 2.9)[0])]] = True
    held[list(also)] = True
    massless = (a.masses < 0.1) if hasattr(a, "masses") else False
    keep = np.flatnonzero(held & ~((element == "X") & massless))  # charges beside the atoms, as in some force fields
    if not len(keep):
        raise LoadError("Only solvent found in this topology.")
    if (element[keep] == "X").any():
        i = keep[element[keep] == "X"][0]
        raise LoadError(f"The topology does not say which element the atom {a.names[i]} of {a.resnames[i]} is.")
    names = a.chainIDs if hasattr(a, "chainIDs") else a.segids
    chain = np.array([str(c).strip() for c in names])
    letters = {c: LETTERS[k % len(LETTERS)] for k, c in enumerate(dict.fromkeys(chain[keep]))}
    if any(len(c) != 1 for c in letters):
        chain = np.array([letters.get(c, "A") for c in chain])
    resid = np.array([f"{r}{c}".strip() for r, c in zip(a.resids, a.icodes if hasattr(a, "icodes") else [""] * len(a))])
    used = {}
    if any(used.setdefault((chain[i], resid[i]), a.resindices[i]) != a.resindices[i] for i in keep):  # numbers start again in the next molecule
        first = np.r_[False, np.diff(a.resids[keep]) < 0]
        chain[keep] = np.array(list(LETTERS))[np.cumsum(first) % len(LETTERS)]
    n = len(keep)
    s = Structure(np.zeros((n, 3)), element[keep], np.array([str(x) for x in a.names])[keep], np.array([str(x) for x in a.resnames])[keep], chain[keep], resid[keep],
                  np.array([str(x).strip() for x in a.altLocs])[keep] if hasattr(a, "altLocs") else np.full(n, ""), np.ones(n), np.zeros(n), kind[keep], set())
    if hasattr(a, "bonds"):  # but never those of a metal: the topology keeps them even when they break
        new = np.full(len(a), -1)
        new[keep] = np.arange(n)
        s.bonds.update((int(new[i]), int(new[j])) for i, j in u.bonds.indices if new[i] >= 0 and new[j] >= 0 and not is_metal[i] and not is_metal[j])
    return s, keep


def _elements(u, kind):
    """The element of every atom, "X" if there is no way to tell. What the topology leaves out is told by the mass if it has one, else by the name."""
    from MDAnalysis.lib.distances import distance_array
    a, n = u.atoms, len(u.atoms)
    names, residue, xyz, masses = a.names, a.resindices, a.positions, a.masses if hasattr(a, "masses") else None
    given = [gemmi.Element(str(e).strip()) for e in a.elements] if hasattr(a, "elements") else [gemmi.Element("X")] * n
    out = np.array([e.name for e in given], "U2")
    heavy = {gemmi.Element(k).weight: gemmi.Element(k).name for k in range(17, 104) if k not in (18, 36, 54, 86)}
    weights = np.array(sorted(heavy))
    size = np.bincount(residue)[residue]
    for i in np.flatnonzero(out == "X"):
        mass = float(masses[i]) if masses is not None else None
        if mass is not None and mass < 0.1:
            continue
        if mass is not None and mass > 34:  # a lighter one may have given mass to its hydrogens or taken it from them
            out[i] = heavy[weights[np.abs(weights - mass).argmin()]]
            continue
        name = str(names[i]).lstrip("0123456789")
        one, two = (gemmi.Element(name[:k].capitalize()) for k in (1, 2))
        # CD1 can be carbon or cadmium. Carbon and the other light ones have a neighbour closer than any metal has.
        sure = len(name) > 1 and two.atomic_number and (name[1].islower() or size[i] == 1 or not one.atomic_number or two.name in ("Cl", "Br"))
        if not sure and len(name) > 1 and two.is_metal and kind[i] == "other":
            own = np.flatnonzero(residue == residue[i])
            d = distance_array(xyz[[i]], xyz[own[own != i]], box=u.dimensions)
            sure = d.size and d.min() > 1.57
        out[i] = two.name if sure and (kind[i] in ("other", "ion")) else one.name
    return out


def _reach(s, i, j):
    """Longest bond between these atoms."""
    r = np.array([gemmi.Element(str(e)).covalent_r for e in s.element])
    return r[i] + r[j] + BOND_TOLERANCE


def _is_metal(s):
    return np.array([gemmi.Element(str(e)).is_metal for e in s.element])


def _by_distance(s, xyz, box):
    """Bonds by the sizes of the atoms, also across the border of the periodic box."""
    from MDAnalysis.lib.distances import self_capped_distance
    metal = _is_metal(s)
    pairs, d = self_capped_distance(xyz, 3.0, box=box if box is not None and np.all(box[:3] > 1) else None)
    i, j = np.sort(pairs, axis=1).T
    ok = (d > 0.4) & (d < _reach(s, i, j)) & ~metal[i] & ~metal[j]
    return set(zip(i[ok].tolist(), j[ok].tolist()))


def _metal_bonds(s, xyz):
    metal, other = np.flatnonzero(_is_metal(s)), np.flatnonzero(~_is_metal(s) & ~np.isin(s.element, ["H", "D"]))
    out, before = [], set()
    for x in xyz:
        i, j, d = near(x[metal], x[other], 4.0)
        i, j = metal[i], other[j]
        limit = _reach(s, i, j) - np.where(s.element[j] == "C", BOND_TOLERANCE - METAL_CARBON_SLACK, 0)
        was = np.array([p in before for p in zip(i.tolist(), j.tolist())], bool)
        ok = d < limit + BREAKS * was
        before = set(zip(i[ok].tolist(), j[ok].tolist()))
        out.append(before)
    return tuple(out)


def _changing(s, xyz, own):
    """Bonds without a metal near the atoms `own` that form or break: ({those there} in each sample, all of them)."""
    own, metal, light = list(own), _is_metal(s), np.isin(s.element, ["H", "D"])
    r = sorted({i for x in xyz[:: max(1, len(xyz) // 30)] for i in cKDTree(x[own]).query_ball_tree(cKDTree(x), AROUND) for i in i})
    r, known = np.array(r), set()
    inside = np.zeros(len(s.xyz), bool)
    inside[r] = True
    known = {b for b in s.bonds if inside[list(b)].all() and not metal[list(b)].any()}
    forms = lambda i, j: np.where(light[i] | light[j], FORMS_H, FORMS)
    new = set()
    for x in xyz:
        i, j = r[cKDTree(x[r]).query_pairs(3.2, output_type="ndarray")].T
        ok = ~(light[i] & light[j]) & ~(metal[i] | metal[j])
        i, j = i[ok], j[ok]
        ok = np.linalg.norm(x[i] - x[j], axis=1) < _reach(s, i, j) - BOND_TOLERANCE + forms(i, j)
        new |= set(zip(i[ok].tolist(), j[ok].tolist()))
    pairs = sorted(known | new)
    if not pairs:
        return [set()] * len(xyz), set()
    i, j = np.array(pairs).T
    over = np.linalg.norm(xyz[:, i] - xyz[:, j], axis=2) - _reach(s, i, j) + BOND_TOLERANCE
    listed = np.array([p in known for p in pairs])
    there, was = np.empty(over.shape, bool), listed
    for k, d in enumerate(over):
        there[k] = was = d < forms(i, j) + BREAKS * was
    for h in {a for p in new - known for a in p if light[a]}:  # a proton is with one atom only, and does not go to and fro for nothing
        mine = np.flatnonzero((i == h) | (j == h))
        at = mine[over[0, mine].argmin()]
        for k, d in enumerate(over):
            best = mine[d[mine].argmin()]
            at = best if d[best] < d[at] - FORMS_H else at
            there[k, mine] = (mine == at) & (d[mine] < SHARED)  # half way it is far from both
    loose = ~(listed & there.all(0))
    return [{p for p, x in zip(pairs, now & loose) if x} for now in there], {p for p, x in zip(pairs, loose) if x}


def reacts(s, lig):
    """Does a bond of this ligand form or break?"""
    own, (there, _) = set(lig.atoms), _changing(s, s.motion.xyz, lig.atoms)
    both = [{b for b in a | m if own & set(b)} for a, m in zip(there, s.motion.bonds)]
    return any(x != both[0] for x in both)


# ---------- the periodic box ----------
def _together(s, xyz, boxes):
    """Make every molecule whole, and put the molecules next to each other again. Changes xyz."""
    inverse = np.linalg.inv(boxes)

    def nearest(d):  # the shortest image of a short vector; d: samples x vectors x 3
        return np.einsum("kij,kjl->kil", np.round(np.einsum("kij,kjl->kil", d, inverse)), boxes)

    n = len(s.xyz)
    metal = [set(x) for x in _metal_bonds(s, xyz[:1])]
    nb = [[] for _ in range(n)]
    for a, b in s.bonds | metal[0]:
        nb[a].append(b)
        nb[b].append(a)
    done, molecules = np.zeros(n, bool), []
    for start in range(n):
        if done[start]:
            continue
        done[start] = True
        atoms, level = [start], [start]
        while level:
            pairs = []
            for a in level:
                for b in nb[a]:
                    if not done[b]:
                        done[b] = True
                        pairs.append((b, a))
            level = [b for b, _ in pairs]
            if pairs:
                b, a = np.array(pairs).T
                xyz[:, b] -= nearest(xyz[:, b] - xyz[:, a])
                atoms += level
        molecules.append(np.array(atoms))
    molecules.sort(key=lambda m: (s.kind[m[0]] not in ("protein", "nucleic"), -len(m)))
    placed = molecules[0][::max(1, len(molecules[0]) // 1000)]
    for m in molecules[1:]:
        some = m[::max(1, len(m) // 30)]
        for k in range(len(xyz)):
            x, y = xyz[k, some], xyz[k, placed]
            if s.kind[m[0]] == "lipid":  # a membrane surrounds the protein: the middles count
                x, y = x.mean(0, keepdims=True), y.mean(0, keepdims=True)
            d = (x[:, None] - y).reshape(-1, 3)
            box = np.round(d @ inverse[k]) @ boxes[k]
            xyz[k, m] -= box[((d - box) ** 2).sum(1).argmin()].astype(np.float32)  # the closest two atoms show where it belongs
        if s.kind[m[0]] in ("protein", "nucleic"):
            placed = np.r_[placed, some]


# ---------- the site ----------
def follow(s, lig, calm=True, limits=()):
    """(structure at its most telling moment, with the motion around this ligand, the contacts worth showing). calm: smooth the motion; limits: as in find_interactions"""
    m, own = s.motion, list(lig.atoms)
    xyz = _held(s, own, m.xyz)
    there, loose = _changing(s, m.xyz, own)
    s, m = replace(s, bonds=s.bonds - loose), replace(m, bonds=tuple(a | b for a, b in zip(m.bonds, there)))
    light, metal = np.isin(s.element, ["H", "D"]), _is_metal(s)
    always = set.intersection(*m.bonds)
    stable = {b for b in s.bonds if b not in m.bonds[0]} | always
    seen = {}
    for k, x in enumerate(xyz):
        now = replace(s, xyz=x, bonds=stable | m.bonds[k], motion=None)
        found = {contact_key(s, i): i for i in find_interactions(now, lig, limits)}
        known = {i.ligand_atoms + i.target_atoms for i in found.values() if i.kind in ("metal", "covalent")}
        for pair in m.bonds[k]:  # the other bonds: within the ligand, with a proton, a cofactor or water, or between two residues next to it
            a, b = sorted(pair, key=lambda i: i not in lig.atoms)
            inner, outer = b in lig.atoms, a not in lig.atoms
            if (a, b) in known or (inner or outer) and pair in always or outer and (metal[[a, b]].any() or light[[a, b]].any()):
                continue
            residue = f"{s.name[b]} of the ligand" if inner else f"{s.resname[b]} {s.chain[b]}{s.resid[b]}"
            i = Interaction("metal" if metal[[a, b]].any() else "covalent", (a,), (b,), residue, float(np.linalg.norm(x[a] - x[b])), False)
            found[contact_key(s, i)] = i
        for key, i in found.items():
            if i.kind in ("hydrophobic", "salt_bridge"):  # one for a residue, whichever atoms are nearest at the moment
                key = i.kind, i.residue
            seen.setdefault(key, {})[k] = i
    inter, tracks, met = [], [], {}
    for there in seen.values():
        for k, i in there.items():
            if i.target_atoms[0] not in lig.atoms:
                met.setdefault(partner_name(s, i), {}).setdefault(i.kind, set()).add(k)
        names = {k: contact_key(s, i) for k, i in there.items()}
        most = Counter(names.values()).most_common(1)[0][0]
        i, share = next(there[k] for k in there if names[k] == most), len(there) / len(xyz)
        real = i.kind in ("metal", "covalent")
        proton = light[list(i.ligand_atoms + i.target_atoms)].any()
        track = _track(there, len(xyz), calm=0 if real and not proton else 4)
        if track.max() > 0.5 and (share >= OFTEN or real):
            inter.append(replace(i, distance=float(np.mean([v.distance for v in there.values()])), share=share, inferred=any(v.inferred for v in there.values())))
            tracks.append(track)
    order = sorted(range(len(inter)), key=lambda k: (inter[k].kind != "metal", inter[k].kind, -inter[k].share))
    inter, tracks = [inter[k] for k in order], [tracks[k] for k in order]
    worth = sum((np.asarray(t) * (5 if i.kind in ("metal", "covalent") and i.target_atoms[0] not in lig.atoms else 1) for i, t in zip(inter, tracks)), np.zeros(len(xyz)))
    best = len(xyz) - 1 - int(np.argmax(worth[::-1] > worth.max() - 0.01))
    lengths = tuple(np.linalg.norm(xyz[:, i.ligand_atoms[0]] - xyz[:, i.target_atoms[0]], axis=1) if i.kind in ("metal", "covalent") else None for i in inter)
    weights = calming(len(xyz), [c for i, t in zip(inter, tracks) if i.kind in ("metal", "covalent") for c in np.flatnonzero(np.diff(t > 0.5))]) if calm else np.eye(len(xyz))
    now = {b for b in m.bonds[best] - always if (b[0] in lig.atoms) != (b[1] in lig.atoms)}
    xyz_shown = np.tensordot(weights, xyz, 1)
    s = replace(s, xyz=xyz_shown[best].astype(float), bonds=stable | now, motion=replace(m, xyz=xyz_shown, tracks=tuple(tracks), lengths=lengths, met=met))
    return s, inter


def _held(s, own, xyz):
    """Every sample laid on the first by the backbone around the ligand."""
    back = np.flatnonzero(np.isin(s.kind, ["protein", "nucleic"]) & np.isin(s.name, ["CA", "P", "C1'"]))
    if len(back) < 4:
        back = np.flatnonzero(np.isin(s.kind, ["protein", "nucleic", "lipid"]) & ~np.isin(s.element, ["H", "D"]))
    if len(back) < 4:
        back = np.array(own)
    close = set()
    for x in xyz[:: max(1, len(xyz) // 10)]:
        close |= set(near(x[back], x[own], SITE)[0].tolist())
    if len(close) >= 8:
        back = back[sorted(close)]
    if len(back) < 3:
        return xyz - xyz[:, own].mean(1, keepdims=True) + xyz[0, own].mean(0)
    middle = xyz[:, back].mean(1, keepdims=True)
    a = (xyz[:, back] - middle).astype(float)
    U, _, V = np.linalg.svd(np.einsum("kni,nj->kij", a, a[0]))
    flip = np.sign(np.linalg.det(U @ V))
    U[:, :, 2] *= flip[:, None]
    return ((xyz - middle) @ (U @ V) + middle[0]).astype(np.float32)


def smooth(x, width):
    """Along the samples, with a gaussian; the ends are repeated."""
    r = int(3 * width)
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / width) ** 2)
    out = np.zeros_like(x)
    for k, v in zip(range(-r, r + 1), w / w.sum()):
        out += (v * x[np.clip(np.arange(len(x)) + k, 0, len(x) - 1)]).astype(x.dtype)
    return out


def calming(n, changes):
    """Weights, samples x samples, that take out the trembling of the atoms. Near the changes of a bond only a little, so that they are not smeared."""
    k = np.arange(n)
    far = np.min([np.abs(k - c - 0.5) for c in changes], axis=0) if len(changes) else np.full(n, np.inf)
    width = np.clip(far / 3, EXACT, min(CALM, max(EXACT, n / 25)))
    w = np.exp(-0.5 * ((k[:, None] - k) / width[:, None]) ** 2)
    return (w / w.sum(1, keepdims=True)).astype(np.float32)


def _track(there, n, calm):
    """1 while the contact is there, without blinking, with soft ends."""
    on = np.zeros(n, np.float32)
    on[list(there)] = 1
    if calm:
        on = (smooth(on, calm) > 0.5).astype(np.float32)
    return np.clip(smooth(on, 1.0), 0, 1).round(3)  # 0.99999 would be drawn as half gone, in two passes
