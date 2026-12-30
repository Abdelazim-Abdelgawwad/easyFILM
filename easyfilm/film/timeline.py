"""The shots: overview, approach, interactions, orbit, hold. One FrameScene per frame."""
from dataclasses import replace

import numpy as np

from ..model.interactions import KINDS
from ..model.trajectory import smooth
from ..render.chart import SIZE
from ..render.look import PROTEIN_LOOKS
from ..render.sizes import aspect, text_unit
from .camera import AFTER, BEFORE, best_views, better_side, blockers, bond_seen, clear, holding, long_axis, openness, overview, score_view, turned
from .scene import TAN, Camera, FrameScene

FPS = 30
SHOTS = (("overview", 0.20), ("approach", 0.25), ("interactions", 0.25), ("orbit", 0.25), ("hold", 0.05))
MIN_LENGTH = 8.0
DRIFT = 4.0          # degrees per second in the overview
FRONT, BACK = 16.0, 34.0    # A shown before and behind the ligand in close-up
FADE = 15            # frames
WIDER, CRYSTAL = (0.0, 0.5), (0.3, 0.5)  # parts of the orbit: make room for the crystal ligand, let it fade in
FOLLOW = 15.0        # samples of the trajectory over which the camera evens out the ligand's way
LAST_PART = 0.2      # of the way in, left for the time until the last bond has changed
FACE = 0.6           # a base is seen well when its face is turned at least this much (a cosine) to the viewer
END_ON = 0.3         # cosine to the axis of a helix; smaller is as good as seen from the side
SLOW = 10.0, 6.0     # how much slower the trajectory goes where a bond changes, and for how many samples
CLOSER = 2.2, 1.0, 1.6, 2.4  # seconds: move to a bond that changes, stay before the change, stay after it, move back
NEAREST = 16.0       # A from there
TELL = 6             # frames a distance stays written
REAL = "metal", "covalent"  # bonds, there from the start; the other contacts come when the camera is near
FLOW = 0.5           # beads per second
CLOSING = 4          # seconds the closing card adds to the film
SETTLE = 1.5         # of them until it is there
LOOK = 3.2, 36.0     # and there the camera turns, in these seconds and by at most these degrees, to where a new bond is seen best
SITE = 8.6           # A of the ligand around a new bond that the closing card shows
COVERED = 0.5        # A; a contact this close to a stick before it cannot be seen
APART = 0.8          # A between a new bond and its neighbours in the picture; more is no better
TITLE_ROOM = 0.88, 0.12  # with a title: the structure this much smaller, and lower by this part of half the height


def ease(u):
    """0 to 1 with no start or stop to be felt (zero speed and acceleration at both ends)."""
    u = np.clip(u, 0, 1)
    return u ** 3 * (u * (6 * u - 15) + 10)


def frames_of(project):
    """Frames of the film with its closing card."""
    return round(project.length_s * FPS) + CLOSING * FPS * project.closing


def story(film):
    """Frames before the closing card."""
    return sum(not x.closing for x in film)


def spans(n):
    """{shot: (first frame, frame after the last)}; n: frames without the closing card"""
    edges = np.round(np.cumsum([0] + [w for _, w in SHOTS]) * n).astype(int)
    return {name: (int(a), int(b)) for (name, _), a, b in zip(SHOTS, edges, edges[1:])}


def _changes(s, inter):
    """[(number of a bond that forms or breaks during the trajectory, sample)]"""
    return [(k, int(c)) for k, (x, track) in enumerate(zip(inter, s.motion.tracks if s.motion else ())) if x.kind in REAL
            for c in np.flatnonzero(np.diff(np.asarray(track) > 0.5))]


def in_frame(s, lig, inter):
    """Atoms that never leave the picture: the ligand, and where a bond forms or breaks also what it is with."""
    ends = {i for k, _ in _changes(s, inter) for i in inter[k].ligand_atoms + inter[k].target_atoms}
    if not ends:
        return list(lig.atoms)
    return sorted(ends | set(lig.atoms) | {i for r in _bonded(s, lig, inter) for i in _base(s, r)})


def _bonded(s, lig, inter):
    """(chain, resid) of the residues with a real bond to the ligand."""
    return {(str(s.chain[i]), str(s.resid[i])) for x in inter if x.kind in REAL for i in x.ligand_atoms + x.target_atoms if i not in lig.atoms}


def _sticks(s, lig, inter):
    """Atoms of the ligand and of all it has a real bond to."""
    return sorted(set(lig.atoms) | {i for r in _bonded(s, lig, inter) for i in np.flatnonzero((s.chain == r[0]) & (s.resid == r[1])).tolist()})


def _base(s, residue):
    """Its side chain or base, without hydrogens."""
    return [i for i in np.flatnonzero((s.chain == residue[0]) & (s.resid == residue[1]) & ~np.isin(s.element, ["H", "D"])).tolist()
            if "'" not in s.name[i] and s.name[i] not in ("P", "OP1", "OP2", "O1P", "O2P", "N", "C", "O")]


def _around(s, x, ends, sticks):
    """(the atoms near this bond, the bond as bond_seen() wants it), with the atoms at x."""
    others = np.setdiff1d(np.flatnonzero(~np.isin(s.element, ["H", "D"])), ends)
    others = others[np.linalg.norm(x[others] - x[ends[0]], axis=1) < 25]
    thin = np.isin(others, sticks)
    return others, (x[ends[0]], x[ends[1]], x[others[thin]], x[others[~thin]])


def _score(s, lig, inter):
    """How good a direction is: for the site, and even more for a bond that forms or breaks."""
    bonds, faces = [], []
    sticks = _sticks(s, lig, inter)
    for k, c in _changes(s, inter):
        ends = inter[k].ligand_atoms[0], inter[k].target_atoms[0]
        there = np.asarray(s.motion.tracks[k]) > 0.5
        x = s.motion.xyz[c + 3 if there[min(c + 3, len(there) - 1)] else max(0, c - 3)] if c + 3 < len(there) else s.motion.xyz[c]
        others, bond = _around(s, x, ends, sticks)
        bonds.append(bond)
        for r in _bonded(s, lig, [inter[k]]):
            base = _base(s, r)
            if len(flat := x[base]) > 3 and s.kind[base[0]] == "nucleic":
                rest = np.setdiff1d(others, np.flatnonzero((s.chain == r[0]) & (s.resid == r[1])))
                faces.append((np.linalg.svd(flat - flat.mean(0))[2][2], flat, x[rest]))

    def score(d):
        d = np.atleast_2d(d)
        points = score_view(s, lig, inter, d)
        if bonds:
            points = points + 3.0 * len(bonds) * bond_seen(bonds, d)
        for normal, base, rest in faces:
            points = points + 7.0 * np.minimum(np.abs(d @ normal), FACE) / FACE * (0.5 + 0.5 * clear(base, rest, d)) / len(faces)
        return points
    return score


def _swing(project, s):
    """Degrees turned while the contacts appear, and after that. Less in a trajectory, which moves enough by itself."""
    return tuple(w * project.length_s * DRIFT / 2 for name, w in SHOTS if name in ("interactions", "orbit")) if s.motion else (BEFORE, AFTER)


def close_view(project, s, lig, inter):
    """The camera at the start of the orbit."""
    if project.user_view is not None:
        # the same picture, but with the centre at the depth of the ligand: the film turns around it and never cuts it away
        v = project.user_view
        depth = float((s.xyz[list(lig.atoms)].mean(0) - v.center) @ v.rotation[2])
        depth = min(depth, v.distance - 5.0)  # a ligand behind the viewer cannot be saved; the checks will say so
        return Camera(v.rotation, v.center + depth * v.rotation[2], v.distance - depth)
    views = best_views(s, lig, inter, project.view_index + 1, _score(s, lig, inter), _swing(project, s), aspect(project.shape))
    return views[min(project.view_index, len(views) - 1)]


def _fitted(project, s, lig, inter, close, turns):
    """A view chosen in a film of another shape: of the ligand and its contacts, what was in it stays in the picture for all these turns."""
    if project.user_view is None or project.shape == project.view_shape:
        return close
    points = s.xyz[sorted(set(lig.atoms) | {i for x in inter for i in x.target_atoms})]
    x, y, _ = close.to_screen(points).T
    points = points[(np.abs(x) <= aspect(project.view_shape)) & (np.abs(y) <= 1)]
    if s.motion and len(points):  # the camera goes with the middle of the ligand; its ends swing
        own = s.motion.xyz[::max(1, len(s.motion.xyz) // 40), list(lig.atoms)]
        points = np.vstack([points, (own - own.mean(1, keepdims=True) + s.xyz[list(lig.atoms)].mean(0)).reshape(-1, 3)])
    cams, wide_by = [turned(close, a) for a in turns], aspect(project.shape)
    if not len(points) or holding(cams, points, aspect=wide_by) is None:
        return close
    p = (points - close.center) @ close.rotation[:2].T
    center = close.center + (p.min(0) + p.max(0)) / 2 @ close.rotation[:2]
    return Camera(close.rotation, center, max(close.distance, holding(cams, points, 0.88, center, wide_by)[1]))


def build_film(project, loaded=None, reference=None):
    if project.length_s < MIN_LENGTH:
        raise ValueError(f"A film needs at least {MIN_LENGTH:g} s.")
    s, lig, inter = loaded or project.load()
    reference = reference or project.load_reference(s, lig)
    n, wide_by = round(project.length_s * FPS), aspect(project.shape)
    t = np.arange(n)
    span = spans(n)
    shown = project.shown(s, inter)
    close = close_view(project, s, lig, inter)
    a, b = span["approach"]
    # turn and roll add up at a right angle; together their fastest moment stays under 22 degrees per second
    most = 0.7 * (22 - DRIFT) / 1.875 * (b - a) / FPS  # 1.875 = peak speed of ease()
    side = better_side(_score(s, lig, inter), close, _swing(project, s))
    turn = side * ((t - span["orbit"][0]) * DRIFT / 2 / FPS if s.motion else _turn(n, span, min(50.0, most)))  # the trajectory moves enough
    close = _fitted(project, s, lig, [inter[k] for k in shown], close, turn[b::15])
    u = ease((t - a) / (b - a))
    if (axis := long_axis(s)) is not None:  # begin with the helix from the side, and swing to the close-up on the way in
        def swing():
            ends = {e: abs(turned(close, turn[a // 2] + e).rotation[2] @ axis) for e in np.linspace(-most, most, 41)}
            return min(ends, key=lambda e: (max(ends[e], END_ON), abs(e)))
        if s.motion and swing() * side > 0:  # drift the same way from the start
            speed = side * DRIFT / 2 / FPS * (2 * u - 1)
            turn = np.cumsum(speed)
            turn -= turn[span["orbit"][0]]
        turn = turn + (1 - u) * swing()
    wide = overview(s, lig, turned(close, turn[a // 2]), most, wide_by)
    roll = np.arctan2(*(wide.rotation @ turned(close, turn[a // 2]).rotation.T)[0, 1::-1])
    # the whole system must stay in the frame while it drifts
    far = max(overview(s, lig, turned(close, turn[k]), most, wide_by).distance for k in np.linspace(0, a - 1, 5).astype(int))
    distance = np.exp((1 - u) * np.log(max(far, close.distance)) + u * np.log(close.distance))
    # the centre moves with the zoom, so the ligand glides to the middle in a straight line
    share = (distance - close.distance) / max(far - close.distance, 1e-6) if far > close.distance else 1 - u
    centers = close.center + share[:, None] * (wide.center - close.center)

    atoms = np.isin(s.kind, ["protein", "nucleic", "lipid"])
    atoms[list(lig.atoms)] = True
    reach = float(np.linalg.norm(s.xyz[atoms] - close.center, axis=1).max()) + 10
    front, back = (np.exp((1 - u) * np.log(max(reach, r)) + u * np.log(r))
                   for r in (max(FRONT, 0.36 * close.distance), max(BACK, 0.75 * close.distance)))

    o = span["orbit"]
    part = lambda w: ease(((t - o[0]) / (o[1] - o[0]) - w[0]) / (w[1] - w[0]))
    crystal = part(CRYSTAL) if reference else 0.0 * t
    if reference:
        both = np.vstack([s.xyz[list(lig.atoms)], reference.structure.xyz])
        late = [turned(close, turn[k]) for k in np.linspace(o[0], n - 1, 6).astype(int)]
        if room := holding(late, both, aspect=wide_by):
            v = part(WIDER)
            deep = max(np.abs((both - room[0]) @ c.rotation[2]).max() for c in late)
            centers = centers + v[:, None] * (room[0] - close.center)
            distance = distance * np.exp(v * np.log(room[1] / close.distance))
            front, back = (r * np.exp(v * np.log(max(1.0, new / r[-1])))
                           for r, new in ((front, max(0.36 * room[1], deep + 8)), (back, max(0.75 * room[1], deep + 20))))

    moment = _moments(s, n, inter)
    if s.motion:  # the camera goes with the ligand, slowly
        way = s.motion.xyz[:, list(lig.atoms)].mean(1) - s.xyz[list(lig.atoms)].mean(0)
        way = smooth(way, FOLLOW)
        centers = centers + u[:, None] * np.column_stack([np.interp(moment, np.arange(len(way)), x) for x in way.T])
        if (core := in_frame(s, lig, inter)) != list(lig.atoms) and project.user_view is None:
            # one move: from the whole structure to where the bonds change, with the ligand in the picture; the last part of it slowly
            x = [s.motion.at(m)[core] for m in moment]
            seen = [(y @ r.T, r) for y, r in zip(x, (turned(close, a).rotation for a in turn))]
            middle = smooth(np.array([(y.min(0) + y.max(0)) / 2 @ r for y, r in seen]), 1.5 * FPS)
            need = lambda fill: [holding([turned(close, turn[k])], x[k], fill, middle[k], wide_by)[1] for k in range(b, n, 5)]
            near = max(np.percentile(need(0.75), 75), max(need(0.95)))  # one short swing does not keep the camera away
            last = int(np.searchsorted(moment, max(c for _, c in _changes(s, inter))))
            w = 1 - (1 - LAST_PART) * u - LAST_PART * ease((t - a) / (max(last, b) - a))
            distance = near * (max(far, near) / near) ** w
            share = (distance - near) / max(far - near, 1e-6)
            centers = middle + share[:, None] * (wide.center - middle)

        closer, middle, near = _closer(s, lig, inter, moment, turn, close, wide_by)
        centers = centers + closer[:, None] * (middle - centers)
        distance = distance * np.minimum(1, near / distance) ** closer
    else:
        closer = 0.0 * t

    cams = []
    for k in t:
        c, r = np.cos(roll * (1 - u[k])), np.sin(roll * (1 - u[k]))
        rot = np.array([[c, r, 0], [-r, c, 0], [0, 0, 1]]) @ turned(close, turn[k]).rotation
        cams.append(Camera(rot, centers[k], float(distance[k])))
    # what hides the ligand turns to glass early in the approach, so the ligand is seen all the way in
    path = np.union1d(np.linspace(a + 0.4 * (b - a), n - 1, 12).astype(int), np.flatnonzero(closer == 1)[::30])
    faded = frozenset(blockers(s, lig, [inter[k] for k in shown], [cams[k] for k in path]))
    if s.motion:
        for k in path:
            faded |= blockers(replace(s, xyz=s.motion.at(moment[k])), lig, [inter[j] for j in shown], [cams[k]])
    if reference:
        faded |= blockers(s, lig, [], [cams[k] for k in np.linspace((o[0] + o[1]) // 2, n - 1, 5).astype(int)], reference.structure.xyz)
    faded -= _bonded(s, lig, inter)  # never glass
    partners = _partners(s, inter, shown, project.picked)
    solid = 1 - ease((t - a) / (0.4 * (b - a)))
    residues = ease((t - (a + 0.65 * (b - a))) / (0.35 * (b - a)))
    surface = _surface(project.protein_look, n)
    contacts = _contacts([inter[k].kind for k in shown], shown, span["interactions"], t)

    title = 1 - ease((t - 0.8 * a) / (0.2 * a)) if project.title or project.subtitle else 0.0 * t
    if title.any():
        size, low = TITLE_ROOM
        cams = [Camera(c.rotation, c.center + v * low * TAN * c.distance / size * c.rotation[1], c.distance * size ** -v) for c, v in zip(cams, 1 - u)]
    corner = _corner(s, lig, inter, cams[b:], moment[b:], wide_by) if s.motion else 0
    film = [FrameScene(
        int(k), cams[k],
        dict(target=1.0, surface=float(surface[k]), residues=float(residues[k]), ligand=1.0, faded=float(solid[k]), reference=float(crystal[k])),
        {j: float(v[k]) for j, v in contacts.items() if v[k] > 0},
        faded, float(front[k]), float(back[k]), partners=partners, moment=moment[k], flow=float(k * FLOW / FPS), closer=float(closer[k]),
        told=round(moment[k - k % TELL]) if s.motion else None, corner=corner, title=float(title[k])) for k in t]
    if project.closing:
        new = _new_bonds(s, inter) if project.user_view is None else []
        there = [inter[k] for k in shown if not s.motion or s.motion.seen(k, moment[-1]) > 0.5]
        held = _site(s, lig, new, moment[-1]) if new else _held(s, lig, there, moment[-1], reference)
        look = _to_new_bonds(s, lig, inter, film[-1], held, wide_by) if new else _to_contacts(s, lig, there, film[-1], held, wide_by)
        film += _closing(film[-1], turn[-1] - turn[-2], held, wide_by, look, bool(new))
        if any(look):
            faded |= blockers(replace(s, xyz=_at(s, moment[-1])), lig, [inter[k] for k in shown], [x.camera for x in film[n::15]]) - _bonded(s, lig, inter)
            film = [replace(x, faded=faded) for x in film]
    return with_contacts(film, s, inter, shown, project.picked) if s.motion else film


def _held(s, lig, inter, moment, reference):
    """What stays in the picture beside the words of the closing card."""
    x = _at(s, moment)[sorted({*in_frame(s, lig, inter), *(i for x in inter for i in x.target_atoms)})]
    return np.vstack([x, reference.structure.xyz]) if reference else x


def _at(s, moment):
    return s.motion.at(moment) if s.motion else s.xyz


def _new_bonds(s, inter):
    """The bonds that have formed during the trajectory and are there at its end."""
    return [inter[k] for k in sorted({k for k, _ in _changes(s, inter)}) if s.motion.tracks[k][-1] > 0.5]


def _site(s, lig, new, moment):
    """What the closing card shows of new bonds: the ligand near them, and all of the residues they are with but the phosphate."""
    x, own = s.motion.at(moment), np.array(lig.atoms)
    near = own[np.min([np.linalg.norm(x[own] - x[b.ligand_atoms[0]], axis=1) for b in new], 0) < SITE]
    ends = [i for b in new for i in b.target_atoms]
    whole = [i for r in _bonded(s, lig, new) for i in np.flatnonzero((s.chain == r[0]) & (s.resid == r[1]) & ~np.isin(s.element, ["H", "D"]))
             if s.name[i] not in ("P", "OP1", "OP2", "O1P", "O2P")]
    return x[sorted({*near.tolist(), *ends, *whole})]


def _beside_words(cams, held, wide_by, close=False):
    """These cameras moved so that `held` is in the free part of the closing card. close: also nearer than they are, with some room at the edge"""
    left, right, low, high = (0.0, (0.84 if close else 0.94) * wide_by, -0.9, 0.9) if wide_by > 1 else (-0.92 * wide_by, 0.92 * wide_by, 0.02, 0.92)
    p = np.array([(held - c.center) @ c.rotation.T for c in cams])
    most, least = p[..., :2].max(1), p[..., :2].min(1)
    need = ((most - least) / np.array([right - left, high - low])).max(1) / TAN + p[..., 2].max(1)
    distance = max(NEAREST if close else cams[0].distance, float(need.max()))
    shift = (most + least) / 2 - np.array([left + right, low + high]) / 2 * TAN * distance
    return [Camera(c.rotation, c.center + v @ c.rotation[:2], distance) for c, v in zip(cams, shift)]


def _ways(last, held, wide_by, close=False):
    """[(yaw, pitch)] the camera can turn from the last picture to the closing card, and where it is then."""
    steps = np.arange(-LOOK[1], LOOK[1] + 1, 6)
    ways = np.array([(a, b) for a in steps for b in steps if np.hypot(a, b) <= LOOK[1]])
    return ways, [_beside_words([turned(last.camera, *w)], held, wide_by, close)[0] for w in ways]


def _contact_seen(s, lig, inter, cams, moment=None):
    """How well each contact is seen by each camera, 0 to 1: from the side, and with no stick before it."""
    x, own = _at(s, moment), np.array(lig.atoms)
    sides = {i for r in {(s.chain[i], s.resid[i]) for b in inter for i in b.target_atoms} for i in _base(s, r)}
    drawn = {*own[~np.isin(s.element[own], ["H", "D"])].tolist(), *sides}
    sticks = np.array([p for i, j in s.bonds if i in drawn and j in drawn for p in (x[i], (x[i] + x[j]) / 2, x[j])] + [x[i] for i in drawn])
    eyes, out = np.array([c.center + c.distance * c.rotation[2] for c in cams]), []
    for b in inter:
        p, q = (x[list(t)].mean(0) for t in (b.ligand_atoms, b.target_atoms))
        d = eyes - (p + q) / 2
        d /= np.linalg.norm(d, axis=1)[:, None]
        side = np.sqrt(np.clip(1 - (d @ (q - p) / np.linalg.norm(q - p)) ** 2, 0, 1))
        out.append(clear(p + np.outer(np.linspace(0.2, 0.8, 5), q - p), sticks, d, COVERED) * np.minimum(1, side / 0.5))
    return np.array(out)


def _to_contacts(s, lig, inter, last, held, wide_by):
    """(yaw, pitch) from the last picture to one in which nothing covers a contact; a short way counts for something."""
    if not inter:
        return 0.0, 0.0
    ways, cams = _ways(last, held, wide_by)
    x, d = _at(s, last.moment), np.array([c.rotation[2] for c in cams])
    own = [i for i in lig.atoms if s.element[i] not in ("H", "D")]
    rest = np.isin(s.kind, ["protein", "nucleic", "lipid"]) & ~np.isin(s.element, ["H", "D"])
    rest[list(lig.atoms)] = False
    rest = x[rest & (np.linalg.norm(x - x[own].mean(0), axis=1) < 30)]
    middles = [(x[list(b.ligand_atoms)].mean(0) + x[list(b.target_atoms)].mean(0)) / 2 for b in inter]
    seen = _contact_seen(s, lig, inter, cams, last.moment) * (0.5 + 0.5 * np.array([clear([p], rest, d) for p in middles]))  # that turns to glass and hides only half
    points = seen.mean(0) + seen.min(0) + clear(x[own], rest, d) + 0.5 * openness(x[own], d)
    return tuple(map(float, ways[int(np.argmax(points - 0.4 * np.hypot(*ways.T) / LOOK[1]))]))


def _to_new_bonds(s, lig, inter, last, held, wide_by):
    """(yaw, pitch) from the last picture to one in which the bonds that have formed are free of their neighbours and a base shows its face; a short way counts for something."""
    if not (new := _new_bonds(s, inter)):
        return 0.0, 0.0
    x, sticks = s.motion.at(last.moment), _sticks(s, lig, inter)
    ways, cams = _ways(last, held, wide_by, True)
    seen = []
    for bond in new:
        i, j = bond.ligand_atoms[0], bond.target_atoms[0]
        eyes = np.array([c.center + c.distance * c.rotation[2] for c in cams])  # at the side of the picture that is another direction
        toward = lambda p: (eyes - p) / np.linalg.norm(eyes - p, axis=1)[:, None]
        d = toward(x[j])
        half = x[i] + np.outer(np.linspace(0.5, 1, 6), x[j] - x[i])  # at the atom itself all its bonds meet
        beside = [q for p in s.bonds for q, o in (p, p[::-1]) if o == i and q != j]
        gap = np.full(len(d), APART)
        if beside:  # their sticks can cross it although their atoms do not
            v = (half[:, None] - np.vstack([x[i] + np.outer(np.linspace(0, 1, 9), x[q] - x[i]) for q in beside])).reshape(-1, 3)
            gap = np.sqrt(np.maximum((v ** 2).sum(1)[:, None] - (v @ d.T) ** 2, 0)).min(0)
        _, (a, b, thin, _) = _around(s, x, (i, j), sticks)
        points = np.minimum(gap, APART) / APART * bond_seen([(a, b, thin, x[:0])], d)
        for r in _bonded(s, lig, [bond]):
            if len(flat := x[base := _base(s, r)]) > 3 and s.kind[base[0]] == "nucleic":
                points = points + 0.4 * np.minimum(np.abs(toward(flat.mean(0)) @ np.linalg.svd(flat - flat.mean(0))[2][2]), FACE) / FACE
        seen.append(points)
    return tuple(map(float, ways[int(np.argmax(np.min(seen, 0) - 0.3 * np.hypot(*ways.T) / LOOK[1]))]))


def _closing(last, speed, held, wide_by, look, close=False):
    """The frames after the last one: the turn comes to rest, and the ligand makes room for the words. speed: degrees per frame; look: (yaw, pitch) to turn besides"""
    n = CLOSING * FPS
    u = ease(np.arange(1, n + 1) / (SETTLE * FPS))
    words = np.maximum(ease(np.arange(1, n + 1) / (SETTLE * FPS) - 0.35), 1e-6)  # when there is room
    angle, v = speed * np.cumsum(1 - u), ease(np.arange(1, n + 1) / (LOOK[0] * FPS))
    cams = [turned(last.camera, angle[k] + v[k] * look[0], v[k] * look[1]) for k in range(n)]
    return [replace(last, index=last.index + k + 1, flow=last.flow + (k + 1) * FLOW / FPS, closing=float(words[k]),
                    camera=Camera(c.rotation, c.center + u[k] * (to.center - c.center), float(c.distance * (to.distance / c.distance) ** u[k])))
            for k, (c, to) in enumerate(zip(cams, _beside_words(cams, held, wide_by, close)))]


def _corner(s, lig, inter, cams, moment, wide_by):
    """The corner of the picture with the least of the ligand and of what it is bonded to; the same for the whole film."""
    atoms = sorted(set(lig.atoms) | {i for r in _bonded(s, lig, inter) for i in _base(s, r)})
    x, y = np.vstack([c.to_screen(s.motion.at(m)[atoms])[:, :2] for c, m in zip(cams[::5], moment[::5])]).T
    u = text_unit((wide_by, 1))
    w, h = wide_by - (2 * SIZE[0] + 0.09) * u, 1 - (2 * SIZE[1] + 0.09) * u
    return min(range(4), key=lambda k: ((x > w if k % 2 else x < -w) & (y > h if k > 1 else y < -h)).sum())


def _closer(s, lig, inter, moment, turn, close, wide_by):
    """(per frame how much of the way to a changing bond the camera has gone, where that is, distance from there)"""
    n, changes = len(moment), _changes(s, inter)
    out = np.zeros(n)
    if not changes:
        return out, np.zeros((n, 3)), np.full(n, np.inf)
    come, before, after, go = (x * FPS for x in CLOSER)
    stays = []
    for f, k in sorted((int(np.searchsorted(moment, c + 0.5)), k) for k, c in changes):
        if stays and f - before - go - come < stays[-1][1]:  # changes that follow each other quickly are one visit
            stays[-1][1] = f + after
            stays[-1][2].append(inter[k])
        else:
            stays.append([f - before, f + after, [inter[k]]])
    t, middle, near = np.arange(n), np.zeros((n, 3)), np.full(n, NEAREST)
    for first, last, bonds in stays:
        there = ease((t - first + come) / come) * (1 - ease((t - last) / go))
        atoms = sorted({i for b in bonds for i in b.ligand_atoms + b.target_atoms} | {i for r in _bonded(s, lig, bonds) for i in _base(s, r)})
        x = [s.motion.at(m)[atoms] for m in moment]
        way = smooth(np.array([(y.min(0) + y.max(0)) / 2 for y in x]), 1.5 * FPS)
        need = [holding([turned(close, turn[k])], x[k], 0.75, way[k], wide_by)[1] for k in np.flatnonzero(there > 0.5)[::5]]
        middle[there > 0], near[there > 0] = way[there > 0], max([NEAREST, *need])
        out = np.maximum(out, there)
    return out, middle, near


def _turn(n, span, extra):
    """Degrees around the ligand per frame, 0 at the start of the orbit. One movement in one direction."""
    speed = np.zeros(n)
    a, b = span["approach"]
    speed[:a] = DRIFT / FPS
    u = (np.arange(a, b) + 0.5 - a) / (b - a)
    speed[a:b] = DRIFT / FPS + extra * 30 * u ** 2 * (1 - u) ** 2 / (b - a)  # derivative of ease()
    i, o, h = span["interactions"], span["orbit"], span["hold"]
    speed[i[0]:i[1]] = BEFORE / (i[1] - i[0])
    speed[o[0]:o[1]] = AFTER / (o[1] - o[0])
    speed[h[0]:h[1]] = 0
    m = max(3, n // 24)  # round off the changes of speed
    w = np.hanning(2 * m + 3)[1:-1]
    speed = np.convolve(np.pad(speed, m, mode="edge"), w / w.sum(), "valid")
    angle = np.concatenate([[0], np.cumsum(speed[:-1])])
    return angle - angle[o[0]]


def _moments(s, n, inter):
    """Where in the trajectory each frame is: still until the ligand is near, then all of it, slower where a bond forms or breaks."""
    if not s.motion:
        return [None] * n
    span = spans(n)
    a, b = span["interactions"][0], span["orbit"][1] - 1
    k = np.arange(len(s.motion.xyz))
    pause = np.zeros(len(k))
    for _, change in _changes(s, inter):
        pause = np.maximum(pause, np.exp(-((k - change - 0.5) / SLOW[1]) ** 2))
    used = np.concatenate([[0], np.cumsum(1 + SLOW[0] * (pause[1:] + pause[:-1]) / 2)])  # film time up to each sample
    return [float(x) for x in np.interp(np.clip((np.arange(n) - a) / (b - a), 0, 1) * used[-1], used, k)]


def _surface(look, n):
    """Opacity per frame; clearer in the close-up, because the contacts are behind it."""
    a, b = spans(n)["approach"]
    return PROTEIN_LOOKS[look][4] * (1 - 0.35 * ease((np.arange(n) - a) / (b - a)))


def with_look(film, look):
    """The same film with another look of the protein, at once."""
    n = story(film)
    surface = np.pad(_surface(look, n), (0, len(film) - n), mode="edge")
    return [replace(f, opacity=f.opacity | dict(surface=float(a))) for f, a in zip(film, surface)]


def _partners(s, inter, shown, picked=()):
    return frozenset((str(s.chain[i]), str(s.resid[i])) for k in shown for i in inter[k].target_atoms) | {tuple(r.split(":", 1)) for r in picked}


def with_contacts(film, s, inter, shown, picked=()):
    """The same film with other contacts, at once: planning it anew takes seconds."""
    late, partners = spans(story(film))["orbit"][0], _partners(s, inter, shown, picked)
    if s.motion:  # there when they are there in the trajectory
        a, b = spans(story(film))["approach"]
        come = ease((np.arange(len(film)) - (a + 0.65 * (b - a))) / (0.35 * (b - a)))
        return [replace(f, partners=partners, interactions={k: v for k in shown if (v := (1.0 if inter[k].kind in REAL else float(c)) * s.motion.seen(k, f.moment)) > 0}) for f, c in zip(film, come)]
    return [replace(f, partners=partners, interactions={k: v for k in shown if (v := 1.0 if f.index >= late else f.interactions.get(k, 0))}) for f in film]


def _contacts(kinds, numbers, span, t):
    """{interaction: opacity per frame}; real bonds from the start, then one kind after another, each interaction a little after the one before."""
    order = [k for k in KINDS if k in kinds and k not in REAL]
    out = {j: np.ones(len(t)) for j, k in zip(numbers, kinds) if k in REAL}
    if not order:
        return out
    room = (span[1] - span[0] - FADE) / len(order)
    for g, kind in enumerate(order):
        mine = [j for j, k in zip(numbers, kinds) if k == kind]
        step = min(9.0, max(0.0, (room - FADE) / len(mine)))
        for m, j in enumerate(mine):
            first = span[0] + round(g * room + m * step)
            out[j] = np.clip((t - first) / FADE, 0, 1)
    return out
