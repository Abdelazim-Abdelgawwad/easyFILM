"""Where to look from. Pure geometry, repeatable."""
import numpy as np

from .scene import TAN, Camera

WIDE = 16 / 9     # width of the film for a height of 1
BLOCK = 1.5      # A, an atom this close to the line of sight hides what is behind it
STICK = 0.7      # A, the same for an atom drawn as a thin stick
GHOST_WIDTH = 3.0  # A, wider than BLOCK because a ribbon is wider than its atoms
MIN_DISTANCE = 32.0
OVERLAP = 0.7      # A on the screen; atoms closer than this cannot be told apart
SIDE = 0.77        # sine of the angle to the axis of a helix from which it counts as seen from the side
BEFORE, AFTER = 15.0, 35.0  # degrees turned while the contacts appear, and after that


def directions(n):
    """n even directions on the sphere."""
    k = np.arange(n) + 0.5
    z, a = 1 - 2 * k / n, np.pi * (1 + 5 ** 0.5) * k
    r = np.sqrt(1 - z * z)
    return np.column_stack([r * np.cos(a), r * np.sin(a), z])


def _heavy(s):
    return ~np.isin(s.element, ["H", "D"])


def _target(s, lig):
    keep = np.isin(s.kind, ["protein", "nucleic", "lipid"]) & _heavy(s)
    keep[list(lig.atoms)] = False
    return np.flatnonzero(keep)


def _ligand(s, lig):
    atoms = np.array(lig.atoms)
    return atoms[_heavy(s)[atoms]]


def long_axis(s):
    """The direction of a DNA or RNA helix that is there without protein; None for everything else."""
    x = s.xyz[(s.kind == "nucleic") & _heavy(s)]
    if len(x) < 100 or (s.kind == "protein").any():
        return None
    _, size, axes = np.linalg.svd(x - x.mean(0), full_matrices=False)
    return axes[0] if size[0] > 1.5 * size[1] else None


def from_the_side(axis, direction):
    """1 if a helix is seen from its side, 0 from its end. A little tilt is wanted: bases seen exactly from the side are lines."""
    return np.minimum(np.sqrt(np.clip(1 - (np.atleast_2d(direction) @ axis) ** 2, 0, 1)), SIDE) / SIDE


def _middles(s, inter):
    """Middle and far end of every interaction."""
    if not inter:
        return np.zeros((0, 3))
    ends = np.array([[s.xyz[list(t)].mean(0) for t in (x.ligand_atoms, x.target_atoms)] for x in inter])
    return np.vstack([ends.mean(1), ends[:, 1]])


def score_view(s, lig, inter, direction):
    """Higher is better; `direction` (one or many) points from the ligand to the viewer.
    1.0 x ligand not hidden + 0.4 x contacts not hidden + 0.7 x contacts not behind the ligand + 1.2 x ligand open, not edge-on (0.4 x if rings stack: that is seen from the side)
    + 0.3 x ligand spread on screen + 0.3 x the same with contacts
    - 0.5 x a crowded foreground, + 8 x DNA alone seen from the side."""
    d = np.atleast_2d(np.asarray(direction, np.float32))
    atoms, target = s.xyz[_ligand(s, lig)], s.xyz[_target(s, lig)].astype(np.float32)
    center = atoms.mean(0)

    lines = [(s.xyz[list(x.ligand_atoms)].mean(0) + s.xyz[list(x.target_atoms)].mean(0)) / 2 for x in inter]

    def beside_ligand():
        """Share of the contacts that the ligand itself does not cover."""
        if not lines:
            return np.ones(len(d))
        seen = np.zeros(len(d))
        weight = [0.3 if x.kind == "hydrophobic" else 1.0 for x in inter]
        for x, p, w in zip(inter, lines, weight):
            v = np.delete(atoms, [k for k, a in enumerate(_ligand(s, lig)) if a in x.ligand_atoms], 0) - p
            along = v @ d.T
            seen += w * ~((along > 1.0) & ((v ** 2).sum(1)[:, None] - along ** 2 < BLOCK ** 2)).any(0)
        return seen / sum(weight)

    def free(points):
        if not len(points):
            return np.ones(len(d))
        seen = np.zeros(len(d))
        for p in points.astype(np.float32):
            v = target - p
            along = v @ d.T
            seen += ~((along > 1.0) & ((v ** 2).sum(1)[:, None] - along ** 2 < BLOCK ** 2)).any(0)
        return seen / len(points)

    def spread(points):
        """How open the points lie on the screen: second extent, relative to the best possible."""
        p = points - center
        best = np.linalg.svd(p, compute_uv=False)[1] if len(p) > 1 else 0.0
        if best < 0.1:  # one atom, or all in a line: every direction shows them equally well
            return np.ones(len(d))
        return np.array([np.linalg.svd(p - np.outer(p @ k, k), compute_uv=False)[1] for k in d.astype(float)]) / best

    flat = 0.4 if any(x.kind == "pi_stack" for x in inter) else 1.2
    v = target - center.astype(np.float32)
    along = v @ d.T
    front = ((along > 8) & ((v ** 2).sum(1)[:, None] - along ** 2 < 14 ** 2)).sum(0)
    score = (free(atoms) + 0.4 * free(np.array(lines)) + 0.7 * beside_ligand() + flat * openness(atoms, d)
             + 0.3 * spread(atoms) + 0.3 * spread(np.vstack([atoms, _middles(s, inter)]))
             - 0.5 * np.minimum(1, front / 250))
    if (axis := long_axis(s)) is not None:
        score = score + 8.0 * from_the_side(axis, d)
    return score if np.ndim(direction) > 1 else float(score[0])


def openness(points, direction):
    """Share of the atoms that no other atom of the ligand covers on the screen, relative to the best direction.
    A flat ligand seen edge-on is a line in which nothing can be told apart."""
    i, j = np.triu_indices(len(points), 1)
    v = points[i] - points[j]

    def clear(d):
        close = (v ** 2).sum(1)[:, None] - (v @ d.T) ** 2 < OVERLAP ** 2
        hit = np.zeros((len(points), len(d)), bool)
        np.logical_or.at(hit, i, close)
        np.logical_or.at(hit, j, close)
        return 1 - hit.mean(0)
    if not len(i):
        return np.ones(len(direction))
    return clear(np.asarray(direction, float)) / max(clear(directions(200)).max(), 0.05)


def _path(cam, side, turn):
    """Directions to the viewer during the close-up, turning to one side (1 or -1)."""
    return np.array([turned(cam, side * a).rotation[2] for a in np.linspace(-turn[0], turn[1], 5)])


def _path_score(score, cam, side, turn):
    """The whole turn counts, and its worst moment as much as all the rest."""
    v = score(_path(cam, side, turn))
    return (v.mean() + v.min()) / 2


def better_side(score, cam, turn=(BEFORE, AFTER)):
    """1 or -1. If both are as good, as with a swing as long before as after, the one that ends better: else the last digit decides, and that depends on the number of threads."""
    right, left = (_path_score(score, cam, side, turn) for side in (1, -1))
    if abs(right - left) < 1e-3:
        right, left = (float(score(_path(cam, side, turn)[-1:])[0]) for side in (1, -1))
    return 1 if right > left - 1e-3 else -1


def _frame(s, lig, inter, d, axis=None, aspect=WIDE):
    """Camera looking along -d with the helix, or else the widest extent of ligand and contacts, along the longer side of the film."""
    points = np.vstack([s.xyz[_ligand(s, lig)], _middles(s, inter)])
    flat = points - points.mean(0)
    flat = flat - np.outer(flat @ d, d)
    x = np.linalg.svd(flat, full_matrices=False)[2][0]
    if axis is not None and abs(axis @ d) < 0.95:
        x = axis
    elif np.linalg.norm(flat) < 0.1:  # a single atom
        x = np.eye(3)[np.abs(d).argmin()]
    x = x - d * (x @ d)
    x /= np.linalg.norm(x)
    x = x if x[np.abs(x).argmax()] > 0 else -x  # svd leaves the sign open
    rot = np.array([x, np.cross(d, x), d] if aspect >= 1 else [np.cross(x, d), x, d])
    p = points @ rot.T
    low, high = p.min(0), p.max(0)
    half = np.maximum((high - low) / 2, 1.0)
    distance = max(MIN_DISTANCE, half[0] / aspect / 0.62 / TAN + half[2], half[1] / 0.62 / TAN + half[2])
    return Camera(rot, ((low + high) / 2) @ rot, float(distance))


def clear(points, others, directions, width=BLOCK):
    """Share of the points with none of the `others` before them, for each direction to the viewer."""
    seen = np.zeros(len(directions))
    for p in points:
        v = others - p
        along = v @ directions.T
        seen += ~((along > 0.5) & ((v ** 2).sum(1)[:, None] - along ** 2 < width ** 2)).any(0)
    return seen / len(points)


def bond_seen(bonds, direction):
    """How well these bonds are seen, 0 to 1: from the side, with nothing before them.
    The worst seen counts as much as all together.
    bonds: [(end, end, other atoms drawn as sticks, all the rest: that turns to glass and hides only half)]"""
    d = np.atleast_2d(direction)
    out = []
    for a, b, sticks, rest in bonds:
        long = np.linalg.norm(b - a)
        side = np.sqrt(np.clip(1 - ((b - a) / long @ d.T) ** 2, 0, 1))
        on = np.array([a, (a + b) / 2, b])
        out.append(side * clear(on, sticks, d, STICK) * (0.5 + 0.5 * clear(on, rest, d)))
    return (np.mean(out, 0) + np.min(out, 0)) / 2


def best_views(s, lig, inter, n=5, score=None, turn=(BEFORE, AFTER), aspect=WIDE):
    """Best first, at least 30 degrees apart. Judged by the whole turn that starts there, not by one picture."""
    d = directions(500)
    axis = long_axis(s)
    points = (score or (lambda v: score_view(s, lig, inter, v)))(d)
    nearest = lambda v: points[(v @ d.T).argmax(1)]
    cams = [_frame(s, lig, inter, k, axis, aspect) for k in d]
    whole = np.array([max(_path_score(nearest, c, 1, turn), _path_score(nearest, c, -1, turn)) for c in cams])
    found = []
    for k in np.argsort(-whole, kind="stable"):
        if all(d[k] @ d[j] < np.cos(np.radians(30)) for j in found):
            found.append(k)
            if len(found) == n:
                break
    return [cams[k] for k in found]


def holding(cams, points, fill=0.8, center=None, aspect=WIDE):
    """(centre, distance) with which all `points` stay in the frame for the rotations of these cameras;
    None if they already do and no `center` is asked for."""
    if center is None and all((np.abs(p[:, 0]) < aspect * 0.9).all() and (np.abs(p[:, 1]) < 0.9).all() and (p[:, 2] < c.distance / 3).all()
           for c in cams for p in [c.to_screen(points)]):
        return None
    if center is None:
        center = (points.min(0) + points.max(0)) / 2
    p = np.array([(points - center) @ c.rotation.T for c in cams])
    return center, float((np.maximum(np.abs(p[..., 0]) / aspect, np.abs(p[..., 1])) / fill / TAN + p[..., 2]).max())


def turned(cam, yaw, pitch=0.0):
    """The camera moved around its centre: yaw about the vertical of the screen, then pitch, in degrees."""
    a, b = np.radians([yaw, pitch])
    ry = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return Camera(rx @ ry @ cam.rotation, cam.center, cam.distance)


def overview(s, lig, toward, max_roll=90.0, aspect=WIDE):
    """Seen from the same side as `toward`, rolled (at most this many degrees) so that the system lies along the longer side of the film,
    and all of it in the frame."""
    atoms = np.concatenate([_target(s, lig), _ligand(s, lig)])
    flat = (s.xyz[atoms] - s.xyz[atoms].mean(0)) @ toward.rotation[:2].T
    x = np.linalg.svd(flat, full_matrices=False)[2][0]
    x = x if x[0] > 0 else -x
    if aspect < 1:
        x = np.array([x[1], -x[0]]) * (1 if x[1] > 0 else -1)
    roll = np.clip(np.arctan2(x[1], x[0]), -np.radians(max_roll), np.radians(max_roll))
    c, r = np.cos(roll), np.sin(roll)
    rot = np.array([[c, r, 0], [-r, c, 0], [0, 0, 1]]) @ toward.rotation
    p = s.xyz[atoms] @ rot.T
    center = (p.min(0) + p.max(0)) / 2
    p = p - center
    distance = max((np.abs(p[:, 0]) / aspect / 0.94 / TAN + p[:, 2]).max(), (np.abs(p[:, 1]) / 0.94 / TAN + p[:, 2]).max())
    return Camera(rot, center @ rot, float(max(distance, MIN_DISTANCE)))


def blockers(s, lig, inter, cams, points=None):
    """(chain, resid) of the target residues that hide the ligand or a contact (or these points) from any of these cameras."""
    target = _target(s, lig)
    if points is None:
        points = np.vstack([s.xyz[_ligand(s, lig)], _middles(s, inter)[:len(inter)]])
    hit = np.zeros(len(target), bool)
    for cam in cams:
        eye = cam.center + cam.distance * cam.rotation[2]
        for p in points:
            line = eye - p
            length = np.linalg.norm(line)
            v = s.xyz[target] - p
            along = v @ (line / length)
            hit |= (along > 1.5) & (along < length) & ((v ** 2).sum(1) - along ** 2 < GHOST_WIDTH ** 2)
    order = list(dict.fromkeys(zip(s.chain[target], s.resid[target])))
    marked = set(zip(s.chain[target[hit]], s.resid[target[hit]]))
    # close gaps of up to three residues, so that a helix does not turn into stripes
    flags = [r in marked for r in order]
    last = None
    for k, (r, on) in enumerate(zip(order, flags)):
        if on:
            if last is not None and 1 < k - last <= 4 and order[last][0] == r[0]:
                marked.update(order[last:k])
            last = k
    return {(str(c), str(r)) for c, r in marked}
