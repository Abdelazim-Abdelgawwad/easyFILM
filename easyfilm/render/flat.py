"""Lay a molecule flat. Every ring is regular, chelate rings too; chains go at 120 degrees; no bond runs over another.
The metal and all its ligands are laid out together, as springs that relax from the 3D structure into the plane."""
import ctypes
import multiprocessing
import os
import signal
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from itertools import combinations

import networkx as nx
import numpy as np
from scipy.optimize import minimize

from ..model.skeleton import MIDDLE

BOND, METAL_BOND, AXIAL_BOND, FACE_BOND = 1.5, 2.2, 5.2, 2.6
WIDEST_METAL = 3.2
STARTS, KEPT = 48, 8  # attempts from different sides; those that are finished
RING, STIFF, ANGLE, LOOSE = 50, 10, 2, 0.5  # strength of the springs


@dataclass
class Flat:
    xy: np.ndarray
    axial: set  # bonds (metal, atom) that leave a large ring above or below it, and are drawn over it


def polygon(sides):
    """Corners on one circle, with these sides."""
    s = np.array(sides, float)
    around = lambda r: (2 * np.arcsin(np.clip(s / 2 / r, 0, 1))).sum() - 2 * np.pi
    low, high = s.max() / 2 + 1e-9, s.sum()
    for _ in range(60):
        r = (low + high) / 2
        low, high = (r, high) if around(r) > 0 else (low, r)
    t = np.r_[0, np.cumsum(2 * np.arcsin(np.clip(s / 2 / low, 0, 1)))[:-1]]
    return low * np.c_[np.cos(t), np.sin(t)]


def _corner(p, k):
    u, v = p[k - 1] - p[k], p[(k + 1) % len(p)] - p[k]
    return float(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v)))


def crossing(a, b, c, d):
    """Does the line from a to b cross the one from c to d? Points, or arrays of points."""
    side = lambda u, v, w: (v[..., 0] - u[..., 0]) * (w[..., 1] - u[..., 1]) - (v[..., 1] - u[..., 1]) * (w[..., 0] - u[..., 0])
    return (side(a, b, c) * side(a, b, d) < 0) & (side(c, d, a) * side(c, d, b) < 0)


class _Springs:
    def __init__(self, k):
        self.k, self.n, self.rest = k, len(k.element), {}
        self.metals = [i for i in range(self.n) if k.metal(i)]
        self._lengths()
        self._rings()
        self._chains()
        self._apart()

    # ---------- how long, how wide ----------
    def _lengths(self):
        k, self.axial, lengths = self.k, set(), {}
        for m in self.metals:
            chelates = [r for r in k.rings if m in r]
            opening = lambda length: sum(_corner(polygon([length] + [BOND] * (len(r) - 2) + [length]), 0) for r in chelates)
            beside = lambda r: (r[r.index(m) - 1], r[(r.index(m) + 1) % len(r)])
            around = {i for c in nx.cycle_basis(nx.Graph([beside(r) for r in chelates])) for i in c}
            if around:  # a macrocycle: its chelate rings together go once round the metal
                chelates = [r for r in chelates if around.issuperset(beside(r))]
                snug = min(np.arange(BOND, 3, 0.02), key=lambda x: abs(opening(x) - 2 * np.pi))
                self.axial |= {(m, i) for i in k.near[m] - around if k.element[i] != MIDDLE}
                lengths |= {(m, i): snug for i in around}
                continue
            length = self._room(m)
            space = np.radians(360 - 25 * max(len(k.near[m]) - len(chelates), 0))
            while opening(length) > space and length < WIDEST_METAL:
                length += 0.1
            lengths |= {(m, i): length for i in k.near[m]}
        self.length = {}
        for a, b in k.bonds:
            here = {(a, b), (b, a)}
            if here & self.axial:
                value = AXIAL_BOND
            elif MIDDLE in (k.element[a], k.element[b]):
                value = FACE_BOND
            else:
                value = next((lengths[x] for x in here if x in lengths), BOND)
            self.length[a, b] = self.length[b, a] = value

    def _room(self, m):
        """Several ligands whose donors have an atom on both sides, such as bipyridine, need longer bonds."""
        g = nx.Graph([b for b in self.k.bonds if not set(b) & set(self.metals)])
        broad = [sum(m in self.k.near[i] and len(self.k.near[i]) > 2 for i in part) > 1 for part in nx.connected_components(g)]
        return {0: METAL_BOND, 1: METAL_BOND, 2: 2.5}.get(sum(broad), 3.0)

    def _put(self, a, b, d, strength):
        self.rest.setdefault((min(a, b), max(a, b)), (d, strength))

    def _rings(self):
        k, self.inside = self.k, defaultdict(list)  # atom: [(its two neighbours in a ring, angle there)]
        for r in k.rings:
            sides = [(r[i], r[(i + 1) % len(r)]) for i in range(len(r))]
            if any(b in self.axial or b[::-1] in self.axial for b in sides):
                continue
            p = polygon([self.length[b] for b in sides])
            for i, j in combinations(range(len(r)), 2):
                self._put(r[i], r[j], np.linalg.norm(p[i] - p[j]), RING)
            for i in range(len(r)):
                self.inside[r[i]].append(((r[i - 1], r[(i + 1) % len(r)]), _corner(p, i)))
        for middle, r in k.faces.items():
            p = polygon([BOND] * len(r))
            for i, j in combinations(range(len(r)), 2):
                self._put(r[i], r[j], np.linalg.norm(p[i] - p[j]), RING)
            for i in r:
                self._put(middle, i, np.linalg.norm(p[0]), STIFF)

    def _chains(self):
        k = self.k
        for a, b in k.bonds:
            self._put(a, b, self.length[a, b], LOOSE if {(a, b), (b, a)} & self.axial else STIFF)

        def angle(a, c, b, t, strength):
            u, v = self.length[a, c], self.length[c, b]
            self._put(a, b, np.sqrt(u * u + v * v - 2 * u * v * np.cos(t)), strength)
        in_face = {i for r in k.faces.values() for i in r}
        for c in range(self.n):
            near, rings = sorted(k.near[c]), self.inside[c]
            if c in self.metals or c in in_face or k.element[c] == MIDDLE:
                continue
            if len(near) == 2 and not rings:
                u, v = k.xyz[near[0]] - k.xyz[c], k.xyz[near[1]] - k.xyz[c]
                straight = u @ v / np.linalg.norm(u) / np.linalg.norm(v) < -0.9
                angle(near[0], c, near[1], np.pi if straight else 2 * np.pi / 3, 2 * ANGLE if straight else ANGLE)
            elif len(near) == 3 and not rings:
                for a, b in combinations(near, 2):
                    angle(a, c, b, 2 * np.pi / 3, ANGLE)
            elif len(near) == 3 and len(rings) == 1:
                (ends, inner), = rings
                out = next(i for i in near if i not in ends)
                for i in ends:
                    angle(i, c, out, np.pi - inner / 2, 1.5 * ANGLE)

    def _apart(self):
        """What is not joined by a spring keeps a distance."""
        k, n = self.k, self.n
        self.ends = np.array(list(self.rest))
        self.goal, self.strength = np.array(list(self.rest.values())).T
        pairs = [(a, b) for a, b in combinations(range(n), 2) if (a, b) not in self.rest and MIDDLE not in (k.element[a], k.element[b])]
        self.free = np.array(pairs, int).reshape(-1, 2)
        steps = dict(nx.all_pairs_shortest_path_length(nx.Graph(k.bonds + [(m, i) for m, r in k.faces.items() for i in r]), 8))
        self.reach = np.array([1.25 * steps[a].get(b, 8) for a, b in pairs])  # unfolds chains

        def room(a, b):
            if a in self.metals or b in self.metals:
                return 3.1
            if shared := k.near[a] & k.near[b]:
                return 2.4 if shared & set(self.metals) else 2.1
            return 2.9
        self.room = np.array([room(a, b) for a, b in pairs])

    def energy(self, v, dim, flatten, apart, unfold):
        p, g = v.reshape(self.n, dim), np.zeros((self.n, dim))

        def add(pairs, pull):
            for q in range(dim):
                g[:, q] += np.bincount(pairs[:, 0], pull[:, q], self.n) - np.bincount(pairs[:, 1], pull[:, q], self.n)
        d = p[self.ends[:, 0]] - p[self.ends[:, 1]]
        r = np.sqrt((d * d).sum(1) + 1e-9)
        off = r - self.goal
        total = (self.strength * off * off).sum()
        add(self.ends, (2 * self.strength * off / r)[:, None] * d)
        d = p[self.free[:, 0]] - p[self.free[:, 1]]
        r = np.sqrt((d * d).sum(1) + 1e-9)
        for wanted, strength in ((self.room, apart), (self.reach, unfold)):
            lack = np.clip(wanted - r, 0, None)
            total += strength * (lack * lack).sum()
            add(self.free, (-2 * strength * lack / r)[:, None] * d)
        if dim == 3:
            total += flatten * (p[:, 2] ** 2).sum()
            g[:, 2] += 2 * flatten * p[:, 2]
        return total, g.ravel()

    def relax(self, p, flatten, apart, unfold, steps):
        return minimize(self.energy, p.ravel(), (p.shape[1], flatten, apart, unfold), "L-BFGS-B", True, options=dict(maxiter=steps)).x.reshape(p.shape)


class _Judge:
    """How good a flat drawing is; lower is better."""
    def __init__(self, springs):
        k, self.springs = springs.k, springs
        plain = [b for b in k.bonds if MIDDLE not in (k.element[b[0]], k.element[b[1]])]
        pairs = [a + b for a, b in combinations(plain, 2) if not set(a) & set(b)]
        self.pairs = np.array(pairs, int).reshape(-1, 4)
        over = lambda b: b in springs.axial or b[::-1] in springs.axial
        self.meant = np.array([over(tuple(x[:2])) or over(tuple(x[2:])) for x in pairs], bool)
        self.on = np.array([(i, *b) for i in range(springs.n) if k.element[i] != MIDDLE for b in plain if i not in b], int).reshape(-1, 3)

    def crossings(self, p):
        """(all, of bonds that are not meant to)"""
        hit = crossing(*(p[self.pairs[:, j]] for j in range(4)))
        return hit.sum(), hit & ~self.meant

    def __call__(self, p):
        every, wrong = self.crossings(p)
        a, u, v = (p[self.on[:, j]] for j in range(3))
        e = v - u
        t = np.clip(((a - u) * e).sum(1) / ((e * e).sum(1) + 1e-9), 0, 1)
        touching = np.clip(0.9 - np.linalg.norm(a - u - t[:, None] * e, axis=1), 0, None).sum()  # an atom on a foreign bond
        return 40 * wrong.sum() + 6 * (every - wrong.sum()) + 25 * touching + self.springs.energy(p.ravel(), 2, 0, 2, 0)[0]


def _branches(k):
    """[(atom, next atom, all atoms behind it)] that can be turned as a whole."""
    g = nx.Graph(k.bonds + [(m, i) for m, r in k.faces.items() for i in r])
    out = []
    for p, q in list(nx.bridges(g)):
        g.remove_edge(p, q)
        side = nx.node_connected_component(g, q)
        g.add_edge(p, q)
        if len(side) > len(g) / 2:
            side, p, q = set(g) - side, q, p
        if len(side) > 1:
            out.append((p, q, np.array(sorted(side))))
    return out


def _turned(p, branches):
    for a, b, side in branches:
        e = (p[b] - p[a]) / (np.linalg.norm(p[b] - p[a]) + 1e-9)
        z = p[side] - p[a]
        over = [2 * np.outer(z @ e, e) - z]
        around = [z @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) for t in np.radians([-120, -60, 60, 120])]
        for new in over + around:
            q = p.copy()
            q[side] = new + p[a]
            yield q


def _untangle(p, springs, judge, branches):
    best = judge(p)
    for _ in range(3):
        before = best
        for _ in range(4):
            start = best
            for a in range(len(branches)):
                for q in _turned(p, branches[a:a + 1]):
                    if (v := judge(q)) < best - 0.3:
                        p, best = q, v
            if best > start - 0.5:
                break
        for pair in judge.pairs[judge.crossings(p)[1]]:  # let two atoms change places
            for a in pair[:2]:
                for b in pair[2:]:
                    q = p.copy()
                    q[[a, b]] = p[[b, a]]
                    q = springs.relax(q, 0, 2, 0.001, 300)
                    if (v := judge(q)) < best - 0.3:
                        p, best = q, v
        q = springs.relax(p, 0, 2, 0.001, 300)
        if (v := judge(q)) < best - 0.3:
            p, best = q, v
        if best > before - 0.3:
            break
    return best, p


def _straightened(p, bonds):
    """Longest side across, and most bonds along multiples of 30 degrees."""
    p = p - p.mean(0)
    p = p @ np.linalg.svd(p, full_matrices=False)[2].T
    e = np.array([p[b] - p[a] for a, b in bonds]) if bonds else np.zeros((0, 2))
    angles = np.arctan2(e[:, 1], e[:, 0])
    t = max(np.radians(np.arange(-15, 15.1, 0.5)), key=lambda t: np.cos(12 * (angles + t)).sum())
    return p @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])


def _attempt(springs, judge, start):
    number, p = start
    for flatten, apart, unfold, steps in ((0, 0.3, 0.02, 150), (0.02, 0.3, 0.02, 100), (0.2, 0.5, 0.02, 100), (2, 1, 0.01, 100)):
        p = springs.relax(p, flatten, apart, unfold, steps)
    p = springs.relax(p[:, :2], 0, 2, 0.004, 250)
    return judge(p), number, p


def _end_with_parent():
    signal.signal(signal.SIGTERM, signal.SIG_DFL)  # the command line catches it, and a copy of that would keep the helper alive
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # as in worker.py: a cancelled drawing leaves nothing running


def lay_flat(k):
    """k: a Skeleton. The same molecule always gives the same drawing, on any number of processors."""
    if len(k.element) == 1:
        return Flat(np.zeros((1, 2)), set())
    springs = _Springs(k)
    judge, branches = _Judge(springs), _branches(k)
    rng, starts = np.random.default_rng(0), []
    middle = k.xyz - k.xyz.mean(0)
    for attempt in range(STARTS):
        turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        p = middle @ turn * 1.1 if attempt % 3 else rng.normal(size=middle.shape) * np.sqrt(len(middle)) * 0.9
        starts.append((attempt, p + rng.normal(size=p.shape) * 0.15))
    with multiprocessing.get_context("fork").Pool(min(STARTS, len(os.sched_getaffinity(0))), _end_with_parent) as pool:
        found = sorted(pool.imap_unordered(partial(_attempt, springs, judge), starts), key=lambda x: x[:2])
        _, p = min(pool.imap(partial(_untangle, springs=springs, judge=judge, branches=branches), [p for *_, p in found[:KEPT]]), key=lambda x: x[0])
    return Flat(_straightened(p, [b for b in k.bonds if not {b, b[::-1]} & springs.axial]), springs.axial)
