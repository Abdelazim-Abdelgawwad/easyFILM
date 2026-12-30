"""The ligand as chemists draw it: heavy atoms, rings, and which bonds are double. Metal complexes too."""
from collections import defaultdict
from itertools import combinations

import gemmi
import networkx as nx
import numpy as np

LARGE = 9         # atoms; a ring of this size or more is not drawn as a regular one
MIDDLE = "*"      # "element" of the middle of a ring that a metal holds by its face
STRAIGHT = 160.0  # degrees


class Skeleton:
    def __init__(self, element, xyz, bonds, hydrogens, has_h, index=None):
        """hydrogens: {atom: how many}; has_h: the file has them at all; index: {atom of the structure: atom here}"""
        self.element, self.xyz, self.hydrogens, self.has_h, self.index = element, xyz, hydrogens, has_h, index or {}
        self.bonds = sorted(tuple(sorted(b)) for b in bonds)
        self.faces = {}  # {middle: its ring}
        self._join()
        self._find_faces()
        self._join()
        cycles = nx.minimum_cycle_basis(nx.Graph(self.bonds))
        self.rings = [r for r in map(self.ordered, cycles) if len(r) < LARGE]
        self.charged = {}  # {atom: "+" or "\u2212"}, where it follows from the drawing

    def metal(self, i):
        return self.element[i] != MIDDLE and gemmi.Element(self.element[i]).is_metal

    def _join(self):
        self.near = defaultdict(set)
        for a, b in self.bonds:
            self.near[a].add(b)
            self.near[b].add(a)

    def ordered(self, ring):
        """Its atoms one after the other."""
        ring = set(ring)
        out = [min(ring)]
        while len(out) < len(ring):
            out.append(next(j for j in sorted(self.near[out[-1]] & ring) if j not in out))
        return out

    def _find_faces(self):
        """A ring held by its face gets one bond, to its middle, instead of one to each atom."""
        for m in [i for i in range(len(self.element)) if self.metal(i)]:
            carbons = {j for j in self.near[m] if self.element[j] == "C"}
            for part in list(nx.connected_components(nx.Graph(self.bonds).subgraph(carbons))):
                if len(part) > 2:
                    middle = len(self.element)
                    self.faces[middle] = self.ordered(part)
                    self.element.append(MIDDLE)
                    self.xyz = np.vstack([self.xyz, self.xyz[list(part)].mean(0)])
                    self.bonds = [b for b in self.bonds if not (m in b and set(b) & part)] + [(m, middle)]

    # ---------- double bonds ----------
    def _length(self, a, b):
        return np.linalg.norm(self.xyz[a] - self.xyz[b])

    def _angles(self, i):
        u = [(self.xyz[j] - self.xyz[i]) / self._length(i, j) for j in sorted(self.near[i])]
        return [np.degrees(np.arccos(np.clip(a @ b, -1, 1))) for a, b in combinations(u, 2)]

    def _free(self):
        """({carbon: double bonds it must have}, {other atom: (how many it can have, how gladly)})"""
        must, can = {}, {}
        for i, e in enumerate(self.element):
            around = sorted(self.near[i])
            others = [j for j in around if not self.metal(j)]
            held = len(others) < len(around)  # by a metal
            taken = len(others) + self.hydrogens.get(i, 0)
            if e == "C":
                if self.has_h:
                    q = 4 - taken - held
                elif len(around) == 3:
                    q = int(sum(self._angles(i)) > 352)  # flat
                elif len(around) == 2:
                    q = 2 if self._angles(i)[0] > STRAIGHT else int(self._angles(i)[0] > 117)
                else:
                    q = int(len(around) == 1 and self._length(i, around[0]) < 1.42)
                if held and len(others) == 1 and not self.hydrogens.get(i) and self.element[others[0]] in "NO" and len(self.near[others[0]]) == 1:
                    q = 2  # cyanide, carbon monoxide
                if q > 0:
                    must[i] = min(q, 2)
            elif e == "N" and taken < 3:
                can[i] = min(3 - taken, 2), 0 if held else 3
            elif e in ("O", "S") and taken == 1:
                can[i] = 1, -25 if held else 5
            elif e == "S" and taken in (3, 4):
                can[i] = taken - 2, 2
            elif e == "P" and taken == 4:
                can[i] = 1, 2
        return must, can

    def _groups(self, must):
        """Carboxylates, nitro groups, amidinium and guanidinium, where valences alone leave a choice. {middle: its double bond}"""
        out = {}
        for i, e in enumerate(self.element):
            ends = lambda j: all(self.metal(k) for k in self.near[j] - {i})
            if e == "N" and not any(self.metal(j) for j in self.near[i]):
                free = [j for j in sorted(self.near[i]) if self.element[j] == "O" and ends(j) and not self.hydrogens.get(j)]
                if len(self.near[i]) + self.hydrogens.get(i, 0) == 4:
                    self.charged[i] = "+"
                elif len(self.near[i]) == 3 and len(free) > 1:
                    out[i], *rest = sorted(free, key=lambda j: self._length(i, j))
                    self.charged |= {i: "+"} | {j: "\u2212" for j in rest if len(self.near[j]) == 1}
            if e != "C" or len(self.near[i]) != 3:
                continue
            oxygens = [j for j in sorted(self.near[i]) if self.element[j] == "O" and ends(j) and not self.hydrogens.get(j)]
            nitrogens = [j for j in sorted(self.near[i]) if self.element[j] == "N"]
            if len(oxygens) == 2:
                out[i] = max(oxygens, key=lambda j: (len(self.near[j]) == 1, -self._length(i, j)))
            elif self.has_h and must.get(i) == 1 and len(nitrogens) > 1 and all(self.hydrogens.get(j) and len(self.near[j]) + self.hydrogens[j] == 3 for j in nitrogens):
                out[i] = min(nitrogens, key=lambda j: self._length(i, j))
                self.charged[out[i]] = "+"
        return out

    def _flat_rings(self, must):
        """Without hydrogens, a carbon with a poor angle looks saturated. In a flat ring with short bonds it is not."""
        for r in self.rings:
            if self.has_h or len(r) not in (5, 6) or any(self.metal(i) for i in r):
                continue
            x = self.xyz[r] - self.xyz[r].mean(0)
            sides = [self._length(r[k - 1], r[k]) for k in range(len(r))]
            if np.abs(x @ np.linalg.svd(x)[2][2]).max() < 0.1 and np.mean(sides) < 1.45 and max(sides) < 1.5:
                for i in r:
                    if self.element[i] == "C" and len(self.near[i]) < 4:
                        must.setdefault(i, 1)

    def orders(self):
        """{bond: 2 or 3}; all others are single. Every atom gets its valence, and short bonds come first."""
        must, can = self._free()
        groups = self._groups(must)
        self._flat_rings(must)
        for i, j in groups.items():
            must.pop(i, None)
            can.pop(j, None)
        out = {tuple(sorted(p)): 2 for p in groups.items()}
        left = must | {i: n for i, (n, _) in can.items()}
        glad = lambda i: 100 if i in must else can[i][1]
        for a, b in self.bonds:
            carbonyl = {self.element[a], self.element[b]} == {"C", "O"} and 2 in (must.get(a), must.get(b)) and any(self.metal(j) for j in self.near[a] | self.near[b])
            if carbonyl or (left.get(a) == left.get(b) == 2 and self._length(a, b) < 1.3):
                out[a, b] = 3
                left[a] = left[b] = 0
        for i in [i for i in must if left[i] == 2]:  # N=C=S
            for j in sorted(self.near[i]):
                if left.get(j) and not self.metal(j):
                    out[tuple(sorted((i, j)))] = 2
                    left[i] -= 1
                    left[j] -= 1
        g = nx.Graph()
        for a, b in self.bonds:
            if (a, b) in out or not left.get(a) or not left.get(b):
                continue
            if a in must or b in must or self._length(a, b) < 1.32 or {self.element[a], self.element[b]} in ({"S", "O"}, {"P", "O"}):
                g.add_edge(a, b, weight=glad(a) + glad(b) + 10 * float(np.clip(1.6 - self._length(a, b), 0, 0.4)))
        out |= {tuple(sorted(p)): 2 for p in nx.max_weight_matching(g)}
        return {b: n for b, n in out.items() if not any(set(b) <= set(f) for f in self.faces.values())}  # these have a circle


def skeleton(s, lig):
    """Of a ligand in a structure."""
    own, hydrogen = set(lig.atoms), np.isin(s.element, ["H", "D"])
    pairs = {tuple(sorted(b)) for b in s.bonds if own.issuperset(b)}
    holder = {}
    for a, b in pairs:
        if hydrogen[a] != hydrogen[b]:
            holder[a if hydrogen[a] else b] = b if hydrogen[a] else a
    g = nx.Graph([b for b in pairs if not hydrogen[list(b)].any()])
    g.add_nodes_from(i for i in own if not hydrogen[i])
    heavy = sorted(max(nx.connected_components(g), key=len))  # a counter ion is not part of the drawing
    new = {i: k for k, i in enumerate(heavy)}
    count = defaultdict(int)
    for h, i in holder.items():
        if i in new:
            count[new[i]] += 1
    index = new | {h: new[i] for h, i in holder.items() if i in new}
    bonds = [(new[a], new[b]) for a, b in g.edges if a in new and b in new]
    return Skeleton([str(e) for e in s.element[heavy]], s.xyz[heavy], bonds, dict(count), bool(hydrogen[list(own)].any()), index)
