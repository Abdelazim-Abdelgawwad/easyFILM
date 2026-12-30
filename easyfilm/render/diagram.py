"""The ligand and its contacts as a flat drawing for a paper. No PyMOL.
All sizes are those in print, so nothing becomes unreadable because the ligand is large."""
import os
from collections import defaultdict
from dataclasses import dataclass, field

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from PIL import ImageFont

from ..model.interactions import residue_name
from ..model.skeleton import MIDDLE, skeleton
from .chart import FONT
from .chart import INK as _INK
from .chart import QUIET as _QUIET
from .flat import Flat, crossing, lay_flat
from .look import COLORS, INTERACTION_COLORS, KIND_NAMES

WIDEST = 7.0          # inches: across both columns of a journal
LARGEST = 0.27        # inches for one unit; a bond is 1.5 units
RESIDUE, DISTANCE, ATOM, LEGEND, SMALLEST = 10, 9, 10.5, 10.5, 8  # points
INK, QUIET = (tuple(v / 255 for v in c) for c in (_INK, _QUIET))
METAL = COLORS["ef_metal"]
ATOMS = dict(N="#2966C7", O="#E03038", S="#B8960C", P="#D96A0B", Cl="#3A9A2E", F="#2F97A3", Br="#8A3B1E")
FILL, EDGE = dict(nucleic="#D5EEEA"), dict(nucleic="#2F9E94")
DOTS = (0, (0.05, 1.8))
REAL = "metal", "covalent"  # bonds, drawn as lines
FAR = 3.4, 4.0, 4.8, 5.8, 7.0, 8.5, 10.0, 12.0  # units from the ligand to the residue
SPOTS = 0.5, 0.42, 0.58, 0.34, 0.66, 0.26, 0.74  # where on its line a distance can be written
PLACES = 200  # for each residue, compared with those of the others
RING_GAP, ATOM_GAP = 1.5, 0.6  # units left free around what a contact goes to


@dataclass
class Contact:
    kind: str
    residue: str
    at: np.ndarray  # of the atoms of the ligand, on the paper
    atoms: tuple
    told: list = field(default_factory=list)

    @property
    def gap(self):
        return RING_GAP if len(self.atoms) > 1 else ATOM_GAP

    @property
    def text(self):
        return ", ".join(self.told)


@dataclass
class Drawing:
    """What was drawn. places: {residue: (middle, half its size)}; sizes: of all texts, in points"""
    flat: Flat
    places: dict
    sizes: set


def _font(size, weight="Medium"):
    return font_manager.FontProperties(fname=FONT.replace("Medium", weight), size=size)


def _width(text, size, weight="Medium"):
    """In inches."""
    return ImageFont.truetype(FONT.replace("Medium", weight), 100).getlength(text) * size / 100 / 72


def _contacts(s, inter, shown, index, xy):
    """One line for all contacts of a kind between the same two partners."""
    rows, stacked = {}, set()
    for x in sorted((inter[k] for k in shown), key=lambda x: x.distance):
        if "of the ligand" in x.residue or not all(i in index for i in x.ligand_atoms):
            continue
        atoms = tuple(sorted({index[i] for i in x.ligand_atoms}))
        name = residue_name(s, x.target_atoms[0])
        key = (x.kind, name) if x.kind in REAL else (x.kind, name, atoms)
        if x.kind in REAL and key in rows:
            continue  # the shortest says it
        if x.kind == "pi_stack":
            stacked |= {(name, i) for i in atoms}
        row = rows.setdefault(key, Contact(x.kind, name, xy[list(atoms)].mean(0), atoms))
        row.told.append(f"{x.distance:.2f}" + (f" ({x.share:.0%})" if x.share is not None else ""))
    return [c for c in rows.values() if not (c.kind == "hydrophobic" and (c.residue, c.atoms[0]) in stacked)]  # the same contact


# ---------- where the residues go ----------
class _Residue:
    """A label, and for each place it could have: the middle, its lines, where the distances go, and what that costs."""
    def __init__(self, name, contacts, xy, bonds, solid, inch, metals):
        self.contacts = contacts
        self.half = np.array([_width(name, RESIDUE, "Bold") / 2 + 0.1, RESIDUE / 144 + 0.075]) * inch
        self.word = np.array([[_width(c.text, DISTANCE) / 2 + 0.03, DISTANCE / 144 + 0.01] for c in contacts]) * inch
        at = np.array([c.at for c in contacts])
        gap = np.array([c.gap for c in contacts])
        t = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        reach = np.array(FAR) * max(1.0, 0.75 * inch * LARGEST)
        middle = (np.unique(at, axis=0)[:, None, None] + reach[:, None, None] * np.c_[np.cos(t), np.sin(t)]).reshape(-1, 2)
        middle = middle[~(np.abs(xy - middle[:, None]) < self.half + 0.15).all(2).any(1)]  # never on an atom
        way = middle[:, None] - at
        long = np.linalg.norm(way, axis=2) + 1e-9
        edge = (self.half / (np.abs(way) + 1e-9)).min(2) * long  # the part inside the label
        seen = np.clip(long - gap - edge, 0, None)
        start = at + way / long[..., None] * np.minimum(gap, long)[..., None]
        lines = at[:, None] + way[:, :, None] * np.linspace(0, 1, 14)[:, None]
        words = np.zeros_like(way)
        cost = 60.0 * (np.abs(solid - middle[:, None]) < self.half + 0.5).all(2).sum(1)
        for j, c in enumerate(contacts):
            spots = start[:, j, None] + (way[:, j] / long[:, j, None] * seen[:, j, None])[:, None] * np.array(SPOTS)[:, None]
            covers = (np.abs(solid - spots[:, :, None]) < self.word[j] + 0.1).all(3).sum(2)
            for i in range(j):
                covers += 3 * (np.abs(spots - words[:, i, None]) < self.word[i] + self.word[j]).all(2)
            best = covers.argmin(1)
            words[:, j] = spots[np.arange(len(spots)), best]
            near = np.linalg.norm(xy - (start[:, j, None] + (middle - start[:, j])[:, None] * np.linspace(0, 1, 14)[:, None])[:, :, None], axis=3).min(1)
            near[:, list(c.atoms)] = 9
            cost += long[:, j] + 14 * np.clip(2 * self.word[j][0] + 0.3 * inch - seen[:, j], 0, None) + 45 * np.clip(0.9 - near, 0, None).sum(1) + 25 * covers.min(1)
            others = metals[np.linalg.norm(metals - c.at, axis=1) > 0.1]
            along = np.clip(((others - c.at) * way[:, j, None]).sum(2) / long[:, j, None] ** 2, 0, 1)
            past = np.linalg.norm(c.at + along[..., None] * way[:, j, None] - others, axis=2)
            cost += 400 * (past < ATOM / 72 * inch + 0.2).sum(1)  # it would look like a contact of the metal
            cost += 9 * crossing(start[:, j, None], middle[:, None], bonds[:, 0], bonds[:, 1]).sum(1)
        best = np.argsort(cost, kind="stable")[:PLACES]
        self.middle, self.lines, self.words, self.cost, self.start = middle[best], lines[best], words[best], cost[best], start[best]
        self.chosen = 0

    def beside(self, other, inch):
        """What each place costs because of the place the other one has."""
        k, inside = other.chosen, lambda points, middle, half: (np.abs(points - middle) < half).all(-1)
        q, words, lines = other.middle[k], other.words[k], other.lines[k]
        cost = 1000.0 * inside(self.middle, q, self.half + other.half + 0.12 * inch)
        cost += 150 * inside(self.lines, q, other.half).any(2).sum(1) + 60 * inside(self.words, q, self.word + other.half).sum(1)
        for j in range(len(words)):
            cost += 150 * inside(lines[j], self.middle[:, None], self.half).any(1) + 60 * inside(words[j], self.middle, self.half + other.word[j])
            cost += 80 * inside(self.words, words[j], self.word + other.word[j]).sum(1) + 20 * inside(self.lines, words[j], other.word[j]).any(2).sum(1)
            cost += 20 * inside(lines[j], self.words[:, :, None], self.word[:, None]).any(2).sum(1)
            cost += 25 * crossing(self.lines[:, :, 0], self.middle[:, None], lines[j, 0], q).sum(1)
        return cost


class _Places:
    def __init__(self, contacts, xy, bonds, inch, metals):
        """inch: how many units it is; metals: where they are"""
        self.xy, self.inch, rows = xy, inch, defaultdict(list)
        for c in contacts:
            rows[c.residue].append(c)
        bonds = xy[np.array(bonds, int).reshape(-1, 2)]
        solid = np.vstack([xy] + [bonds[:, 0] * (1 - t) + bonds[:, 1] * t for t in (0.25, 0.5, 0.75)])
        self.residues = {r: _Residue(r, c, xy, bonds, solid, inch, metals) for r, c in rows.items()}
        placed = []
        for _ in range(8):
            before = [r.chosen for r in self.residues.values()]
            for r in self.residues.values():
                r.chosen = int((r.cost + sum((r.beside(o, inch) for o in placed if o is not r), 0.0)).argmin())
                if r not in placed:
                    placed.append(r)
            if before == [r.chosen for r in self.residues.values()]:
                break

    def box(self):
        points = [self.xy]
        for r in self.residues.values():
            for middle, half in [(r.middle[r.chosen], r.half), *zip(r.words[r.chosen], r.word)]:
                points.append(np.array([middle - half, middle + half]))
        points = np.vstack(points)
        return points.min(0) - 0.2 * self.inch, points.max(0) + 0.2 * self.inch


# ---------- drawing ----------
class _Pen:
    def __init__(self, k, flat, places, scale, ax, sizes):
        self.k, self.xy, self.axial, self.places, self.scale, self.ax, self.sizes = k, flat.xy, flat.axial, places, scale, ax, sizes
        self.orders = k.orders()
        order = lambda a, b: self.orders.get((min(a, b), max(a, b)), 1)
        # a carbon in the middle of a straight group is written, or the group looks like one long bond
        self.written = {i for i, e in enumerate(k.element) if e not in ("C", MIDDLE) or (e == "C" and sum(order(i, j) - 1 for j in k.near[i]) == 2)}
        self.thick = 1.9 if scale > 0.2 else 1.5
        self.letter = max(SMALLEST, ATOM * min(1, scale / 0.2))

    def line(self, a, b, width=None, color=INK, layer=4):
        self.ax.plot(*zip(a, b), color=color, lw=width or self.thick, solid_capstyle="round", zorder=layer)

    def text(self, at, text, size, layer, weight="Medium", color=INK, **k):
        self.sizes.add(size)
        self.ax.text(*at, text, fontproperties=_font(size, weight), color=color, ha="center", va="center", zorder=layer, **k)

    def bonds(self):
        k, xy = self.k, self.xy
        for a, b in k.bonds:
            if k.metal(a) or k.metal(b):
                over = {(a, b), (b, a)} & self.axial
                self.line(xy[a], xy[b], 1.25 * self.thick, METAL, 4.6 if over else 3.5)
                if over:
                    self._gaps(a, b)
                continue
            v = xy[b] - xy[a]
            long = np.linalg.norm(v)
            beside, n = np.array([-v[1], v[0]]) / long, self.orders.get((a, b), 1)
            if n != 2:
                self.line(xy[a], xy[b])
            if n == 3:
                for side in (0.25, -0.25):
                    self.line(xy[a] + side * beside, xy[b] + side * beside)
            if n == 2:
                self._double(a, b, v / long, beside, long)
        for ring in k.faces.values():
            c = xy[ring].mean(0)
            t, r = np.linspace(0, 2 * np.pi, 60), 0.6 * np.linalg.norm(xy[ring] - c, axis=1).mean()
            self.ax.plot(c[0] + r * np.cos(t), c[1] + r * np.sin(t), color=INK, lw=0.8 * self.thick, zorder=4)

    def _double(self, a, b, along, beside, long):
        k, xy = self.k, self.xy
        rings = [r for r in k.rings if a in r and b in r]
        if not rings and (min(len(k.near[a]), len(k.near[b])) == 1 or {a, b} & {i for i in self.written if k.element[i] == "C"}):
            for side in (0.14, -0.14):
                self.line(xy[a] + side * beside, xy[b] + side * beside)
            return
        # the second line inside the ring with the most double bonds, or on the side of the neighbours
        double = lambda r: sum(self.orders.get(tuple(sorted((r[i - 1], r[i]))), 1) == 2 for i in range(len(r)))
        inner = min(rings, key=lambda r: (-double(r), abs(len(r) - 6))) if rings else [j for i in (a, b) for j in k.near[i] if j not in (a, b)]
        side = 0.27 * (np.sign((xy[inner].mean(0) - xy[a]) @ beside) or 1)
        cut = (0.17 if rings else 0.1) * long
        self.line(xy[a], xy[b])
        self.line(xy[a] + side * beside + cut * along, xy[b] + side * beside - cut * along)

    def _gaps(self, a, b):
        """This bond passes over others: they are interrupted there."""
        k, xy = self.k, self.xy
        v = (xy[b] - xy[a]) / np.linalg.norm(xy[b] - xy[a])
        for p, q in k.bonds:
            if not {p, q} & {a, b} and not k.metal(p) and not k.metal(q) and crossing(xy[a], xy[b], xy[p], xy[q]):
                at = xy[a] + v * np.linalg.solve(np.array([v, xy[p] - xy[q]]).T, xy[p] - xy[a])[0]
                self.ax.plot(*zip(at - 0.35 * v, at + 0.35 * v), color="white", lw=5 * self.thick, solid_capstyle="butt", zorder=4.5)

    def atoms(self):
        for i, e in enumerate(self.k.element):
            if self.k.metal(i):
                size = 2 * self.letter
                self.ax.plot(*self.xy[i], "o", ms=size, mew=0, color=METAL, zorder=6)
                path = TextPath((0, 0), e, prop=_font(self.letter, "Bold"))  # centred by its shape, not by its line
                box = path.get_extents()
                move = Affine2D().translate(-(box.x0 + box.x1) / 2, -(box.y0 + box.y1) / 2).scale(1 / 72 / self.scale).translate(*self.xy[i])
                self.ax.add_patch(PathPatch(path.transformed(move), fc="white", ec="none", zorder=7))
                self.sizes.add(self.letter)
            elif i in self.written:
                self._atom(i, e, self.k.hydrogens.get(i, 0))

    def _atom(self, i, e, h):
        color, white = ATOMS.get(e, INK), dict(fc="white", ec="none")
        if h < 2:
            if i in self.k.charged:  # where there is most room round the letter
                around = [self.xy[i] + 0.95 * self.letter / 72 / self.scale * np.array([np.cos(t), np.sin(t)]) for t in np.radians(np.arange(0, 360, 15))]
                bonds = np.array([self.xy[i] + (self.xy[j] - self.xy[i]) * u for j in self.k.near[i] for u in (0.2, 0.4, 0.6)])
                self.text(max(around, key=lambda p: np.linalg.norm(bonds - p, axis=1).min()), self.k.charged[i], self.letter, 8, "Bold", color)
            box = dict(boxstyle="round,pad=0.06", **white) if len(e) + h > 1 else None
            if not box:  # no wider than the letter, or it hides most of a bond to a metal
                beside = any(i in b and n > 1 and not any(set(b) <= set(r) for r in self.k.rings) for b, n in self.orders.items())
                self.ax.plot(*self.xy[i], "o", ms=(1.5 if beside else 1.05) * self.letter, mew=0, color="white", zorder=6.5)
            return self.text(self.xy[i], e + "H" * h, self.letter, 7, "Bold", color, bbox=box)
        parts = [(e + "H", self.letter), (str(h), 0.7 * self.letter)] + ([("+", self.letter)] if i in self.k.charged else [])
        parts = [TextArea(t, textprops=dict(fontproperties=_font(z, "Bold"), color=color)) for t, z in parts]
        self.ax.add_artist(AnnotationBbox(HPacker(children=parts, align="bottom", pad=0, sep=0.4), self.xy[i], pad=0.05, bboxprops=white, zorder=7))

    def contacts(self, kinds):
        for name, r in self.places.residues.items():
            middle = r.middle[r.chosen]
            for c, start, word in zip(r.contacts, r.start[r.chosen], r.words[r.chosen]):
                real, color, ring = c.kind in REAL, INTERACTION_COLORS[c.kind], len(c.atoms) > 1
                self.ax.plot(*zip(c.at if ring else start, middle), color=color, lw=3 if real else 2.6, ls="-" if real else DOTS, dash_capstyle="round", zorder=3)
                if ring:
                    self.ax.plot(*c.at, "o", ms=6, mew=0, color=color, zorder=6)
                self.text(word, c.text, DISTANCE, 8, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none"))
            pad = 0.07 * self.places.inch
            self.ax.add_patch(FancyBboxPatch(middle - r.half + pad, *(2 * (r.half - pad)), boxstyle=f"round,pad={pad},rounding_size={1.6 * pad}",
                                             fc=FILL.get(kinds[name], "#EDF3F9"), ec=EDGE.get(kinds[name], "#8FB0CC"), lw=1.2, zorder=9))
            self.text(middle, name, RESIDUE, 10, "Bold")


def _legend(kinds, note, wide):
    """Rows of (left, kind or None, text), in inches, as many as the width needs. note: "" for none"""
    rows, x = [[]], 0.2
    for kind, text in [(k, KIND_NAMES[k]) for k in kinds] + [(None, note)] * bool(kinds and note):
        w = _width(text, LEGEND) + (0.55 if kind else 0) + 0.25
        if x + w > wide and rows[-1]:
            rows.append([])
            x = 0.2
        rows[-1].append((x, kind, text))
        x += w
    return rows


def diagram(s, lig, inter, shown, *paths):
    """shown: numbers of the interactions to draw. The end of each name says what is written: png, pdf or svg."""
    k = skeleton(s, lig)
    flat = lay_flat(k)
    # shortcut: contacts of a second, separate part of the ligand are not drawn; when a real one needs it, lay out both
    contacts = _contacts(s, inter, shown, k.index, flat.xy)
    kinds = [x for x in KIND_NAMES if any(c.kind == x for c in contacts)]
    scale = LARGEST
    for _ in range(6):  # a smaller scale makes the texts relatively larger, and they then need other places
        places = _Places(contacts, flat.xy, k.bonds, 1 / scale, flat.xy[[i for i in range(len(k.element)) if k.metal(i)]])
        low, high = places.box()
        wide = (high - low)[0] * scale
        if wide <= WIDEST:
            break
        scale *= 0.98 * WIDEST / wide
    note = "(share of the frames)" if s.motion else ""
    width = min(WIDEST, max(wide, 3.4))
    legend = _legend(kinds, note, width)
    foot = 0.24 * len(legend) + 0.1 if kinds else 0
    high_ = (high - low)[1] * scale
    fig, sizes = Figure(figsize=(width, high_ + foot)), set()
    ax = fig.add_axes([0, foot / (high_ + foot), 1, high_ / (high_ + foot)])
    middle = (low[0] + high[0]) / 2
    ax.set(xlim=(middle - width / scale / 2, middle + width / scale / 2), ylim=(low[1], high[1]))
    ax.axis("off")
    pen = _Pen(k, flat, places, scale, ax, sizes)
    pen.bonds()
    pen.atoms()
    pen.contacts({residue_name(s, x.target_atoms[0]): str(s.kind[x.target_atoms[0]]) for x in inter})
    for n, row in enumerate(legend if kinds else ()):
        y = foot - 0.13 - 0.24 * n
        for x, kind, text in row:
            if kind:
                real = kind in REAL
                fig.add_artist(Line2D([x / width, (x + 0.42) / width], [y / (high_ + foot)] * 2, color=INTERACTION_COLORS[kind], lw=3.4, ls="-" if real else DOTS, dash_capstyle="round"))
            fig.text((x + (0.52 if kind else 0)) / width, (y - 0.005) / (high_ + foot), text, fontproperties=_font(LEGEND), color=INK if kind else QUIET, va="center")
            sizes.add(LEGEND)
    with matplotlib.rc_context({"pdf.fonttype": 42}):  # letters stay letters
        for path in paths:
            fig.savefig(path, format=os.path.splitext(path)[1][1:].lower(), dpi=600, facecolor="white")
    return Drawing(flat, {name: (r.middle[r.chosen], r.half) for name, r in places.residues.items()}, sizes)
