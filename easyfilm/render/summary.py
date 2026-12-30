"""A reaction in one picture, for a paper: three moments from the same side, and the lengths of the bonds over the whole trajectory."""
import os
import tempfile
from dataclasses import replace

import numpy as np
from matplotlib import font_manager
from matplotlib.figure import Figure
from PIL import Image, ImageDraw, ImageFont

from ..film.camera import blockers
from ..film.scene import TAN, Camera, settled
from ..film.timeline import REAL, _base, _bonded, _changes, build_film
from ..model.structure import LoadError
from .chart import FONT, GRID, HIGH, INK, QUIET, atom_name, curves, told_bonds, top_of_scale
from .pymol_renderer import PymolRenderer, beside

PANEL = 1110, 925   # pixels
WIDE, TALL = 12, 6.6  # inches, at 300 dots
ROOM = 185          # points for the name of a bond under a panel
NEAREST = 24.0      # A
CLOSE = 2, 200      # usual samples before and after a change between which the whole file is read, at most so many frames
FAR = 0.05          # share of the trajectory; two changes further apart have a moment between them
OPEN = 1.6          # A over the length of the bond: from there it counts as open
HALF = 0.3          # of that way to either side of the middle is still half way


def _switches(s, inter):
    told = told_bonds(s, inter)
    found = sorted(c for k, c in _changes(s, inter) if k in told)
    if not found:
        raise LoadError("No bond forms or breaks in this trajectory.")
    return found


def frames_around(s, inter):
    """Frames of the file near the changes: 300 of a long trajectory step over the moment itself."""
    switches, out = _switches(s, inter), set()
    f = s.motion.frames
    for c in switches:
        a, b = f[max(0, c - CLOSE[0])], f[min(len(f) - 1, c + 1 + CLOSE[0])]
        out |= set(np.unique(np.linspace(a, b, min(CLOSE[1], b - a + 1)).round().astype(int)).tolist())
    return sorted(out)


def moments(s, inter):
    """[(title, sample)] of the three panels. Before, between and after are the most usual moments of their part."""
    switches = _switches(s, inter)
    v = np.array([x for _, x, _ in curves(s, inter)])
    first, last, f = switches[0], switches[-1], s.motion.frames

    def usual(a, b):
        part = v[:, a:b]
        return a + int(np.abs(part - np.median(part, 1)[:, None]).sum(0).argmin())
    before, after = usual(0, first + 1), usual(last + 1, v.shape[1])
    if f[last] - f[first] > FAR * (f[-1] - f[0]):
        # the longest quiet part between two changes
        a, b = max(zip(switches, switches[1:]), key=lambda x: f[x[1]] - f[x[0]])
        return [("Before", before), ("Between", usual(a + 1, b + 1)), ("After", after)]
    ends = np.sort(v[:, [before, after]], 1)
    way = np.minimum(ends[:, 1] - ends[:, 0], OPEN)
    off = (np.abs(v - ends[:, :1] - way[:, None] / 2) / way[:, None]).max(0)
    near = np.arange(before + 1, after)
    if len(near) and off[k := near[off[near].argmin()]] < HALF:
        return [("Before", before), ("During", int(k)), ("After", after)]
    return [("Before", before), ("Just after", last + 1), ("After", after)]


def _ends(s, inter):
    return list(dict.fromkeys(i for k in told_bonds(s, inter) for i in (inter[k].ligand_atoms[0], inter[k].target_atoms[0])))


def views(s, inter, rotation, samples, aspect):
    """A camera for each sample: the same side and distance, held at the end of the bonds that belongs to the ligand."""
    bonds = [(inter[k].ligand_atoms[0], inter[k].target_atoms[0], "of the ligand" in inter[k].residue) for k in told_bonds(s, inter)]
    hold = [a for a, _, own in bonds if not own] or [max(bonds[0][:2], key=lambda i: sum(i in b for b in s.bonds))]
    x = s.motion.xyz[samples].astype(float)
    at = x[:, hold].mean(1)
    p = (x[:, _ends(s, inter)] - at[:, None]).reshape(-1, 3)
    p = p[np.linalg.norm(p, axis=1) < HIGH] @ rotation.T  # what has gone away is left out
    middle = (p.min(0) + p.max(0)) / 2
    p = np.abs(p - middle)
    distance = max(NEAREST, float((np.maximum(p[:, 0] / aspect, p[:, 1]) / 0.7 / TAN + p[:, 2]).max()))
    return [Camera(rotation, a + middle @ rotation, distance) for a in at]


def _named(img, s, inter, lig, xyz, cam):
    """The atoms of the bonds by name, each where it covers least."""
    (w, h), pen, font = img.size, ImageDraw.Draw(img), ImageFont.truetype(FONT, round(img.height * 0.042))
    at = lambda i: cam.to_screen(xyz[i])[:, :2] * [h / 2, -h / 2] + [w / 2, h / 2]
    drawn = {i for i in range(len(xyz)) if i in set(lig.atoms) or (s.chain[i], s.resid[i]) in _bonded(s, lig, inter)}
    sticks = np.array([b for b in s.bonds if set(b) <= drawn] or [(i, i) for i in drawn])
    points = np.vstack([at(sticks[:, 0]) * (1 - u) + at(sticks[:, 1]) * u for u in np.linspace(0, 1, 6)])
    taken = []
    for i, p in zip(_ends(s, inter), at(_ends(s, inter))):
        if (0 <= p).all() and (p <= [w, h]).all():
            left, top, right, bottom = pen.textbbox((0, 0), atom_name(s, i), font, anchor="mm")
            c = beside(p, np.array([right - left, bottom - top]) / 2 + 12, points, taken, img.size)
            pen.text(tuple(c), atom_name(s, i), INK, font, anchor="mm", stroke_width=5, stroke_fill="white")
    return img


def summary(project, path):
    s, lig, inter = project.load()
    even = s.motion.frames if s.motion else ()
    s, lig, inter = loaded = project.load(frames_around(s, inter))
    chosen, film = moments(s, inter), build_film(project, loaded)
    samples, rows = [k for _, k in chosen], curves(s, inter, project.ligand_name)
    near = min((f for f in film if f.closer == 1), key=lambda f: abs(f.moment - samples[1]), default=film[-1])
    cams = views(s, inter, near.camera.rotation, samples, PANEL[0] / PANEL[1])
    kinds = [k for k in project.shown(s, inter) if inter[k].kind in (*REAL, "hbond")]
    renderer = PymolRenderer(*loaded, "final", 0, PANEL, looks=(project.protein_look, project.ligand_look, project.ligand_color), distances=False)
    pictures = []
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(path))) as tmp:
        for k, cam in zip(samples, cams):
            now = replace(s, xyz=s.motion.xyz[k].astype(float))
            seen = _ends(s, inter) + [j for r in _bonded(s, lig, inter) for j in _base(s, r)]
            hides = near.faded | blockers(now, lig, [], [cam], now.xyz[seen]) - _bonded(s, lig, inter)
            scene = replace(settled(near), camera=cam, moment=float(k), told=None, faded=frozenset(hides), interactions={j: 1.0 for j in kinds if s.motion.seen(j, k) > 0.5})
            renderer.draw(scene, f"{tmp}/panel.png")
            with Image.open(f"{tmp}/panel.png") as img:
                pictures.append(_named(img.convert("RGB"), s, inter, lig, now.xyz, cam))
    line = np.isin(s.motion.frames, even)  # evenly spread, and the three moments
    line[samples] = True
    _figure(pictures, chosen, rows, s.motion.frames + 1, line).savefig(path, dpi=300, facecolor="white", format="png")


def _figure(pictures, chosen, rows, frames, line):
    color = lambda c: tuple(v / 255 for v in c)
    font, bold = (font_manager.FontProperties(fname=FONT.replace("Medium", w)) for w in ("Medium", "Bold"))
    fig = Figure(figsize=(WIDE, TALL))
    longest = max(ImageFont.truetype(FONT, 100).getlength(name) for name, *_ in rows)
    size = 11 * min(1, ROOM / (longest * 0.11))
    grid = fig.add_gridspec(2, 3, height_ratios=[3.3, 1.75], left=0.055, right=0.985, top=0.95, bottom=0.095, wspace=0.03, hspace=0.33)
    for i, (picture, (title, k)) in enumerate(zip(pictures, chosen)):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(np.asarray(picture))
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_color(color(GRID))
        ax.set_title(f"{'abc'[i]}   {title}", loc="left", fontproperties=bold, fontsize=13, color=color(INK), pad=6)
        for j, (name, v, c) in enumerate(rows):
            y = -0.055 - 0.075 * j
            ax.plot([0.024], [y], "o", ms=7, color=color(c), transform=ax.transAxes, clip_on=False)
            ax.text(0.057, y, name, fontproperties=font, fontsize=size, color=color(INK), transform=ax.transAxes, va="center")
            ax.text(0.99, y, f"{v[k]:.2f} \u00c5", fontproperties=font, fontsize=11, color=color(INK), transform=ax.transAxes, va="center", ha="right")
    ax = fig.add_subplot(grid[1, :])
    values = np.array([v for _, v, _ in rows])
    low, high = np.floor(values.min()), top_of_scale(values)
    for name, v, c in rows:
        ax.plot(frames[line], v[line], color=color(c), lw=1.5, solid_joinstyle="round")
    ax.set(xlim=(frames[0], frames[-1]), ylim=(low, high))
    for i, (_, k) in enumerate(chosen):
        ax.axvline(frames[k], color=color(QUIET), lw=1, ls=(0, (3, 3)), zorder=0)
        ax.text(frames[k], 1.04, "abc"[i], fontproperties=bold, fontsize=12, color=color(INK), ha="center", va="bottom", transform=ax.get_xaxis_transform())
    ax.set_yticks(np.arange(low, high + 1, max(1, np.ceil((high - low) / 5))))
    ax.grid(axis="y", color=color(GRID), lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=color(QUIET), length=0)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set(fontproperties=font, fontsize=10)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(color(QUIET))
    ax.set_ylabel("Distance (\u00c5)", fontproperties=font, fontsize=11, color=color(INK))
    ax.set_xlabel("Frame", fontproperties=font, fontsize=11, color=color(INK))
    return fig
