"""The title over the first seconds, and the closing card with what was found. Also shown by the window, so no PyMOL here."""
import os
from collections import Counter

import gemmi
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..film.timeline import ease
from ..model.interactions import KINDS, residue_name
from .chart import COLORS as CURVES
from .chart import FONT, atom_name, told_bonds
from .look import COLORS, INTERACTION_COLORS
from .sizes import text_unit

MORE = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")  # Greek letters and signs, which Poppins does not have
HAS = None  # what Poppins has, read when it is needed
INK, QUIET, LINE = (11, 34, 87), (91, 107, 134), (23, 179, 184)
NAMES = dict(metal="metal bond", covalent="covalent bond", hbond="hydrogen bond", salt_bridge="salt bridge", pi_stack="pi stacking contact",
             cation_pi="cation-pi contact", halogen="halogen bond", hydrophobic="hydrophobic contact")


def found(s, lig, inter, shown, reference=None):
    """(heading, [(colour, what, more about it)]): the bonds that form or break if there are any, else the contacts that are shown."""
    if told := told_bonds(s, inter):
        from .summary import moments  # needs PyMOL
        at = moments(s, inter)
        first, last = at[0][1], at[-1][1]
        rows = []
        for k, color in zip(told, CURVES):
            x, there = inter[k], np.asarray(s.motion.tracks[k]) > 0.5
            ends = sorted((x.ligand_atoms[0], x.target_atoms[0]), key=lambda i: not gemmi.Element(str(s.element[i])).is_metal)
            did = "changes" if there[first] == there[last] else "forms" if there[last] else "breaks"
            others = " and ".join(dict.fromkeys(residue_name(s, i) for i in ends if i not in lig.atoms))
            a, b = s.motion.lengths[k][[first, last]]
            rows.append((color, f"{'–'.join(atom_name(s, i) for i in ends)} bond {did}", (f"with {others}, " if others else "") + f"from {a:.2f} to {b:.2f} Å"))
        return "What happened", rows
    rows = []
    for kind in KINDS:
        if mine := [inter[k] for k in shown if inter[k].kind == kind]:
            who = [residue_name(s, x.target_atoms[0]) for x in mine]
            if s.motion:
                text = ", ".join(f"{r} {x.share:.0%}" for r, x in zip(who, mine)) + " of the frames"
            else:
                text = ", ".join(r + (f" ×{n}" if n > 1 else "") for r, n in Counter(who).items())
            rows.append((tuple(round(255 * c) for c in INTERACTION_COLORS[kind]), f"{len(mine)} {NAMES[kind]}{'s' * (len(mine) > 1)}", text))
    if reference and reference.rmsd is not None:
        name = "ef_crystal_na" if (s.kind == "nucleic").any() else "ef_crystal"  # as in the renderer
        rows.append((tuple(round(255 * c) for c in COLORS[name]), f"RMSD {reference.rmsd:.2f} Å", "to the crystal structure"))
    return "What holds the ligand", rows


class _Page:
    """Words on a transparent page, from the top down."""
    def __init__(self, size):
        self.img = Image.new("RGBA", size, (255, 255, 255, 0))
        self.pen = ImageDraw.Draw(self.img)

    @staticmethod
    def pieces(text, px, bold):
        """[(part, font)]: what Poppins lacks comes from the other one."""
        global HAS
        if HAS is None:
            from matplotlib.ft2font import FT2Font
            HAS = set(FT2Font(FONT).get_charmap())
        out = []
        for c in text:
            path = FONT.replace("Medium", "Bold") if bold else FONT
            if ord(c) not in HAS:
                path = MORE.replace("Sans.", "Sans-Bold.") if bold else MORE
            if out and out[-1][1] == path:
                out[-1][0] += c
            else:
                out.append([c, path])
        return [(t, ImageFont.truetype(f, max(1, round(px)))) for t, f in out]

    def wide(self, text, px, bold):
        return sum(f.getlength(t) for t, f in self.pieces(text, px, bold))

    def lines(self, text, px, bold, room):
        out = [""]
        for word in text.split():
            new = f"{out[-1]} {word}".strip()
            if out[-1] and self.wide(new, px, bold) > room:
                out.append(word)
            else:
                out[-1] = new
        return out

    def write(self, x, y, text, px, bold, color, room):
        """The y below it. A word longer than the line makes all of it smaller."""
        longest = max((self.wide(w, px, bold) for w in text.split()), default=0)
        px *= min(1, room / max(longest, 1))
        for line in self.lines(text, px, bold, room):
            at = x
            for part, font in self.pieces(line, px, bold):
                self.pen.text((at, y + 0.95 * px), part, color, font, anchor="ls")
                at += font.getlength(part)
            y += 1.3 * px
        return y


def _veil(size, solid, clear, down):
    """White up to `solid`, gone at `clear`, in parts of the picture: from the left, or from the top or the bottom."""
    n = size[1] if down else size[0]
    a = np.interp(np.arange(n) / n, *zip(*sorted(((solid, 255), (clear, 0))))).astype(np.uint8)
    a = np.broadcast_to(a[:, None] if down else a[None], size[::-1])
    out = Image.new("RGBA", size, (255, 255, 255, 0))
    out.putalpha(Image.fromarray(a.copy()))
    return out


def _fade(size, gone, there, down):
    """How much is gone in each place, without an edge to be seen: all of it at `gone`, nothing at `there`, in parts of the picture."""
    n = size[1] if down else size[0]
    a = (255 * (1 - ease((np.arange(n) / n - gone) / (there - gone)))).astype(np.uint8)
    return Image.fromarray(np.broadcast_to(a[:, None] if down else a[None], size[::-1]).copy())


class Cards:
    def __init__(self, project, s, lig, inter, reference=None):
        self.p = project
        self.found = found(s, lig, inter, project.shown(s, inter), reference if project.show_rmsd else None) if project.closing else None
        self.drawn = {}  # both stay the same for many frames

    def layers(self, scene, size):
        """[(words, white behind them, opacity)] for a film of this size; empty for most of it."""
        size = tuple(size)
        for a, draw in ((scene.title, self._title), (scene.closing, self._closing)):
            if a > 0:
                if (draw, size) not in self.drawn:
                    self.drawn[draw, size] = draw(size)
                return [(*self.drawn[draw, size], a)]
        return []

    def _title(self, size):
        u, page = text_unit(size), _Page(size)
        x = 0.083 * u
        room = size[0] - 2 * x
        px = 0.056 * u
        while len(page.lines(self.p.title, px, True, room)) > 2:
            px *= 0.95
        y = 0.065 * u
        if self.p.title:
            y = page.write(x, y, self.p.title, px, True, INK, room) + 0.012 * u
            page.pen.rectangle([x, y, x + 0.11 * u, y + 0.0055 * u], LINE)
            y += 0.024 * u
        y = page.write(x, y, self.p.subtitle, 0.031 * u, False, QUIET, room)
        return page.img, _veil(size, y / size[1], y / size[1] + 0.12, True)

    def _closing(self, size):
        beside = size[0] > size[1]
        x, top = 0.1 * text_unit(size), 0.0 if beside else 0.53
        room, high = (0.45 * size[0] if beside else size[0] - x) - x, (1 - top) * size[1]
        scale = 1.0
        while (end := self._column(_Page(size), x, 0, room, scale * text_unit(size))) > 0.88 * high and scale > 0.3:
            scale *= 0.95
        page = _Page(size)
        self._column(page, x, top * size[1] + (high - end) / 2, room, scale * text_unit(size))
        edge = self._edge(page.img)
        return page.img, _veil(size, edge, edge + 0.02, False) if beside else _veil(size, edge, edge - 0.02, True)

    def _edge(self, words):
        """Where the words of the closing card end, towards the ligand, as a part of the picture."""
        (w, h), (_, high, right, _) = words.size, words.getbbox() or (0, words.height, 0, 0)
        return right / w if w > h else high / h

    def fades(self, scene, size):
        """How much of the structure, and of the residues and contacts, is gone behind the closing card. The ligand and what it is bonded to are not.
        Where the white under the words ends all of it is gone: else that edge would be seen."""
        if size not in self.drawn:
            edge, beside = self._edge(self.layers(scene, size)[0][0]), size[0] > size[1]
            self.drawn[size] = [_fade(size, max(a, edge + 0.03), max(b, edge + 0.06), False) if beside else _fade(size, min(a, edge - 0.03), min(b, edge - 0.06), True)
                                for a, b in (((0.3, 0.58), (0.34, 0.49)) if beside else ((0.56, 0.4), (0.56, 0.5)))]
        return self.drawn[size]

    def _column(self, page, x, y, room, u):
        p, (heading, rows) = self.p, self.found
        y = page.write(x, y, p.heading or heading, 0.054 * u, True, INK, room) + 0.012 * u
        page.pen.rectangle([x, y, x + 0.11 * u, y + 0.0055 * u], LINE)
        y += 0.05 * u
        for color, what, more in rows if p.show_found else ():
            d, inner = round(0.026 * u), x + 0.055 * u
            dot = Image.new("RGBA", (8 * d, 8 * d), (*color, 0))  # drawn larger: PIL has no smooth edges
            ImageDraw.Draw(dot).ellipse([0, 0, 8 * d - 1, 8 * d - 1], (*color, 255))
            page.img.alpha_composite(dot.resize((d, d), Image.LANCZOS), (round(x + 0.01 * u), round(y + 0.013 * u)))
            y = page.write(inner, y, what, 0.037 * u, True, INK, room - inner + x)
            y = page.write(inner, y + 0.002 * u, more, 0.029 * u, False, QUIET, room - inner + x) + 0.028 * u
        y += 0.02 * u
        for text, bold in ((p.author, True), (p.group, False)):
            if text:
                y = page.write(x, y, text, 0.031 * u, bold, INK, room) + 0.004 * u
        if p.made_with:
            y += 0.035 * u if p.author or p.group else 0
            page.write(x, y + 0.007 * u, "Made with", 0.022 * u, False, QUIET, room)
            with Image.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "easyfilm.png")) as im:
                im = im.convert("RGBA").resize((max(1, round(im.width * 0.04 * u / im.height)), max(1, round(0.04 * u))), Image.LANCZOS)
            page.img.alpha_composite(im, (round(x + page.wide("Made with", 0.022 * u, False) + 0.014 * u), max(0, round(y))))
            y += 0.04 * u
        return y
