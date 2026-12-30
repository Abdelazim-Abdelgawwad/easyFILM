"""The length of a bond that forms or breaks, as a small curve that runs with the film. Also shown by the window, so no PyMOL here."""
import os

import gemmi
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..model.interactions import residue_name
from ..model.structure import LoadError
from .sizes import text_unit

FONT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app", "fonts", "Poppins-Medium.ttf")
BOLD = FONT.replace("Poppins-Medium", "Poppins-Bold")
INK, QUIET, GRID = (58, 14, 42), (124, 106, 119), (226, 220, 224)
NAVY = 11, 34, 87  # of the shadow, as in the logo
COLORS = (201, 138, 0), (168, 50, 127)  # told apart also by the colour blind
MOST = 2     # curves
HIGH = 6     # A; a longer distance leaves the curve at the top, unless the bond with the target needs the room
SIZE = 0.53, 0.42  # of the height of the film; the most it can need
FINE = 3     # drawn this much larger, then made smaller: PIL has no smooth lines


def labels(rows, height):
    """Which ligand is which. rows: [(text, colour or None)]"""
    u = height * FINE / 100
    font = ImageFont.truetype(FONT, round(3.4 * u))
    img = Image.new("RGBA", (round(6.5 * u + max(font.getlength(text) for text, _ in rows)), round((5 * len(rows) + 1) * u)), (255, 255, 255, 0))
    pen, r = ImageDraw.Draw(img), 1.1 * u
    for k, (text, color) in enumerate(rows):
        x, y = 1.5 * u, (3 + 5 * k) * u
        if color:
            pen.ellipse([x - r, y - r, x + r, y + r], fill=tuple(round(255 * c) for c in color))
        pen.text((x + 2.2 * r, y), text, INK, font, anchor="lm", stroke_width=round(0.37 * u), stroke_fill="white")
    return img.resize((img.width // FINE, img.height // FINE), Image.LANCZOS)


def told_bonds(s, inter):
    """Numbers of the bonds whose length is told: those that change, with the target first and with a proton last."""
    if not s.motion:
        return []
    changing = [k for k, x in enumerate(s.motion.lengths) if x is not None and np.ptp(s.motion.tracks[k]) > 0.5]
    proton = lambda k: np.isin(s.element[list(inter[k].ligand_atoms + inter[k].target_atoms)], ["H", "D"]).any()
    return sorted(changing, key=lambda k: (proton(k), _own(inter[k])))[:MOST]


def _own(x):
    return "of the ligand" in x.residue


def atom_name(s, i):
    return str(s.element[i]) if gemmi.Element(str(s.element[i])).is_metal else str(s.name[i])


def top_of_scale(values):
    return min(np.ceil(values.max()), max(HIGH, np.ceil(values[0].max())))


def curves(s, inter, ligand=""):
    """[(name, length in each sample, colour)] of these bonds. ligand: what to call it; "" = as in the file"""
    def name(k):
        ends = [inter[k].ligand_atoms[0], inter[k].target_atoms[0]]
        if _own(inter[k]):
            ends.sort(key=lambda i: not gemmi.Element(str(s.element[i])).is_metal)
        atom = [atom_name(s, i) for i in ends]
        where = [(ligand if ligand and i in inter[k].ligand_atoms else residue_name(s, i)) + " " for i in ends]
        return f"{where[0]}{atom[0]}\u2013{'' if _own(inter[k]) else where[1]}{atom[1]}"
    return [(name(k), s.motion.lengths[k], color) for k, color in zip(told_bonds(s, inter), COLORS)]


def place(corner, size, panel):
    """Upper left point of the panel in a picture of this size. corner: 0 lower left, 1 lower right, 2 upper left, 3 upper right."""
    edge = round(0.045 * text_unit(size))
    return size[0] - edge - panel[0] if corner % 2 else edge, edge if corner > 1 else size[1] - edge - panel[1]


def on_glass(img, panel, at, opacity):
    """The panel on a card of frosted glass, with a soft shadow, in a finished picture."""
    u, (x, y) = text_unit(img.size) / 100, at
    pad = round(6 * u)
    part = [max(0, x - pad), max(0, y - pad), min(img.width, x + panel.width + pad), min(img.height, y + panel.height + pad)]
    old, card, dark = img.crop(part), *(Image.new("L", (part[2] - part[0], part[3] - part[1])) for _ in range(2))
    x, y = x - part[0], y - part[1]
    for mask, down, fill in (card, 0, 255), (dark, 0.9 * u, 70):
        ImageDraw.Draw(mask).rounded_rectangle([x, y + down, x + panel.width - 1, y + panel.height - 1 + down], 2.6 * u, fill)
    new = Image.composite(Image.new("RGB", old.size, NAVY), old, dark.filter(ImageFilter.GaussianBlur(2 * u)))
    new.paste(Image.blend(old.filter(ImageFilter.GaussianBlur(2 * u)), Image.new("RGB", old.size, "white"), 0.8), (0, 0), card)
    new.paste(panel, (x, y), panel)
    img = img.copy()
    img.paste(Image.blend(old, new, opacity), part[:2])
    return img


def on_white(panel):
    """The same for the window: nothing can be half transparent over the view."""
    img = Image.new("RGBA", panel.size, "white")
    ImageDraw.Draw(img).rectangle([0, 0, img.width - 1, img.height - 1], outline=GRID, width=2)
    img.alpha_composite(panel)
    return img


def _between(s, inter):
    """The first bond by its atoms: Pt-N7."""
    k = told_bonds(s, inter)[0]
    ends = sorted((inter[k].ligand_atoms[0], inter[k].target_atoms[0]), key=lambda i: not gemmi.Element(str(s.element[i])).is_metal)
    return "\u2013".join(atom_name(s, i) for i in ends)


def follows(energy, s, inter):
    """LoadError unless this profile can be one along the length of the first bond."""
    if not (rows := curves(s, inter)):
        raise LoadError("No bond forms or breaks here, so an energy profile has nothing to follow.")
    v, bin_ = rows[0][1], np.diff(energy.x).max()
    if np.mean((v > energy.x[0] - bin_) & (v < energy.x[-1] + bin_)) < 0.5:
        raise LoadError(f"This energy profile goes from {energy.x[0]:.2f} to {energy.x[-1]:.2f}, but the distance {_between(s, inter)} from {v.min():.2f} to {v.max():.2f} \u00c5. "
                        "The profile must be along this distance, in \u00c5.")


def chart(s, inter, told, moment, height, ligand="", energy=None):
    """What is written on the card, for a film of this height; None if no bond changes. told: the sample whose lengths are written.
    energy: drawn instead of the lengths over the trajectory, with a dot at the length of the first bond"""
    rows = curves(s, inter, ligand)
    if not rows:
        return None
    u = height * FINE / 100
    w, top, plot = 53 * u, (3.2 + 5 * len(rows)) * u, (17 if energy else 15) * u
    img = Image.new("RGBA", (round(w), round(top + plot + 9.4 * u)), (255, 255, 255, 0))
    pen = ImageDraw.Draw(img)
    large, small = (ImageFont.truetype(FONT, round(x * u)) for x in (3.6, 2.9))
    value = ImageFont.truetype(BOLD, round(3.6 * u))
    left, right = (16.5 if energy else 12) * u, w - 3 * u
    values = np.array([v for _, v, _ in rows])
    low, high = np.floor(values.min()), top_of_scale(values)
    what = ("Free energy" + (f"\n({energy.unit})" if energy.unit else "")) if energy else "Distance (\u00c5)"
    title = Image.new("RGBA", (round(plot + 5 * u), round((9 if energy else 4) * u)), (255, 255, 255, 0))
    ImageDraw.Draw(title).text((title.width / 2, title.height / 2), what, INK, small, anchor="mm", align="center", spacing=0.9 * u)
    img.alpha_composite(title.rotate(90, expand=True), (round(1.4 * u), round(top - 2.5 * u)))
    if energy:
        low, high = np.floor(np.nanmin(energy.y)), np.ceil(np.nanmax(energy.y))
    n = values.shape[1]
    x = left + (right - left) * np.arange(n) / max(1, n - 1)
    y = lambda v: top + plot * (high - np.asarray(v)) / (high - low)
    step = max(1, int(np.ceil((high - low) / 3)))
    for v in range(int(low), int(high) + 1, step):
        pen.line([left, y(v), right, y(v)], GRID, max(1, round(0.12 * u)))
        pen.text((left - 2.2 * u, y(v)), str(v), INK, small, anchor="rm")
    fits = min(1, (right - 6 * u - 1.5 * u - value.getlength("00.00 \u00c5")) / max(large.getlength(name) for name, *_ in rows))
    line = round(0.6 * u)
    lines = Image.new("RGBA", img.size, (255, 255, 255, 0))
    draw, dots = ImageDraw.Draw(lines), []
    if energy:
        along = lambda v: left + (right - left) * (v - energy.x[0]) / (energy.x[-1] - energy.x[0])
        points = list(zip(along(energy.x), y(energy.y)))
        for a, b in zip(points, points[1:]):
            if np.isfinite([a, b]).all():
                draw.line([a, b], INK, line)
                draw.ellipse([b[0] - line / 2, b[1] - line / 2, b[0] + line / 2, b[1] + line / 2], INK)
        now = float(values[0][told])  # as written
        if energy.x[0] - np.diff(energy.x).max() < now < energy.x[-1] + np.diff(energy.x).max() and np.isfinite(e := np.interp(now, energy.x, energy.y)):
            dots.append(((along(np.clip(now, energy.x[0], energy.x[-1])), float(y(e))), rows[0][2]))
        for v in range(int(np.ceil(energy.x[0])), int(energy.x[-1]) + 1):
            pen.text((along(v), top + plot + 2.4 * u), str(v), INK, small, anchor="mm")
    for k, (name, v, color) in enumerate(rows):
        pale = tuple(round(255 - 0.35 * (255 - c)) for c in color)
        if not energy:
            draw.line(list(zip(x, y(v))), pale, line)  # what is still to come
            now = np.arange(n) <= moment
            done = [*zip(x[now], y(v)[now]), (left + (right - left) * moment / max(1, n - 1), float(np.interp(moment, np.arange(n), y(v))))]
            draw.line(done, color, line)
            dots.append((done[-1], color))
        r = 1.1 * u
        mid = (4.2 + 5 * k) * u
        pen.ellipse([3.4 * u - r, mid - r, 3.4 * u + r, mid + r], color)
        pen.text((6 * u, mid), name, INK, ImageFont.truetype(FONT, int(3.6 * u * fits)), anchor="lm")
        pen.text((right, mid), f"{v[told]:.2f} \u00c5", INK, value, anchor="rm")
    box = (0, round(top - line), img.width, round(top + plot + line))  # nothing is drawn above the scale
    img.alpha_composite(lines.crop(box), box[:2])
    for at, color in dots:
        if energy:  # down to the length it is at
            pen.line([at[0], at[1], at[0], top + plot], color, max(1, round(0.25 * u)))
        if at[1] >= top - line:
            pen.ellipse([at[0] - 1.45 * r, at[1] - 1.45 * r, at[0] + 1.45 * r, at[1] + 1.45 * r], (255, 255, 255, 255))
            pen.ellipse([at[0] - r, at[1] - r, at[0] + r, at[1] + r], color)
    if energy:
        pen.text(((left + right) / 2, top + plot + 6.2 * u), f"{_between(s, inter)} (\u00c5)", INK, small, anchor="mm")
    else:
        pen.text((left, top + plot + 5 * u), f"Frame {s.motion.frames[told] + 1} of {s.motion.frames[-1] + 1}", QUIET, small, anchor="lm")
    return img.resize((img.width // FINE, img.height // FINE), Image.LANCZOS)
