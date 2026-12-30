"""Which residues hold the ligand over a trajectory, in one picture. No PyMOL, so the window draws it itself."""
import os

import numpy as np
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from ..model.interactions import residue_name
from ..model.structure import LoadError
from ..model.trajectory import OFTEN
from .chart import FONT, GRID, INK, QUIET
from .look import INTERACTION_COLORS, KIND_NAMES


def rows(s):
    """[(residue, {kind: samples}, share of the samples with any of them)], the most lasting first."""
    share = {r: len(set().union(*kinds.values())) / len(s.motion.frames) for r, kinds in s.motion.met.items()}
    return [(r, s.motion.met[r], share[r]) for r in sorted(share, key=share.get, reverse=True) if share[r] >= OFTEN]


def told(share):
    if share == 1:
        return "all frames"
    return "over 99% of frames" if share > 0.99 else f"{share:.0%} of frames"


def contacts_over_time(s, lig, path, name=""):
    if not s.motion:
        raise LoadError("Contacts over time need a trajectory.")
    if not (found := rows(s)):
        raise LoadError(f"No residue touches the ligand in {OFTEN:.0%} of the frames or more.")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    font, bold = (lambda size, w=w: font_manager.FontProperties(fname=FONT.replace("Medium", w), size=size) for w in ("Medium", "Bold"))
    ink, quiet, grid = (tuple(v / 255 for v in c) for c in (INK, QUIET, GRID))
    tall = 0.55 * len(found) + 2.2  # inches
    fig = Figure(figsize=(12, tall))
    ax = fig.add_axes([0.1, 0.75 / tall, 0.7, 0.55 * len(found) / tall])
    at = lambda inches: 1 - inches / tall
    fig.text(0.1, at(0.38), f"Contacts of {name or residue_name(s, lig.atoms[0])} during the simulation", fontproperties=bold(15), color=ink)
    fig.text(0.1, at(0.66), "Coloured: the contact is there at that moment. Pale: it is not.", fontproperties=font(10.5), color=quiet)
    fig.text(0.815, at(1.32), "Touches the ligand in", fontproperties=bold(10.5), color=ink)
    f, n = s.motion.frames + 1, len(s.motion.frames)
    edges = np.concatenate([f[:1], (f[1:] + f[:-1]) / 2, f[-1:]])  # each frame looked at stands for those around it
    used = [k for k in KIND_NAMES if any(k in kinds for _, kinds, _ in found)]
    for y, (_, kinds, share) in enumerate(found):
        ax.axhspan(y - 0.4, y + 0.4, color=grid, alpha=0.45, lw=0)
        here = [k for k in used if k in kinds]
        high = 0.8 / len(here)
        for j, k in enumerate(here):
            on = np.diff(np.isin(np.arange(n), list(kinds[k])).astype(int), prepend=0, append=0)
            spans = [(edges[a], edges[b] - edges[a]) for a, b in zip(np.flatnonzero(on > 0), np.flatnonzero(on < 0))]
            ax.broken_barh(spans, (y - 0.4 + high * j, high * 0.93), color=INTERACTION_COLORS[k], lw=0)
        ax.text(1.02, y, told(share), fontproperties=font(11), color=ink, va="center", transform=ax.get_yaxis_transform())
    ax.set(xlim=(edges[0], max(edges[-1], edges[0] + 1)), ylim=(len(found) - 0.5, -0.5))
    ax.set_yticks(range(len(found)), [r for r, *_ in found], fontproperties=font(12), color=ink, va="center")
    for t in ax.get_xticklabels():
        t.set(fontproperties=font(10), color=quiet)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Frame", fontproperties=font(10.5), color=ink)
    fig.legend([Patch(color=INTERACTION_COLORS[k]) for k in used], [KIND_NAMES[k] for k in used], loc="upper left", bbox_to_anchor=(0.095, at(0.76)),
               ncol=len(used), frameon=False, prop=font(10.5), labelcolor=ink, handlelength=1, handleheight=1, borderpad=0, columnspacing=1.6)
    fig.savefig(path, dpi=300, facecolor="white", format="png")
