"""Is the film right? Camera data and pictures only; no PyMOL here."""
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

from ..film.camera import WIDE
from ..film.timeline import FPS, build_film, in_frame, spans, story
from ..render.sizes import aspect

MAX_JUMP = 8.0      # degrees between two frames
MAX_SPEED = 25.0    # degrees per second
MIN_SIZE = 0.10     # of the frame, in close-up
SMALL = 5           # a ligand of fewer atoms, such as a metal ion, is always small
MIN_VISIBLE = 0.6
EVERY = 15          # frames between two visibility checks
ROUNDS = 3


@dataclass(frozen=True)
class Finding:
    check: str  # jump, speed, frame, size, visible, flicker
    frame: int
    message: str
    fixed: bool = False


def check_camera(scenes, ligand_xyz, at=None, wide_by=WIDE):
    """`at`: moment -> coordinates of the ligand, if it moves."""
    out = []
    R = np.array([s.camera.rotation for s in scenes])
    step = np.degrees(np.arccos(np.clip((np.einsum("kij,kij->k", R[1:], R[:-1]) - 1) / 2, -1, 1)))
    jumps = np.flatnonzero(step > MAX_JUMP)
    out += [Finding("jump", scenes[k + 1].index, f"The camera jumps by {step[k]:.0f} degrees.") for k in jumps]
    calm = np.where(step > MAX_JUMP, 0, step) * FPS
    if len(calm) and calm.max() > MAX_SPEED:
        k = int(calm.argmax())
        out.append(Finding("speed", scenes[k + 1].index, f"The camera turns at {calm[k]:.0f} degrees per second; {MAX_SPEED:.0f} is the limit."))
    close = spans(story(scenes))["interactions"][0]
    end = spans(story(scenes))["orbit"][0] if scenes[-1].opacity.get("reference") else None  # then the camera makes room for both ligands
    on = [s.camera.to_screen(at(s.moment) if at else ligand_xyz) for s in scenes]
    outside = [k for k, p in enumerate(on) if not scenes[k].closer and not (at and scenes[k].closing) and (  # the closing card goes close to a new bond
               (np.abs(p[:, 0]) > wide_by).any() or (np.abs(p[:, 1]) > 1).any())]
    if outside:
        out.append(Finding("frame", scenes[outside[0]].index, f"The ligand leaves the picture in {len(outside)} frames."))
    size = [max(np.ptp(p[:, 0]) / (2 * wide_by), np.ptp(p[:, 1]) / 2) for p in on[close:end]]
    if len(ligand_xyz) >= SMALL and size and min(size) < MIN_SIZE:
        k = int(np.argmin(size))
        out.append(Finding("size", scenes[close + k].index, f"The ligand fills only {size[k]:.0%} of the picture."))
    return out


def check_visibility(scenes, renderer):
    """From the end of the approach on. One finding, for the worst frame."""
    first = spans(story(scenes))["interactions"][0]
    seen = [(renderer.visible_fraction(s), s.index) for s in scenes[first::EVERY]]
    worst, frame = min(seen)
    if worst >= MIN_VISIBLE:
        return []
    return [Finding("visible", frame, f"Only {100 * worst:.0f} % of the ligand can be seen.")]


def check_flicker(paths, stop=lambda: False):
    """Frames that differ from both neighbours while the neighbours agree. `frame` is the position in `paths`."""
    def small(p):
        with Image.open(p) as im:
            return np.asarray(im.convert("L").resize((480, 270), Image.BILINEAR), np.int16)

    out = []
    last = [small(p) for p in paths[:2]]
    for k in range(1, len(paths) - 1):
        if stop():
            break
        last.append(small(paths[k + 1]))
        a, b, c = last
        d1, d2, across = (float(np.abs(x - y).mean()) for x, y in ((a, b), (b, c), (a, c)))
        if min(d1, d2) > 3 * across and min(d1, d2) > 1.0:
            out.append(Finding("flicker", k, f"Frame {k} flickers."))
        last.pop(0)
    return out


def review(project, renderer, loaded=None):
    """The project with the first automatic view that passes, and what was found. The user's own view is never changed."""
    loaded = loaded or project.load()
    s, lig, _ = loaded
    rounds = []
    for k in range(1 if project.user_view is not None else ROUNDS):
        p = project if k == 0 else replace(project, view_index=project.view_index + k)
        film = build_film(p, loaded, getattr(renderer, "reference", None))
        own = in_frame(s, lig, loaded[2])
        found = check_camera(film, s.xyz[own], (lambda m: s.motion.at(m)[own]) if s.motion else None, aspect(p.shape)) + check_visibility(film, renderer)
        rounds.append((p, found))
        if not found:
            return p, [replace(f, fixed=True) for _, fs in rounds for f in fs]
    return min(rounds, key=lambda r: len(r[1]))  # the first of the least bad ones
