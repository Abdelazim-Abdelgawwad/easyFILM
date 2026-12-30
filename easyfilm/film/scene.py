"""One film frame as plain data. Any renderer can draw it."""
from dataclasses import dataclass, field, replace

import numpy as np

FIELD_OF_VIEW = 20.0  # degrees, vertical
TAN = float(np.tan(np.radians(FIELD_OF_VIEW / 2)))


@dataclass(frozen=True, eq=False)
class Camera:
    rotation: np.ndarray  # rows: screen x, screen y, towards the viewer
    center: np.ndarray
    distance: float

    def to_screen(self, xyz):
        """x, y in units of half the frame height, and depth towards the viewer from the centre."""
        p = (np.asarray(xyz) - self.center) @ self.rotation.T
        scale = 1 / (TAN * np.maximum(self.distance - p[:, 2], 1e-3))
        return np.column_stack([p[:, 0] * scale, p[:, 1] * scale, p[:, 2]])


def atom_at(camera, xyz, x, y, front, back, reach=0.03):
    """Number of the atom under this point of the screen (units as in to_screen), None if there is none.
    front, back: distances from the viewer between which something is drawn."""
    p = camera.to_screen(xyz)
    away, depth = np.hypot(p[:, 0] - x, p[:, 1] - y), camera.distance - p[:, 2]
    hit = np.flatnonzero((away < reach) & (depth > front) & (depth < back))
    return int(hit[depth[hit].argmin()]) if len(hit) else None


@dataclass(frozen=True, eq=False)
class FrameScene:
    index: int
    camera: Camera
    opacity: dict  # target, surface, residues, ligand, reference (crystal ligand),
    # faded (1: blocking residues are solid, 0: ghosts)
    interactions: dict = field(default_factory=dict)  # number in the interaction list -> opacity
    faded: frozenset = frozenset()  # (chain, resid) of residues that block the view
    front: float | None = None  # nothing nearer to the viewer than this many A before the centre is drawn
    back: float | None = None  # everything further than this many A behind the centre has faded into the haze
    closer: float = 0.0  # 1: the camera is at a bond that forms or breaks, and part of the ligand may be outside
    told: int | None = None  # sample of the trajectory whose distance is written; a number changing 30 times a second cannot be read
    corner: int = 0  # where that is written, see chart.place()
    partners: frozenset | None = None  # (chain, resid) of the residues drawn as sticks; None: of every interaction
    moment: float | None = None  # where in the motion of the structure (trajectory.Motion.at); None: it does not move
    title: float = 0.0  # how much of the title is there
    closing: float = 0.0  # the same of the closing card; above 0 in all its frames, and only there
    flow: float = 0.0  # how many beads the strings of beads have moved on, towards the target


def settled(scene):
    """As the window shows it: things are there or not, and only the film dissolves them."""
    half = lambda d: {k: float(v >= 0.5) for k, v in d.items()}
    return replace(scene, opacity=half(scene.opacity) | dict(surface=scene.opacity["surface"]), interactions=half(scene.interactions))
