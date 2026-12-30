"""Several docked poses in one picture, all seen from the same side."""
import os
import re
import tempfile
from collections import Counter
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..film.camera import blockers, holding
from ..film.scene import settled
from ..film.timeline import _bonded, build_film
from ..model.structure import LoadError, load
from .chart import FONT, GRID, INK, QUIET
from .pymol_renderer import PymolRenderer

PANEL = 1000, 760  # pixels
MOST = 9
HEAD, GAP = 130, 30
ZOOM = 1.6  # the camera goes this much further away to keep all poses where they are; beyond that each is in the middle
ONE = dict(metal="metal bond", covalent="covalent bond", hbond="hydrogen bond", salt_bridge="salt bridge", pi_stack="pi stacking", cation_pi="cation and ring", halogen="halogen bond", hydrophobic="hydrophobic contact")


def pose_name(path):
    """Pose 3 for run_pose3_complex.pdb; else the name of the file."""
    stem = os.path.basename(path).split(".")[0]
    found = re.search(r"pose[_-]?(\d+)", stem, re.IGNORECASE)
    return f"Pose {int(found[1])}" if found else stem


def in_order(paths):
    return sorted(paths, key=lambda p: [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", os.path.basename(p))])


def counted(inter):
    n = Counter(x.kind for x in inter if "of the ligand" not in x.residue)
    many = lambda k: ONE[k] + ("s" if n[k] > 1 and k not in ("pi_stack", "cation_pi") else "")
    return ", ".join(f"{n[k]} {many(k)}" for k in ONE if n[k]) or "no contacts"


def _project(project, path):
    """The pose in its own complex, or, if the file holds only the ligand, in the structure of the project."""
    whole = np.isin(load(path).kind, ["protein", "nucleic", "lipid"]).any()
    p = replace(project, trajectory_path="", reference_path="", energy_path="", hidden=set(), picked=set(), user_view=None, view_index=0, altloc="", ligand_label="", shape="wide")
    return replace(p, structure_path=path, pose_path="") if whole else replace(p, pose_path=path)


def poses(project, paths, target):
    if not 2 <= len(paths) <= MOST:
        raise LoadError(f"Choose from 2 to {MOST} poses.")
    paths = in_order(paths)
    projects = [_project(project, p) for p in paths]
    loaded = []
    for p in projects:
        found = [x.label for x in p.read()[1]]
        same = project.ligand_label if project.ligand_label in found else ""  # a cofactor must not take its place
        loaded.append(replace(p, ligand_label=same).load())
    ligands = [s.xyz[list(lig.atoms)] for s, lig, _ in loaded]
    films = [build_film(p, x) for p, x in zip(projects, loaded)]
    first = films[0][-1].camera
    center, distance = holding([first], np.vstack(ligands), center=np.vstack(ligands).mean(0))
    together = distance < ZOOM * first.distance
    columns = len(paths) if len(paths) < 4 else 2 if len(paths) == 4 else 3
    rows = -(-len(paths) // columns)
    img = Image.new("RGB", (columns * (PANEL[0] + GAP) + GAP, rows * (PANEL[1] + HEAD + GAP) + GAP), "white")
    pen, bold, small = ImageDraw.Draw(img), ImageFont.truetype(FONT.replace("Medium", "Bold"), 44), ImageFont.truetype(FONT, 32)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(target))) as tmp:
        for k, (p, (s, lig, inter), film) in enumerate(zip(projects, loaded, films)):
            cam = replace(first, center=center, distance=max(distance, first.distance)) if together else replace(first, center=ligands[k].mean(0))
            scene = replace(settled(film[-1]), camera=cam, faded=frozenset(blockers(s, lig, inter, [cam]) - _bonded(s, lig, inter)), interactions=dict.fromkeys(range(len(inter)), 1.0))
            PymolRenderer(s, lig, inter, "final", 0, PANEL, looks=(p.protein_look, p.ligand_look, p.ligand_color)).draw(scene, f"{tmp}/pose.png")
            x, y = GAP + k % columns * (PANEL[0] + GAP), GAP + k // columns * (PANEL[1] + HEAD + GAP)
            pen.text((x, y), pose_name(paths[k]), INK, bold)
            text = counted(inter)
            size = min(1, PANEL[0] / small.getlength(text))
            pen.text((x, y + 66), text, QUIET, small if size == 1 else ImageFont.truetype(FONT, int(32 * size)))
            with Image.open(f"{tmp}/pose.png") as panel:
                img.paste(panel, (x, y + HEAD))
            pen.rectangle([x, y + HEAD, x + PANEL[0] - 1, y + HEAD + PANEL[1] - 1], outline=GRID, width=2)
    img.save(target, "PNG", dpi=(300, 300))
