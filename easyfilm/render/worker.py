"""Runs in its own process, because PyMOL is global and the window has its own.
python -m easyfilm.render.worker review PROJECT RESULT
python -m easyfilm.render.worker picture PROJECT PNG WIDTHxHEIGHT FRAME CAMERA NAMES
python -m easyfilm.render.worker summary PROJECT PNG
python -m easyfilm.render.worker diagram PROJECT FILE [FILE ...]
python -m easyfilm.render.worker poses PROJECT PNG POSE POSE [POSE ...]
python -m easyfilm.render.worker draw PROJECT FRAME_DIR QUALITY WIDTHxHEIGHT THREADS FRAME [FRAME ...]"""
import ctypes
import json
import os
import signal
import sys
from dataclasses import replace

import numpy as np
from PIL import Image


def main(task, project_path, target, *rest):
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG: do not outlive the program that started us
    os.nice(10)  # the window, and the rest of the computer, come first
    from ..check.checks import review
    from ..film.scene import Camera, settled
    from ..film.timeline import build_film
    from ..project import Project
    project = Project.open(project_path)
    if task == "diagram":
        from .diagram import diagram
        s, lig, inter = project.load()
        return diagram(s, lig, inter, project.shown(s, inter), target, *rest)
    if task == "poses":
        from .poses import poses
        return poses(project, rest, target)
    from .cards import Cards
    from .pymol_renderer import PymolRenderer
    from .sizes import film_size
    if task == "summary":
        from .summary import summary
        return summary(project, target)
    loaded = project.load()
    reference = project.load_reference(*loaded[:2])
    energy = project.load_energy(loaded[0], loaded[2])
    looks = project.protein_look, project.ligand_look, project.ligand_color
    if task == "review":
        better, found = review(project, PymolRenderer(*loaded, "draft", size=film_size("draft", project.shape), reference=reference, looks=looks), loaded)
        with open(target, "w") as f:
            json.dump(dict(view_index=better.view_index, findings=[vars(x) for x in found]), f)
        return
    if task == "picture":
        size, frame, camera, names = rest
        cam = json.loads(camera)
        scene = replace(settled(build_film(project, loaded, reference)[int(frame)]), camera=Camera(np.array(cam["rotation"]), np.array(cam["center"]), cam["distance"]))
        renderer = PymolRenderer(*loaded, "final", 0, tuple(map(int, size.split("x"))), reference, project.show_rmsd, looks, project.show_distance, project.ligand_name, energy)
        renderer.cards = Cards(project, *loaded, reference)
        renderer.draw(scene, target, names == "names")
        with Image.open(target) as im:
            im.save(target, dpi=(300, 300))
        return
    quality, size, threads, *frames = rest
    renderer = PymolRenderer(*loaded, quality, int(threads), tuple(map(int, size.split("x"))), reference, project.show_rmsd, looks, project.show_distance, project.ligand_name, energy)
    renderer.cards = Cards(project, *loaded, reference)
    film = build_film(project, loaded, reference)
    for k in map(int, frames):
        renderer.draw(film[k], os.path.join(target, f"f{k:05d}.png"))


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except Exception as e:  # the last line of stderr is what the user sees
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
