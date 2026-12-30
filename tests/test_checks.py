from dataclasses import replace
from functools import lru_cache

import numpy as np
from PIL import Image

from easyfilm.check.checks import check_camera, check_flicker, check_visibility, review
from easyfilm.film.camera import turned
from easyfilm.film.scene import Camera
from easyfilm.film.timeline import build_film
from easyfilm.project import Project


@lru_cache
def data():
    p = Project("tests/data/3FXZ.pdb")
    loaded = p.load()
    return p, loaded, build_film(p, loaded), loaded[0].xyz[list(loaded[1].atoms)]


class Eye:
    """Stands in for the renderer: says how visible the ligand is."""
    def __init__(self, rule):
        self.rule, self.asked = rule, []

    def visible_fraction(self, scene):
        self.asked.append(scene.index)
        return self.rule(scene)


def names(findings):
    return {f.check for f in findings}


def test_good_film_has_no_findings():
    _, _, film, lig = data()
    assert check_camera(film, lig) == []


def test_camera_jump():
    _, _, film, lig = data()
    bad = film[:300] + [replace(s, camera=turned(s.camera, 20)) for s in film[300:]]
    found = check_camera(bad, lig)
    assert [f.frame for f in found if f.check == "jump"] == [300]


def test_camera_too_fast():
    _, _, film, lig = data()
    bad = [replace(s, camera=turned(film[300].camera, k)) for k, s in enumerate(film[:60])]  # 30 degrees per second
    assert names(check_camera(bad, lig)) == {"speed"}


def test_ligand_outside_the_frame():
    _, _, film, lig = data()
    off = lambda c: Camera(c.rotation, c.center + 30 * c.rotation[0], c.distance)
    bad = [replace(s, camera=off(s.camera)) for s in film]
    assert "frame" in names(check_camera(bad, lig))


def test_ligand_too_small_in_close_up():
    _, _, film, lig = data()
    bad = [replace(s, camera=replace(s.camera, distance=400.0)) for s in film]
    assert "size" in names(check_camera(bad, lig))


def test_hidden_ligand_is_found_once_with_its_worst_frame():
    _, _, film, _ = data()
    eye = Eye(lambda s: 0.2 if s.index == 420 else 0.4 if s.index > 400 else 0.9)
    found = check_visibility(film, eye)
    assert [(f.check, f.frame) for f in found] == [("visible", 420)] and "20 %" in found[0].message
    assert min(eye.asked) >= 270 and np.diff(eye.asked).max() <= 15


def frames(tmp_path, levels):
    paths = []
    for k, v in enumerate(levels):
        paths.append(str(tmp_path / f"{k}.png"))
        Image.fromarray(np.full((90, 160, 3), v, np.uint8)).save(paths[-1])
    return paths


def test_flicker(tmp_path):
    one_bright = [120] * 5 + [126] + [120] * 5
    assert [(f.check, f.frame) for f in check_flicker(frames(tmp_path, one_bright))] == [("flicker", 5)]
    assert check_flicker(frames(tmp_path, range(100, 140, 4))) == []  # a steady fade
    assert check_flicker(frames(tmp_path, [120] * 6 + [160] * 6)) == []  # something new that stays


def test_review_takes_the_next_view():
    p, loaded, film, _ = data()
    eye = Eye(lambda s: 0.1 if s.faded == film[450].faded else 0.95)  # hidden in every frame of the first view
    better, found = review(p, eye, loaded)
    assert better.view_index == 1 and p.view_index == 0
    assert [(f.check, f.fixed) for f in found] == [("visible", True)]


def test_review_gives_up_after_three_rounds_and_keeps_the_best():
    p, loaded, *_ = data()
    eye = Eye(lambda s: 0.3)
    better, found = review(p, eye, loaded)
    assert not found[-1].fixed and better.view_index == 0


def test_review_never_changes_the_users_view():
    p, loaded, film, _ = data()
    mine = replace(p, user_view=film[450].camera)
    same, found = review(mine, Eye(lambda s: 0.1), loaded)
    assert same == mine and [(f.check, f.fixed) for f in found] == [("visible", False)]


def test_real_film_passes_the_real_check():
    from easyfilm.render.pymol_renderer import PymolRenderer
    p, loaded, film, _ = data()
    r = PymolRenderer(*loaded, "draft", threads=4)
    assert check_visibility(film, r) == []
