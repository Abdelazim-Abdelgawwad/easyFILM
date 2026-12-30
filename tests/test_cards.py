"""The title over the first seconds and the closing card."""
from dataclasses import replace

import numpy as np
import pytest
import test_trajectory
from PIL import Image

from easyfilm.check.checks import check_camera
from easyfilm.cli import main
from easyfilm.film.timeline import CLOSING, FPS, build_film, frames_of, spans, story, with_contacts, with_look
from easyfilm.model.structure import LoadError
from easyfilm.project import Project
from easyfilm.render.cards import Cards, found
from easyfilm.render.sizes import SHAPES, film_size

run = test_trajectory.run  # the fixture
PDB = "tests/data/3FXZ.pdb"


@pytest.fixture(scope="module")
def loaded():
    return Project(PDB).load()


def same(a, b):
    """PyMOL rounds a few edge pixels differently in each run: up to 7 of 255 in 170 of 230 000 when the computer is busy."""
    off = np.abs(a.astype(int) - b).max(2)
    return off.max() <= 10 and (off > 0).sum() < 600


def dark(img):
    """Where the letters are: (left, top, right, bottom)"""
    return img.getchannel("A").getbbox()


def test_without_words_the_film_is_the_same(loaded):
    p = Project(PDB)
    film = build_film(p, loaded)
    assert len(film) == frames_of(p) == story(film) == 600 and not any(x.title or x.closing for x in film)
    assert Cards(p, *loaded).layers(film[0], (640, 360)) == Cards(p, *loaded).layers(film[-1], (640, 360)) == []


def test_the_title_goes_before_the_camera_moves_in(loaded):
    plain, film = build_film(Project(PDB), loaded), build_film(Project(PDB, title="A kinase"), loaded)
    a, b = spans(600)["approach"]
    assert film[0].title == 1 and film[a].title == 0 and len(film) == 600
    y = [x[0].camera.to_screen(loaded[0].xyz)[:, 1].max() for x in (film, plain)]
    assert y[0] < y[1] - 0.1  # room for the words
    assert np.allclose(film[b].camera.center, plain[b].camera.center) and film[b].camera.distance == plain[b].camera.distance


@pytest.mark.parametrize("shape", SHAPES)
def test_the_closing_card_follows_the_film_without_a_jump(loaded, shape):
    p = Project(PDB, closing=True, shape=shape)
    film = build_film(p, loaded)
    n = story(film)
    assert (n, len(film)) == (600, 600 + CLOSING * FPS) and len(film) == frames_of(p) and [x.index for x in film] == list(range(len(film)))
    assert film[n - 1].closing == 0 < film[n].closing < 0.05 and film[-1].closing == 1
    assert not check_camera(film, loaded[0].xyz[list(loaded[1].atoms)], wide_by=SHAPES[shape][0] / SHAPES[shape][1])
    size = film_size("draft", shape)
    words = Cards(replace(p, author="Me", group="Somewhere"), *loaded).layers(film[-1], size)[0][0]
    left, top, right, bottom = dark(words)
    assert left > 0 and top > 0 and right < size[0] and bottom < size[1]
    at = film[-1].camera.to_screen(loaded[0].xyz[list(loaded[1].atoms)])[:, :2] * [size[1] / 2, -size[1] / 2] + np.array(size) / 2
    assert at[:, 0].min() > right or at[:, 1].max() < top  # the ligand is beside the words, not under them
    ends = film[-1].camera.to_screen(loaded[0].xyz[[i for x in loaded[2] for i in x.target_atoms]])[:, :2] * [size[1] / 2, -size[1] / 2] + np.array(size) / 2
    assert (ends > 0).all() and (ends < size).all()  # what holds it is in the picture too
    way = [np.linalg.norm(x.camera.center - film[n - 1].camera.center) for x in film[n:]]
    assert all(x.closing < 0.1 for x, d in zip(film[n:], way) if d < 0.3 * way[-1])  # first the room, then the words
    assert len(with_look(film, "surface")) == len(film) and with_contacts(film, loaded[0], loaded[2], [0])[-1].interactions == {0: 1.0}


def test_it_says_what_holds_the_ligand(loaded):
    heading, rows = found(*loaded, [0, 1, 2, 3, 4, 5, 6])
    assert heading == "What holds the ligand"
    assert [(a, b) for _, a, b in rows] == [("4 hydrogen bonds", "LEU347 ×2, GLU345, GLY350"), ("3 hydrophobic contacts", "LEU396, TYR346, ALA297")]
    assert found(*loaded, [0])[1][0][1:] == ("1 hydrogen bond", "LEU347")


def test_a_reaction_says_which_bond_forms_and_which_breaks(run):
    s, lig, inter = run.load()
    heading, rows = found(s, lig, inter, range(len(inter)))
    assert heading == "What happened" and any("forms" in a or "breaks" in a for _, a, _ in rows)
    assert all(b.count("Å") == 1 and " to " in b for _, _, b in rows)


def test_a_trajectory_without_a_reaction_says_how_often(run):
    s, lig, inter = run.load()
    s = replace(s, motion=replace(s.motion, tracks=tuple(np.ones_like(x) for x in s.motion.tracks)))
    heading, rows = found(s, lig, inter, range(len(inter)))
    assert heading == "What holds the ligand" and all(b.endswith("% of the frames") for _, _, b in rows)


def test_the_user_chooses_the_words(loaded):
    p, size = Project(PDB, closing=True), (640, 360)
    last = build_film(p, loaded)[-1]
    draw = lambda **k: np.asarray(Cards(replace(p, **k), *loaded).layers(last, size)[0][0])
    seen = [draw(), draw(heading="Thank you"), draw(author="Me"), draw(group="Us"), draw(show_found=False), draw(made_with=False)]
    assert all((a != b).any() for k, a in enumerate(seen) for b in seen[:k])


def test_long_words_and_greek_letters_fit():
    p = Project(PDB, title="Binding of a dinuclear platinum complex to DNA topoisomerase IIβ in the presence of magnesium")
    film = build_film(p)
    for shape in SHAPES:
        size = film_size("draft", shape)
        words = Cards(p, *p.load()).layers(film[0], size)[0][0]
        assert dark(words)[2] < size[0] and dark(words)[3] < 0.35 * size[1]


def test_what_cannot_be_written_is_refused(tmp_path):
    p = Project(PDB, title="A" * 200)
    p.save(tmp_path / "p.json")
    with pytest.raises(LoadError, match="title"):
        Project.open(tmp_path / "p.json")
    p = Project(PDB, title="IIβ", closing=True, author="Me", show_found=False)
    p.save(tmp_path / "p.json")
    assert Project.open(tmp_path / "p.json").words() == p.words()


def test_the_film_has_both_cards(tmp_path):
    from easyfilm.render.job import RenderJob
    p = Project(PDB, title="A kinase", closing=True)
    n = frames_of(p)
    pictures = []
    for x in (p, Project(PDB)):
        job = RenderJob(x, tmp_path, "draft", frames=[0, 599] if x.title == "" else [0, n - 1], review=False, keep_frames=True)
        job.start()
        assert job.wait(200).ok
        pictures.append([np.asarray(Image.open(f"{job.frame_dir}/{job._name(k)}").convert("L"), int) for k in job.frames])
    corner = np.s_[15:60, 20:200]
    assert pictures[0][0][corner].min() < 60 < 200 < pictures[1][0][corner].min()
    assert pictures[0][1][80:120, 30:250].min() < 60


def test_the_command_line_sets_them(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr("easyfilm.cli.film", lambda project, *a: seen.append(project))
    assert main(["make", PDB, "--title", "T", "--subtitle", "S", "--author", "Me", "--group", "Us", "--no-made-with", "-o", str(tmp_path)]) == 0
    assert (seen[0].title, seen[0].subtitle, seen[0].closing, seen[0].author, seen[0].group, seen[0].show_found, seen[0].made_with) == ("T", "S", True, "Me", "Us", True, False)
    main(["make", PDB, "-o", str(tmp_path)])
    assert not seen[1].closing


def test_behind_the_closing_words_the_protein_fades_and_the_ligand_does_not(loaded, tmp_path):
    from easyfilm.render.pymol_renderer import PymolRenderer
    p, size = Project(PDB, closing=True), (640, 360)
    last = build_film(p, loaded)[-1]
    r = PymolRenderer(*loaded, "draft", 4, size)

    def picture(scene):
        r.draw(scene, str(tmp_path / "x.png"))
        return np.asarray(Image.open(tmp_path / "x.png").convert("RGB"), int)
    plain = picture(last)
    r.cards = Cards(p, *loaded)
    card = picture(last)
    red, green, blue = plain.transpose(2, 0, 1)
    ligand = (red > green + 40) & (blue > green + 20)  # violet
    words = np.asarray(r.cards.layers(last, size)[0][0])[..., 3] > 0
    free = ~words & (np.arange(size[0]) > np.flatnonzero(words.any(0))[-1] + 0.05 * size[0])
    assert (ligand & free).sum() > 500 and np.abs(card - plain)[ligand & free].mean() < 3
    beside = free & ~ligand & (np.arange(size[0]) < 0.5 * size[0])
    assert (255 - card[beside]).mean() < 0.5 * (255 - plain[beside]).mean()
    end = np.flatnonzero(words.any(0))[-1] + round(0.02 * size[0])  # where the white under the words ends: nothing is left there to be cut
    edge = np.s_[:, end:end + round(0.03 * size[0])]
    assert (255 - plain[edge]).mean() > 2 and (255 - card[edge]).mean() < 0.1 * (255 - plain[edge]).mean()
    r.cards = None
    assert same(picture(last), plain)  # nothing stays hidden


def test_the_window_shows_the_closing_card_as_the_film_does(loaded):
    """Until the user turns the molecule: then the words stand on white over the live view."""
    from types import SimpleNamespace

    from easyfilm.app.viewer import Viewer
    from easyfilm.render.pymol_renderer import PymolRenderer
    p, size = Project(PDB, closing=True), (640, 360)
    last = build_film(p, loaded)[-1]
    r = PymolRenderer(*loaded, "draft", 4, size)
    r.cards = Cards(p, *loaded)
    r._camera(last)
    shown = []
    v = SimpleNamespace(renderer=r, card=None, devicePixelRatioF=lambda: 1.0, width=lambda: size[0], height=lambda: size[1],
                        chart=SimpleNamespace(width=lambda: shown[-1][0].width), _show_picture=lambda img, at: shown.append((img, at)))
    v._show_chart = lambda scene: Viewer._show_chart(v, scene)
    v._show_chart(last)
    picture, at = shown[-1]
    assert picture.size == size and at == (0, 0)
    assert same(np.asarray(picture.convert("RGB"), int), np.asarray(r.compose(last), int))
    Viewer._uncover(v)
    assert shown[-1][0].width < size[0] and len(shown) == 2
    Viewer._uncover(v)
    assert len(shown) == 2  # once is enough


def ends_on_screen(film, s, inter, moment=None):
    """Where both ends of every contact are on the closing card, in parts of the picture."""
    x = s.motion.at(film[-1].moment) if s.motion else s.xyz
    p = np.array([[x[list(a)].mean(0) for a in (b.ligand_atoms, b.target_atoms)] for b in inter])
    return (film[-1].camera.to_screen(p.reshape(-1, 3))[:, :2] / [16 / 9, 1] + 1) / 2


def test_the_ligand_does_not_cover_a_contact_on_the_closing_card(loaded):
    """In 3FXZ the last turn could leave one behind the complex."""
    from easyfilm.film.timeline import _contact_seen
    s, lig, inter = loaded
    hidden = min(range(len(inter)), key=lambda k: _contact_seen(s, lig, [inter[k]], [build_film(Project(PDB), loaded)[-1].camera])[0, 0])
    first = _contact_seen(s, lig, inter, [build_film(Project(PDB), loaded)[-1].camera])[:, 0]
    last = _contact_seen(s, lig, inter, [build_film(Project(PDB, closing=True), loaded)[-1].camera])[:, 0]
    assert last.min() >= first.min() - 0.05 and last.mean() >= first.mean() - 0.05 and last[hidden] > 0.3


def test_a_contact_behind_the_ligand_is_turned_into_view(loaded):
    from easyfilm.film.timeline import _contact_seen, _held, _to_contacts
    from easyfilm.film.camera import turned
    s, lig, inter = loaded
    one = [x for x in inter if x.kind == "hydrophobic"][:1]
    a, b = (s.xyz[list(t)].mean(0) for t in (one[0].ligand_atoms, one[0].target_atoms))
    d = (a - b) / np.linalg.norm(a - b)  # seen along the contact, from the side of the ligand
    x = np.cross(d, [0.3, 0.5, 0.8])
    x /= np.linalg.norm(x)
    last = build_film(Project(PDB), loaded)[-1]
    last = replace(last, camera=replace(last.camera, rotation=np.array([x, np.cross(d, x), d])))
    look = _to_contacts(s, lig, one, last, _held(s, lig, one, None, None), 16 / 9)
    seen = _contact_seen(s, lig, one, [last.camera, turned(last.camera, *look)])[0]
    assert seen[0] < 0.2 and seen[1] > seen[0] + 0.3 and np.hypot(*look) <= 36.01


def test_contacts_beside_the_words_are_not_faded(loaded):
    p, size = Project(PDB, closing=True), (640, 360)
    film = build_film(p, loaded)
    close = np.asarray(Cards(p, *loaded).fades(film[-1], size)[1])[0] / 255
    at = ends_on_screen(film, loaded[0], loaded[2])
    assert (at > 0).all() and (at < 1).all() and close[(at[:, 0] * size[0]).astype(int)].max() < 0.1


def test_in_a_trajectory_the_contacts_stay_beside_the_words_too(loaded):
    from easyfilm.model.trajectory import Motion
    s, lig, inter = loaded
    still = replace(s, motion=Motion(np.repeat(s.xyz[None], 60, 0), np.arange(60), ((),) * 60, {}, (np.ones(60),) * len(inter), (None,) * len(inter)))
    at = ends_on_screen(build_film(Project(PDB, closing=True), (still, lig, inter)), still, inter)
    assert at[:, 0].min() > 0.48 and at.max() < 1 and at[:, 1].min() > 0
