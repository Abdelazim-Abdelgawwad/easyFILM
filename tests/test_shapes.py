"""Films in other shapes, entries by PDB code, and several poses in one picture."""
import io
import urllib.error
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from easyfilm import cli
from easyfilm.check.checks import check_camera
from easyfilm.film.timeline import build_film, close_view, spans
from easyfilm.model import download
from easyfilm.model.structure import LoadError
from easyfilm.project import Project
from easyfilm.render.job import PosesJob, RenderJob
from easyfilm.render.poses import in_order, pose_name
from easyfilm.render.sizes import aspect, film_size


@pytest.mark.parametrize("shape, draft, final", [("wide", (640, 360), (1920, 1080)), ("tall", (360, 640), (1080, 1920)), ("square", (360, 360), (1080, 1080))])
def test_sizes(shape, draft, final):
    assert (film_size("draft", shape), film_size("final", shape)) == (draft, final)


@pytest.mark.parametrize("shape", ["tall", "square"])
@pytest.mark.parametrize("name", ["3FXZ", "5GWI"])
def test_the_ligand_and_the_whole_structure_fit_the_shape(name, shape):
    p = Project(f"tests/data/{name}.pdb", shape=shape)
    s, lig, inter = loaded = p.load()
    film = build_film(p, loaded)
    assert not check_camera(film, s.xyz[list(lig.atoms)], wide_by=aspect(shape))
    ends = np.array([j for x in inter for j in (*x.ligand_atoms, *x.target_atoms)])
    at = np.abs(film[-1].camera.to_screen(s.xyz[ends])[:, :2]) / [aspect(shape), 1]
    assert at.max() < 1
    whole = np.abs(film[0].camera.to_screen(s.xyz[np.isin(s.kind, ["protein", "nucleic"])])[:, :2]) / [aspect(shape), 1]
    assert 0.6 < whole.max() < 1.02


@pytest.mark.parametrize("shape", ["tall", "square"])
@pytest.mark.parametrize("name", ["3FXZ", "5GWI"])
def test_a_view_chosen_in_a_wide_film_is_not_cut_in_another(name, shape):
    p = Project(f"tests/data/{name}.pdb")
    s, lig, inter = loaded = p.load()
    p.user_view = close_view(p, *loaded)
    p.shape = shape
    film = build_film(p, loaded)
    points = np.vstack([s.xyz[list(lig.atoms)], [s.xyz[j] for x in inter for j in x.target_atoms]])
    late = film[spans(len(film))["interactions"][0]:]
    assert max((np.abs(f.camera.to_screen(points)[:, :2]) / [aspect(shape), 1]).max() for f in late[::10]) < 1
    p.shape = "wide"  # and back: exactly the view that was chosen
    assert build_film(p, loaded)[spans(len(film))["orbit"][0]].camera.distance == pytest.approx(close_view(p, *loaded).distance)


def test_a_view_chosen_in_this_shape_is_not_changed():
    p = Project("tests/data/3FXZ.pdb", shape="tall", view_shape="tall")
    loaded = p.load()
    v = close_view(p, *loaded)
    p.user_view = replace(v, distance=0.5 * v.distance)  # a detail, on purpose
    film = build_film(p, loaded)
    assert film[spans(len(film))["orbit"][0]].camera.distance == pytest.approx(0.5 * v.distance, rel=0.05)


def test_a_tall_film(tmp_path):
    j = RenderJob(Project("tests/data/3PTB.pdb", shape="tall"), str(tmp_path), "draft", frames=range(440, 443), review=False)
    j.start()
    r = j.wait()
    assert r.ok, r.error
    assert r.mp4.endswith("_draft_tall.mp4") and j.size == (360, 640)


def test_a_project_with_an_unknown_shape_is_refused(tmp_path):
    p = Project("tests/data/3PTB.pdb")
    p.save(tmp_path / "p.json")
    (tmp_path / "p.json").write_text((tmp_path / "p.json").read_text().replace('"wide"', '"round"'))
    with pytest.raises(LoadError):
        Project.open(str(tmp_path / "p.json"))


def test_an_entry_is_loaded_once(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(download.urllib.request, "urlopen", lambda url, timeout: asked.append(url) or io.BytesIO(b"data_3FXZ"))
    a, b = download.fetch("3fxz", tmp_path), download.fetch("3FXZ ", tmp_path)
    assert a == b == str(tmp_path / "3FXZ.cif") and open(a).read() == "data_3FXZ"
    assert asked == ["https://files.rcsb.org/download/3FXZ.cif"]


@pytest.mark.parametrize("error, told", [(urllib.error.HTTPError("u", 404, "", None, None), "no file for 9ZZZ"), (urllib.error.URLError("no route"), "no route"), (TimeoutError("timed out"), "timed out")])
def test_why_an_entry_cannot_be_loaded(tmp_path, monkeypatch, error, told):
    def fail(url, timeout):
        raise error
    monkeypatch.setattr(download.urllib.request, "urlopen", fail)
    with pytest.raises(LoadError, match=told):
        download.fetch("9zzz", tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("text", ["", "FXZ3", "3FX", "../3FXZ", "3FX/"])
def test_what_is_not_a_code(text, tmp_path):
    with pytest.raises(LoadError, match="not a PDB code"):
        download.fetch(text, tmp_path)


def test_a_file_comes_before_a_code(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "fetch", lambda code: f"/there/{code}.cif")
    assert cli.structure("3FXZ") == "/there/3FXZ.cif" and cli.structure("my.pdb") == "my.pdb"
    (tmp_path / "3FXZ").write_text("")
    assert cli.structure("3FXZ") == "3FXZ"


def test_names_and_order_of_poses():
    assert [pose_name(x) for x in ("a/run_pose3_complex.pdb", "Pose_12.pdb", "crystal.pdb")] == ["Pose 3", "Pose 12", "crystal"]
    assert in_order(["b/p10.pdb", "a/p2.pdb", "p1.pdb"]) == ["p1.pdb", "a/p2.pdb", "b/p10.pdb"]


def ligand_lines(shift=0.0):
    return "".join(l[:30] + f"{float(l[30:38]) + shift:8.3f}" + l[38:] for l in open("tests/data/3PTB.pdb") if l.startswith("HETATM") and l[17:20] == "BEN") + "END\n"


def test_poses_side_by_side(tmp_path):
    """One pose in its own complex, one with only the ligand."""
    whole, alone = tmp_path / "x_pose1.pdb", tmp_path / "x_pose2.pdb"
    whole.write_text(open("tests/data/3PTB.pdb").read())
    alone.write_text(ligand_lines(0.4))
    j = PosesJob(Project("tests/data/3PTB.pdb"), str(tmp_path / "out" / "both.png"), [str(alone), str(whole)])
    (tmp_path / "out").mkdir()
    j.start()
    r = j.wait()
    assert r.ok, r.error
    with Image.open(r.picture) as im:
        assert im.width > 1.8 * im.height and im.info["dpi"][0] == pytest.approx(300, abs=1)


def test_one_pose_is_not_compared(tmp_path):
    j = PosesJob(Project("tests/data/3PTB.pdb"), str(tmp_path / "x.png"), ["tests/data/3PTB.pdb"])
    j.start()
    assert "from 2 to 9" in j.wait().error
