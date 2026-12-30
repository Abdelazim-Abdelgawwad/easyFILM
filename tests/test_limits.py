"""The distances up to which contacts count, chosen by the user."""
import json
from collections import Counter

import pytest
import test_trajectory

from easyfilm.cli import main
from easyfilm.model.cutoffs import FARTHEST, limits
from easyfilm.model.methods import methods
from easyfilm.model.structure import LoadError
from easyfilm.project import Project
from easyfilm.render.job import RenderJob

run = test_trajectory.run  # the fixture
PDB = "tests/data/3FXZ.pdb"


def contacts(**own):
    return Project(PDB, limits=own).load()[2]


def test_only_the_chosen_kind_changes():
    usual, own = contacts(), contacts(hbond=2.8)
    assert own == [x for x in usual if x.kind != "hbond" or x.distance <= 2.8] and len(own) < len(usual)
    assert contacts(hbond=3.5) == usual
    more = contacts(hydrophobic=4.8)
    assert Counter(x.kind for x in more)["hydrophobic"] > Counter(x.kind for x in usual)["hydrophobic"]
    assert max(x.distance for x in more if x.kind == "hydrophobic") > 4.0


@pytest.mark.parametrize("kind", limits())
def test_every_kind_has_its_limit(kind):
    for name in ("3FXZ", "3PTB", "5GWI"):
        near, far = (Project(f"tests/data/{name}.pdb", limits={kind: d}).load()[2] for d in (2.0, FARTHEST))
        assert not [x for x in near if x.kind == kind] and all(x.distance <= FARTHEST for x in far if x.kind == kind)


def test_a_trajectory_uses_them_in_every_frame(run):
    from dataclasses import replace
    few = replace(run, limits=dict(hydrophobic=2.0, hbond=2.0)).load()
    assert {x.kind for x in run.load()[2]} & {"hydrophobic", "hbond"} and not {x.kind for x in few[2]} & {"hydrophobic", "hbond"}


def test_the_text_for_a_paper_says_which_were_chosen():
    p = Project(PDB, limits=dict(hbond=3.2))
    text = methods(p, p.load())
    assert "at most 3.2 Å" in text and text.count("set for this work") == 1 and "usual value of easyFILM is 3.5 Å" in text
    assert "carbon-carbon distances of at most 4.0 Å" in text
    assert "set for this work" not in methods(Project(PDB), Project(PDB).load())


def test_a_project_keeps_them_and_refuses_nonsense(tmp_path):
    path = tmp_path / "p.json"
    Project(PDB, limits=dict(hbond=3.2)).save(path)
    assert Project.open(path).limits == dict(hbond=3.2)
    good = json.loads(path.read_text())
    for bad in (dict(hbond=30), dict(hbond="3"), dict(hbond=float("nan")), dict(hbond=True), dict(metal=3.0), [3.0], None):
        path.write_text(json.dumps(good | dict(limits=bad)))
        with pytest.raises(LoadError):
            Project.open(path)
    good.pop("limits")  # of an earlier version
    path.write_text(json.dumps(good))
    assert Project.open(path).limits == {}


def test_pictures_of_other_limits_are_not_used_again(tmp_path):
    assert RenderJob(Project(PDB), tmp_path, "draft").frame_dir != RenderJob(Project(PDB, limits=dict(hbond=3.0)), tmp_path, "draft").frame_dir


def test_the_command_line_sets_them(tmp_path, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr("easyfilm.cli.film", lambda project, *a: seen.append(project))
    assert main(["make", PDB, "--limit", "hbond=3.0", "--limit", "hydrophobic=3.5", "-o", str(tmp_path)]) == 0
    assert seen[0].limits == dict(hbond=3.0, hydrophobic=3.5)
    main(["list", PDB])
    usual = capsys.readouterr().out
    main(["list", PDB, "--limit", "hbond=2.8"])
    assert usual.count("hbond") > capsys.readouterr().out.count("hbond")
    for bad in ("hbond", "hbond=x", "hbond=99", "bond=3"):
        assert main(["list", PDB, "--limit", bad]) == 1
        assert "hydrophobic" in capsys.readouterr().err  # says what can be written
