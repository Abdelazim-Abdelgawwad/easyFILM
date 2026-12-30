import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from easyfilm.project import Project
from easyfilm.film.timeline import build_film
from easyfilm.model.interactions import contact_key
from easyfilm.render.job import PictureJob, RenderJob

FRAMES = range(440, 450)


def job(out, project=None, **k):
    return RenderJob(project or Project("tests/data/3PTB.pdb"), str(out), "draft", **dict(dict(size=(320, 180), frames=FRAMES, review=False), **k))


def drawn(out):
    return {p.name: p.stat().st_mtime_ns for p in out.glob("frames_*/f?????.png")}  # not the half-written ones


def wait_for(condition, seconds=60):
    end = time.time() + seconds
    while not condition():
        assert time.time() < end, "too slow"
        time.sleep(0.05)


def test_film_file(tmp_path):
    j = job(tmp_path, keep_frames=True)
    j.start()
    r = j.wait()
    assert r.ok, r.error
    assert j.progress() == (10, 10) and r.linkedin is None
    probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", r.mp4]))["streams"][0]
    assert (probe["pix_fmt"], probe["nb_read_frames"], probe["width"], probe["height"]) == ("yuv420p", "10", 320, 180)
    # other settings do not reuse these frames; the same settings do, and a broken picture is drawn again
    old = drawn(tmp_path)
    first = sorted(tmp_path.glob("frames_*/f*.png"))[0]
    first.write_bytes(first.read_bytes()[:500])
    again = job(tmp_path, keep_frames=True)
    again.start()
    assert again.wait().ok
    new = drawn(tmp_path)
    assert {n for n in new if new[n] != old[n]} == {first.name} and first.stat().st_size > 500
    other = job(tmp_path, replace(Project("tests/data/3PTB.pdb"), hidden={"x"}), keep_frames=True)
    assert other.frame_dir != again.frame_dir


def test_killed_worker_is_reported_and_the_rest_is_drawn_next_time(tmp_path):
    j = job(tmp_path, keep_frames=True)
    j.start()
    wait_for(lambda: j.progress()[0] >= 2)
    for p in list(j.processes):
        os.kill(p.pid, signal.SIGKILL)
    r = j.wait()
    assert not r.ok and "again" in r.error
    kept = drawn(tmp_path)
    assert 2 <= len(kept) < 10
    j = job(tmp_path, keep_frames=True)
    j.start()
    assert j.wait().ok
    new = drawn(tmp_path)
    assert len(new) == 10 and all(new[n] == kept[n] for n in kept)


def test_cancel_leaves_no_process(tmp_path):
    j = job(tmp_path)
    j.start()
    wait_for(lambda: j.processes)
    pids = [p.pid for p in j.processes]
    j.cancel()
    r = j.wait()
    assert not r.ok and r.error == "Cancelled."
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    assert not list(tmp_path.glob("*.mp4"))


def test_frames_are_removed_after_success_and_unwritable_folder_is_explained(tmp_path):
    (tmp_path / "file").write_text("")
    j = job(tmp_path / "file" / "sub")
    j.start()
    r = j.wait()
    assert not r.ok and "Not a directory" in r.error
    j = job(tmp_path, frames=range(440, 442))
    j.start()
    assert j.wait().ok and not list(tmp_path.glob("frames_*"))


def test_full_disk_is_refused_before_drawing(tmp_path, monkeypatch):
    import shutil
    monkeypatch.setattr(shutil, "disk_usage", lambda p: (0, 0, 10 ** 6))
    j = job(tmp_path)
    j.start()
    r = j.wait()
    assert not r.ok and "free" in r.error and not drawn(tmp_path)


def run(*args):
    return subprocess.run([sys.executable, "-m", "easyfilm.cli", *args], capture_output=True, text=True)


def test_list(apo_path):
    r = run("list", apo_path)
    assert r.returncode == 1 and r.stderr.strip() == "No ligand found. Choose one with --ligand CHAIN:RESID"
    r = run("list", "tests/data/3PTB.pdb")
    assert r.returncode == 0 and "BEN" in r.stdout and "ASP189" in r.stdout and "inferred" in r.stdout


def test_bad_arguments_are_explained(tmp_path):
    r = run("make", "tests/data/3PTB.pdb", "--length", "3", "--draft", "-o", str(tmp_path))
    assert r.returncode == 1 and "at least 8 s" in r.stderr and "Traceback" not in r.stderr
    r = run("render", str(tmp_path / "none.json"), "-o", str(tmp_path))
    assert r.returncode == 1 and "none.json" in r.stderr and "Traceback" not in r.stderr


def test_a_picture_shows_the_view_and_the_contacts_of_the_window(tmp_path):
    p = Project("tests/data/3PTB.pdb")
    loaded = p.load()
    near = build_film(p, loaded)[420].camera
    turned = replace(near, distance=near.distance * 1.5)

    def picture(name, project=p, camera=near):
        j = PictureJob(project, str(tmp_path / name), camera, 420, (400, 300))
        j.start()
        r = j.wait()
        assert r.ok and r.picture == str(tmp_path / name), r.error
        im = Image.open(r.picture)
        assert im.size == (400, 300) and round(im.info["dpi"][0]) == 300
        return np.asarray(im).astype(int)
    a = picture("a.png")
    for other in (picture("b.png", camera=turned), picture("c.png", replace(p, hidden={contact_key(loaded[0], x) for x in loaded[2]}))):
        assert (np.abs(a - other).max(2) > 20).mean() > 0.001
    j = PictureJob(p, str(tmp_path / "a.png"), near, 420, (400, 300), names=True)
    j.start()
    assert j.wait().ok and (np.abs(a - np.asarray(Image.open(tmp_path / "a.png")).astype(int)).max(2) > 60).mean() > 0.005
    assert sorted(x.name for x in tmp_path.iterdir()) == ["a.png", "b.png", "c.png"]
    j = PictureJob(p, str(tmp_path / "missing" / "d.png"), near, 420, (400, 300))
    j.start()
    assert not j.wait().ok


@pytest.mark.parametrize("sign", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_a_stopped_command_says_so_and_cleans_up(tmp_path, sign):
    p = subprocess.Popen([sys.executable, "-W", "ignore", "-m", "easyfilm.cli", "make", "tests/data/3PTB.pdb", "--draft", "--length", "8", "-o", str(tmp_path)],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
                         preexec_fn=lambda: signal.signal(sign, signal.SIG_DFL))  # tests run in the background of a script ignore Ctrl+C
    assert p.stdout.readline().strip() in ("waiting", "checking")
    time.sleep(1)
    p.send_signal(sign)
    err = p.communicate(timeout=30)[1]
    assert p.returncode == 1 and err.strip().splitlines()[-1] == "Cancelled." and "Traceback" not in err
    assert not [x for x in tmp_path.iterdir() if not x.name.startswith("frames_")]


def test_a_film_that_is_already_being_made_is_refused(tmp_path):
    first, second = job(tmp_path), job(tmp_path)
    first.start()
    wait_for(lambda: first.stage == "drawing" and first.processes)
    second.start()
    r = second.wait()
    assert not r.ok and "already being made" in r.error
    assert first.wait().ok


def test_python_files_and_names_in_the_folder_do_no_harm(tmp_path, monkeypatch):
    data = os.path.abspath("tests/data/3PTB.pdb")
    for name in ("pymol.py", "gemmi.py", "copy.py"):
        (tmp_path / name).write_text("raise RuntimeError('the wrong file')")
    monkeypatch.setenv("PYTHONPATH", os.getcwd())
    monkeypatch.chdir(tmp_path)
    j = job(tmp_path / "in $HOME 'dir' é", Project(data), frames=range(440, 442))
    j.start()
    r = j.wait()
    assert r.ok, r.error


def test_missing_ffmpeg_is_said_before_drawing(tmp_path, monkeypatch):
    monkeypatch.setattr("easyfilm.render.job.shutil.which", lambda *a, **k: None)
    j = job(tmp_path)
    j.start()
    r = j.wait()
    assert not r.ok and "ffmpeg" in r.error and not drawn(tmp_path)


def test_a_film_has_its_project_even_if_the_small_one_fails(tmp_path, monkeypatch):
    def broken(*a):
        raise OSError("disk full")
    monkeypatch.setattr(RenderJob, "_linkedin", broken)
    for _ in range(2):  # and the second try does not make another file
        j = RenderJob(Project("tests/data/3PTB.pdb"), str(tmp_path), "final", (320, 180), range(440, 442), review=False)
        j.start()
        assert "disk full" in j.wait().error
    assert sorted(p.name.split("final")[1] for p in tmp_path.glob("*final*")) == [".mp4", "_interactions.csv", "_project.json"]


def test_colours_of_the_film(tmp_path):
    """Players take HD video for BT.709; the file must be made and marked that way."""
    j = RenderJob(Project("tests/data/3PTB.pdb"), str(tmp_path), "final", (320, 180), range(440, 442), review=False, keep_frames=True)
    j.start()
    r = j.wait()
    assert r.ok, r.error
    with Image.open(sorted(tmp_path.glob("frames_*/f*.png"))[0]) as im:
        want = np.asarray(im).astype(int)
    for film in (r.mp4, r.linkedin):
        probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v", "-show_streams", "-of", "json", film]))["streams"][0]
        assert (probe["color_space"], probe["color_primaries"], probe["color_transfer"]) == ("bt709",) * 3
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", film, "-frames:v", "1", "-vf", "scale=in_color_matrix=bt709", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        got = np.frombuffer(raw, np.uint8).reshape(180, 320, 3).astype(int)
        strong = np.ptp(want, axis=2) > 60
        assert abs((got - want)[strong].mean(0)[1]) < 2  # BT.601 would be 10 off in green


def test_a_very_long_name(tmp_path):
    import shutil
    long = tmp_path / ("a" * 240 + ".pdb")
    shutil.copy("tests/data/3PTB.pdb", long)
    j = job(tmp_path / "out", Project(str(long)), frames=range(440, 442))
    j.start()
    r = j.wait()
    assert r.ok, r.error


def test_strange_values_are_explained(tmp_path):
    (tmp_path / "x.json").write_text('"abc"')
    for args in (["render", str(tmp_path / "x.json")], ["make", "tests/data/3PTB.pdb", "--length", "inf"], ["make", "tests/data/3PTB.pdb", "--length", "nan"]):
        r = run(*args, "--draft", "-o", str(tmp_path / "out"))
        assert r.returncode and r.stderr and "Traceback" not in r.stderr and "NaN" not in r.stderr, r.stderr
