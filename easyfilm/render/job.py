"""Draw a film in separate processes and make the mp4. Can be cancelled, and resumes."""
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field, replace

import numpy as np
from PIL import Image

from ..check.checks import Finding, check_flicker
from ..film.timeline import FPS, MIN_LENGTH, frames_of
from ..model.structure import LoadError
from ..project import Project
from ..model.interactions import to_csv
from .sizes import film_size

WORKERS = 3            # with four threads each as fast as six with two, in half the memory
FRAME_BYTES = {"draft": 0.5e6, "final": 4e6}
# players take HD video for BT.709; ffmpeg alone would use BT.601 and not mark the file
BT709 = "scale=out_color_matrix=bt709:out_range=tv,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709"


@dataclass
class JobResult:
    ok: bool
    mp4: str | None = None
    linkedin: str | None = None
    findings: list = field(default_factory=list)
    error: str | None = None
    picture: str | None = None


class _Stop(Exception):
    pass


class RenderJob:
    def __init__(self, project, out_dir, quality, size=None, frames=None, review=True, keep_frames=False):
        self.project, self.out, self.quality = project, os.path.abspath(out_dir), quality
        self.size, self.review, self.keep = size or film_size(quality, project.shape), review, keep_frames
        self.frames = list(frames if frames is not None else range(frames_of(project)))
        self.stage, self.processes, self.result = "waiting", [], None
        self._folder, self._held = (None, None), None
        self._cancelled, self._over = threading.Event(), threading.Event()
        self._lock = threading.RLock()  # a second signal can come while the first one cancels
        self._thread = threading.Thread(target=self._run, daemon=True)

    # ---------- used from outside ----------
    def start(self):
        self._thread.start()

    def cancel(self):
        self._cancelled.set()
        with self._lock:
            for p in self.processes:
                if p.poll() is None:
                    p.terminate()

    def wait(self, timeout=None):
        self._over.wait(timeout)  # not Thread.join: after a signal it takes the thread for finished
        return self.result

    def progress(self):
        """(frames drawn, frames in all)"""
        try:
            names = set(os.listdir(self.frame_dir))
        except OSError:
            names = set()
        return sum(self._name(k) in names for k in self.frames), len(self.frames)

    @property
    def frame_dir(self):
        """Its name depends on everything that changes a picture: the structure, the choices, and this program."""
        p = self.project
        if self._folder[0] is p:
            return self._folder[1]
        seed = hashlib.sha256()
        for path in filter(None, (p.structure_path, p.pose_path, p.reference_path, p.energy_path)):
            with open(path, "rb") as f:
                seed.update(hashlib.sha256(f.read()).digest())
        if p.trajectory_path:  # too large to read for a name
            info = os.stat(p.trajectory_path)
            seed.update(f"{p.trajectory_path} {info.st_size} {info.st_mtime_ns}".encode())
        package = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for part in ("model", "film", "render"):
            for name in sorted(os.listdir(os.path.join(package, part))):
                if name.endswith(".py"):
                    with open(os.path.join(package, part, name), "rb") as f:
                        seed.update(f.read())
        view = p.user_view and [p.user_view.rotation.tolist(), p.user_view.center.tolist(), p.user_view.distance]
        seed.update(json.dumps([self.quality, self.size, p.ligand_label, p.altloc, p.length_s, sorted(p.hidden), view, p.view_index,
                                bool(p.pose_path), bool(p.reference_path), p.reference_ligand, p.show_rmsd, p.protein_look, p.ligand_look, p.ligand_color, sorted(p.picked), p.show_distance, p.ligand_name, bool(p.energy_path), p.shape, p.view_shape, sorted(p.limits.items()), *p.words().values()]).encode())
        folder = os.path.join(self.out, f"frames_{seed.hexdigest()[:12]}")
        self._folder = p, folder
        return folder

    def _stem(self, loaded):
        """STRUCTURE_LIGAND_QUALITY, with a number if that name holds a film made with other choices."""
        s, lig, _ = loaded
        names, sizes = np.unique([f"{s.resname[i]}-{s.chain[i]}{s.resid[i]}" for i in lig.atoms], return_counts=True)
        version = f"-{lig.altloc}" if lig.altloc else ""
        files = "_".join(os.path.basename(x).split(".")[0] for x in (self.project.structure_path, self.project.pose_path) if x)[:80]
        base = os.path.join(self.out, f"{files}_{names[sizes.argmax()]}{version}_{self.quality}" + ("" if self.project.shape == "wide" else f"_{self.project.shape}"))
        for k in range(1, 1000):
            stem = base if k == 1 else f"{base}_{k}"
            if not os.path.exists(f"{stem}.mp4"):
                return stem
            try:
                old = Project.open(f"{stem}_project.json")
            except LoadError:
                continue
            if old.as_dict() == self.project.as_dict():
                return stem
        raise _Stop(f"Too many films named {base}.")

    # ---------- the work ----------
    @staticmethod
    def _name(k):
        return f"f{k:05d}.png"

    def _run(self):
        try:
            self.result = self._work()
        except _Stop as e:
            self.result = JobResult(False, error=str(e))
        except Exception as e:  # shown to the user, never lost in a thread
            self.result = JobResult(False, error=str(e) or type(e).__name__)
        if self._held is not None:
            os.close(self._held)
        self.stage = "done"
        self._over.set()

    def _hold(self, frame_dir):
        """Two jobs must not draw into the same folder. The hold ends with the process, however it ends."""
        self._held = os.open(frame_dir, os.O_RDONLY)
        try:
            fcntl.flock(self._held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise _Stop("This film is already being made, in another window or on the command line.") from None

    def _work(self):
        if self.project.length_s < MIN_LENGTH:
            raise _Stop(f"A film needs at least {MIN_LENGTH:g} s.")
        # it is installed beside Python, also if the environment was not activated
        self.ffmpeg = shutil.which("ffmpeg", path=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
        if not self.ffmpeg:
            raise _Stop("ffmpeg is missing. It comes with the conda environment of easyFILM (environment.yml).")
        os.makedirs(self.out, exist_ok=True)
        loaded = self.project.load()
        found = []
        with tempfile.TemporaryDirectory(dir=self.out) as tmp:
            path = os.path.join(tmp, "project.json")
            self.project.save(path)
            if self.review:
                self.stage = "checking"
                self._processes([["review", path, os.path.join(tmp, "review.json")]])
                with open(os.path.join(tmp, "review.json")) as f:
                    r = json.load(f)
                found = [Finding(**x) for x in r["findings"]]
                self.project = replace(self.project, view_index=r["view_index"])
                self.project.save(path)
            frame_dir = self.frame_dir
            os.makedirs(frame_dir, exist_ok=True)
            self._hold(frame_dir)
            self.stage = "drawing"
            paths = [os.path.join(frame_dir, self._name(k)) for k in self.frames]
            self._draw(path, frame_dir, [k for k, p in zip(self.frames, paths) if not _whole(p, self.size)])
            self.stage = "looking for flicker"
            flicker = check_flicker(paths, self._cancelled.is_set)
            if flicker:
                self._draw(path, frame_dir, [self.frames[f.frame] for f in flicker])
                still = {f.frame for f in check_flicker(paths)}
                found += [replace(f, frame=self.frames[f.frame], message=f"Frame {self.frames[f.frame]} flickers.", fixed=f.frame not in still) for f in flicker]
            self.stage = "making the film"
            stem = self._stem(loaded)
            listing = os.path.join(tmp, "frames.txt")
            with open(listing, "w") as f:
                f.writelines("file '{}'\nduration {:.8f}\n".format(p.replace("'", "'\\''"), 1 / FPS) for p in paths)
            mp4, linkedin = f"{stem}.mp4", None
            self._ffmpeg(tmp, mp4, ["-f", "concat", "-safe", "0", "-r", str(FPS), "-i", listing, "-vf", BT709, "-c:v", "libx264", "-preset", "slow",
                                    "-crf", "14", "-tune", "animation", "-pix_fmt", "yuv420p", "-r", str(FPS), "-an"])
            self.project.save(f"{stem}_project.json")
            to_csv(loaded[0], loaded[2], f"{stem}_interactions.csv")
            if self.quality == "final":
                linkedin = f"{stem}_linkedin.mp4"
                self._linkedin(tmp, mp4, linkedin)
        if not self.keep:
            for p in paths:  # only our own files; the folder goes only if nothing else is in it
                os.remove(p)
            if not os.listdir(frame_dir):
                os.rmdir(frame_dir)
        return JobResult(True, mp4, linkedin, found)

    def _draw(self, project_path, frame_dir, frames):
        if not frames:
            return
        need, free = FRAME_BYTES[self.quality] * len(frames), shutil.disk_usage(self.out)[2]
        if free < need:
            raise _Stop(f"Only {free / 1e9:.1f} GB free in {self.out}; the film needs {need / 1e9:.1f} GB while it is being made.")
        n = min(WORKERS, len(frames))
        threads = max(1, (os.cpu_count() or 1) // n)
        size = "x".join(map(str, self.size))
        self._processes([["draw", project_path, frame_dir, self.quality, size, str(threads), *map(str, frames[w::n])] for w in range(n)])

    def _processes(self, tasks):
        env = dict(os.environ, OMP_NUM_THREADS="1")
        self._run_all([[sys.executable, "-P", "-W", "ignore", "-m", "easyfilm.render.worker", *t] for t in tasks], env)

    def _ffmpeg(self, tmp, target, args):
        part = os.path.join(tmp, "film.mp4")
        self._run_all([[self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error", *args, "-movflags", "+faststart", part]])
        os.replace(part, target)

    def _linkedin(self, tmp, src, target):
        """About 0.75 MB per second, two passes, with a silent sound track for players that expect one."""
        v = ["-c:v", "libx264", "-preset", "slow", "-b:v", "6000k", "-maxrate", "9000k", "-bufsize", "12000k", "-profile:v", "high",
             "-level", "4.1", "-pix_fmt", "yuv420p", "-r", str(FPS), "-passlogfile", os.path.join(tmp, "pass")]
        self._run_all([[self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", src, *v, "-pass", "1", "-an", "-f", "mp4", "/dev/null"]])
        self._ffmpeg(tmp, target, ["-i", src, "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000", *v,
                                   "-pass", "2", "-c:a", "aac", "-b:a", "64k", "-shortest"])

    def _run_all(self, commands, env=None):
        """Run together; if one fails, stop the others."""
        logs = [tempfile.TemporaryFile("w+") for _ in commands]
        with self._lock:
            if self._cancelled.is_set():
                raise _Stop("Cancelled.")
            self.processes = [subprocess.Popen(c, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=f, env=env) for c, f in zip(commands, logs)]
        try:
            waiting = dict(zip(self.processes, logs))
            while waiting:
                for p, log in list(waiting.items()):
                    try:
                        code = p.wait(0.1)
                    except subprocess.TimeoutExpired:
                        continue
                    del waiting[p]
                    if self._cancelled.is_set():
                        raise _Stop("Cancelled.")
                    if code < 0:
                        raise _Stop(f"A helper process was stopped (signal {-code}), perhaps because memory ran out. Start again to go on from here.")
                    if code:
                        log.seek(0)
                        raise _Stop((log.read().strip() or f"{commands[0][0]} failed").splitlines()[-1])
        finally:
            for p in self.processes:
                if p.poll() is None:
                    p.terminate()
                    p.wait()
            for f in logs:
                f.close()


class PictureJob(RenderJob):
    """One picture of what the window shows: this frame, seen from this camera."""
    def __init__(self, project, path, camera, frame, size, names=False):
        super().__init__(project, os.path.dirname(os.path.abspath(path)), "final", size, [frame])
        self.path, self.camera, self.names = path, camera, names

    def progress(self):
        return 0, 1

    def _work(self):
        self.stage = "drawing the picture"
        with tempfile.TemporaryDirectory(dir=self.out) as tmp:
            project, part = os.path.join(tmp, "project.json"), os.path.join(tmp, "picture" + os.path.splitext(self.path)[1])
            self.project.save(project)
            self._processes([self._task(project, part)])
            os.replace(part, self.path)
        return JobResult(True, picture=self.path)

    def _task(self, project, part):
        c = self.camera
        camera = json.dumps(dict(rotation=c.rotation.tolist(), center=c.center.tolist(), distance=c.distance))
        return ["picture", project, part, "x".join(map(str, self.size)), str(self.frames[0]), camera, "names" if self.names else "plain"]


class SummaryJob(PictureJob):
    """One picture of a reaction: before, during, after, and the lengths of the bonds."""
    def __init__(self, project, path):
        super().__init__(project, path, None, 0, None)

    def _task(self, project, part):
        return ["summary", project, part]


class DiagramJob(PictureJob):
    """The ligand and its contacts as a flat drawing: png, pdf or svg, by the end of the name. more: the same drawing in other files"""
    def __init__(self, project, path, *more):
        super().__init__(project, path, None, 0, None)
        self.more = [os.path.abspath(p) for p in more]

    def _task(self, project, part):
        return ["diagram", project, part, *self.more]


class PosesJob(PictureJob):
    """Several docked poses side by side. poses: files, each with a complex or only with the ligand"""
    def __init__(self, project, path, poses):
        super().__init__(project, path, None, 0, None)
        self.poses = [os.path.abspath(p) for p in poses]

    def _task(self, project, part):
        return ["poses", project, part, *self.poses]


def _whole(path, size):
    try:
        with Image.open(path) as im:
            im.load()
            return im.size == tuple(size)
    except (OSError, SyntaxError):  # missing or cut short
        return False
