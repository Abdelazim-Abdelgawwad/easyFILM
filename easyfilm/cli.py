"""easyfilm                      open the window
easyfilm list FILE            ligands and their interactions
easyfilm make FILE -o DIR     make a film
easyfilm poses FILE FILE ... -o DIR   docked poses side by side, in one picture
easyfilm render PROJECT -o DIR   make the film of a saved project
Instead of a structure FILE, list and make also take a PDB code, such as 3FXZ."""
import argparse
import math
import os
import re
import signal
import sys

from .model import cutoffs
from .model.download import fetch, is_code
from .model.interactions import find_interactions, partner_name
from .model.methods import save_methods
from .model.ligands import find_ligands, isolate
from .model.structure import LoadError, load
from .film.timeline import CLOSING
from .project import LONGEST, NO_LIGAND, Project, card_text, ligand_name
from .render.contacts import contacts_over_time
from .render.job import DiagramJob, PosesJob, RenderJob, SummaryJob
from .render.look import LIGAND_COLORS, LIGAND_LOOKS, PROTEIN_LOOKS
from .render.sizes import SHAPES


def own_limits(texts):
    """["hbond=3.0"] as {"hbond": 3.0}"""
    number = lambda text: float(text) if re.fullmatch(r"\d+(\.\d*)?", text) else text
    return cutoffs.own_limits({kind: number(d) for kind, _, d in (x.partition("=") for x in texts)})


def show(path, limits):
    whole = load(path)
    found = find_ligands(whole)
    if not found:
        raise LoadError(NO_LIGAND)
    for lig in found:
        s, own = isolate(whole, lig)
        print(lig.label + (f"  version {lig.altloc}" if lig.altloc else ""))
        for x in find_interactions(s, own, limits):
            print(f"    {x.kind:12s} {partner_name(s, x):14s} {x.distance:.2f} A{'  inferred' if x.inferred else ''}")


def film(project, out, quality, picture="", picture_format="png"):
    s, lig, inter = project.load()
    if r := project.load_reference(s, lig):
        print(f"crystal ligand: {r.label}" + (f", RMSD {r.rmsd:.2f} A" if r.rmsd is not None else ""))
        if r.note:
            print(f"please check: {r.note}")
    for x in project.lost(s, inter):
        print(f"please check: the project leaves out a contact that is not in the structure: {x.replace('|', ' ')}")
    project.load_energy(s, inter)  # says what is wrong with it before anything is drawn
    path = os.path.join(out, f"{os.path.basename(project.structure_path).split('.')[0]}_{picture}.png")
    if picture == "contacts":
        contacts_over_time(s, lig, path, project.ligand_name)
        return print(path)
    if picture == "methods":
        os.makedirs(out, exist_ok=True)
        path = f"{path[:-len('png')]}txt"
        save_methods(project, (s, lig, inter), path, r)
        return print(path)
    if picture:
        os.makedirs(out, exist_ok=True)
        job = SummaryJob(project, path) if picture == "reaction" else DiagramJob(project, f"{path[:-len('diagram.png')]}2D.{picture_format}")
    else:
        job = RenderJob(project, out, quality)
    run(job)


def run(job):
    for sign in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):  # clean up when a cluster stops the job or the terminal closes
        if signal.getsignal(sign) != signal.SIG_IGN:  # nohup
            signal.signal(sign, lambda *_: job.cancel())  # not an exception: it could hit a lock that is just being taken
    job.start()
    last = None
    while (r := job.wait(1.0)) is None:
        line = f"{job.stage} {job.progress()[0]}/{len(job.frames)}" if job.stage == "drawing" else job.stage
        if line != last:
            print(line, end="\r" if sys.stdout.isatty() else "\n", flush=True)
            last = line
    for f in r.findings:
        print(f"{'fixed' if f.fixed else 'please check'}: {f.message} (frame {f.frame})")
    if not r.ok:
        raise LoadError(r.error)
    print(*filter(None, [r.mp4, r.linkedin, r.picture]), sep="\n")


def structure(text):
    """A file, or the entry of the PDB with this code."""
    if os.path.exists(text) or not is_code(text):
        return text
    print(path := fetch(text))
    return path


def seconds(text):
    if not math.isfinite(value := float(text)):
        raise ValueError
    return value


def main(argv=None):
    ap = argparse.ArgumentParser("easyfilm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command")
    a = sub.add_parser("list")
    a.add_argument("file")
    a = sub.add_parser("make")
    a.add_argument("file")
    a.add_argument("--ligand", default="", metavar="CHAIN:RESID")
    a.add_argument("--trajectory", default="", metavar="FILE", help="nc, dcd, xtc, trr ...; FILE is then its topology or structure")
    a.add_argument("--pose", default="", metavar="FILE", help="docked ligand, if it is not in the structure file")
    a.add_argument("--reference", default="", metavar="FILE", help="crystal structure, or only its ligand; appears near the end")
    a.add_argument("--show-rmsd", action="store_true", help="write the RMSD in the film")
    a.add_argument("--no-distance", action="store_true", help="where a bond changes in a trajectory: do not show its length")
    a.add_argument("--protein-look", choices=PROTEIN_LOOKS, default="porcelain")
    a.add_argument("--ligand-look", choices=LIGAND_LOOKS, default="licorice")
    a.add_argument("--ligand-color", choices=LIGAND_COLORS, default="violet", help="of its carbon atoms")
    a.add_argument("--shape", choices=SHAPES, default="wide", help="tall (9:16) for a phone, square for a post")
    a.add_argument("--length", type=seconds, default=20.0, metavar="SECONDS")
    a.add_argument("--draft", action="store_true", help="small and fast")
    a.add_argument("--ligand-name", default="", metavar="NAME", help="what to call it beside the length of a changing bond, instead of its name in the file")
    a.add_argument("--title", default="", help="over the first seconds of the film")
    a.add_argument("--subtitle", default="")
    a.add_argument("--closing", action="store_true", help=f"{CLOSING} seconds more at the end, with what was found: the contacts, or the bonds that form and break")
    a.add_argument("--heading", default="", help="of the closing card, instead of the automatic one")
    a.add_argument("--author", default="", metavar="NAME", help="on the closing card")
    a.add_argument("--group", default="", metavar="NAME", help="on the closing card, below the author")
    a.add_argument("--no-found", action="store_true", help="closing card without what was found")
    a.add_argument("--no-made-with", action="store_true", help="closing card without \"Made with easyFILM\"")
    a.add_argument("--energy-profile", default="", metavar="FILE", help="free energy along the length of the changing bond, from WHAM or as two columns; a dot follows it in the film")
    one = a.add_mutually_exclusive_group()
    one.add_argument("--contacts-over-time", dest="picture", action="store_const", const="contacts", default="", help="instead of a film, one picture: which residues hold the ligand, and when")
    one.add_argument("--reaction-summary", dest="picture", action="store_const", const="reaction", default="", help="instead of a film, one picture: before, during and after a bond changes")
    one.add_argument("--methods", dest="picture", action="store_const", const="methods", help="instead of a film, a text for the methods section of a paper")
    one.add_argument("--diagram", nargs="?", const="png", choices=("png", "pdf", "svg"), help="instead of a film, the ligand and its contacts as a flat (2D) drawing")
    a.add_argument("-o", "--out", required=True)
    a = sub.add_parser("poses")
    a.add_argument("poses", nargs="+", metavar="FILE", help="each with the target and a pose, or only with the pose")
    a.add_argument("--target", default="", metavar="FILE", help="the protein or DNA, if the files hold only the poses")
    a.add_argument("--ligand", default="", metavar="LABEL", help="as `list` writes it, if the first ligand is not the docked one")
    a.add_argument("-o", "--out", required=True)
    a = sub.add_parser("render")
    a.add_argument("project")
    a.add_argument("--draft", action="store_true", help="small and fast")
    a.add_argument("-o", "--out", required=True)
    for name in ("list", "make", "poses"):
        sub.choices[name].add_argument("--limit", action="append", default=[], metavar="KIND=ANGSTROM", help=f"up to which distance a contact counts, for example hbond=3.0; can be given again. Usual: {', '.join(f'{k}={d}' for k, d in cutoffs.limits().items())}")
    arg = ap.parse_args(argv)
    try:
        limits = own_limits(getattr(arg, "limit", []))
        if arg.command == "list":
            show(structure(arg.file), limits)
        elif arg.command == "make":
            film(Project(structure(arg.file), arg.ligand, length_s=arg.length, limits=limits, pose_path=arg.pose, reference_path=arg.reference, show_rmsd=arg.show_rmsd,
                         protein_look=arg.protein_look, ligand_look=arg.ligand_look, ligand_color=arg.ligand_color, trajectory_path=arg.trajectory,
                         show_distance=not arg.no_distance, ligand_name=ligand_name(arg.ligand_name), energy_path=arg.energy_profile, shape=arg.shape, closing=arg.closing or bool(arg.heading or arg.author or arg.group),
                         show_found=not arg.no_found, made_with=not arg.no_made_with, **{k: card_text(k, getattr(arg, k)) for k in LONGEST}), arg.out, "draft" if arg.draft else "final", "diagram" if arg.diagram else arg.picture, arg.diagram or "png")
        elif arg.command == "poses":
            os.makedirs(arg.out, exist_ok=True)
            first = os.path.basename(arg.target or arg.poses[0]).split(".")[0]
            run(PosesJob(Project(arg.target or arg.poses[0], arg.ligand, limits=limits), os.path.join(arg.out, f"{first}_poses.png"), arg.poses))
        elif arg.command == "render":
            film(Project.open(arg.project), arg.out, "draft" if arg.draft else "final")
        else:
            from .app.window import run as open_window
            return open_window()
    except (LoadError, ValueError, OSError) as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
