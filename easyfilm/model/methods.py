"""What was done, as text for the methods section of a paper. The limits come from cutoffs.py, so the text says what the program does."""
import os
from importlib.metadata import version

from . import cutoffs as C
from .download import is_code
from .interactions import partner_name
from .structure import BOND_TOLERANCE
from .trajectory import OFTEN

EASYFILM = ("A. M. A. Abdelgawwad, easyFILM: Films of Ligand Interactions from Structures and Trajectories, "
            "https://github.com/Abdelazim-Abdelgawwad/easyFILM")
PYMOL = "The PyMOL Molecular Graphics System, Version {}, Schrödinger, LLC."
PLIP = "Schake et al., Nucleic Acids Res. 2025, gkaf361."
HBOND = "I. K. McDonald, J. M. Thornton, J. Mol. Biol. 1994, 238, 777."
RADII = "B. Cordero et al., Dalton Trans. 2008, 2832."
MDANALYSIS = "N. Michaud-Agrawal, E. J. Denning, T. B. Woolf, O. Beckstein, J. Comput. Chem. 2011, 32, 2319."
NAMES = dict(metal="Bonds to a metal", covalent="Covalent bonds", hbond="Hydrogen bonds", salt_bridge="Salt bridges", pi_stack="Pi stacking",
             cation_pi="Cation-pi contacts", halogen="Halogen bonds", hydrophobic="Hydrophobic contacts")


def _rule(kind, found, cite, own):
    if kind in ("metal", "covalent"):
        return f"{NAMES[kind]} were taken from the file or assigned by distance, from the covalent radii {cite(RADII)} and a tolerance of up to {BOND_TOLERANCE} Å."
    far = C.limits(own)[kind]
    chosen = f" This distance was set for this work; the usual value of easyFILM is {C.limits()[kind]} Å." if kind in own else ""
    if kind == "hbond":
        text = f"Hydrogen bonds were assigned for donor-acceptor distances of at most {far} Å"
        if any(not x.inferred for x in found):
            text += f", with a donor-H-acceptor angle of at least {C.HBOND_ANGLE_AT_H}°"
        text += f" and angles at the heavy atoms of at least {C.HBOND_ANGLE_HEAVY}° {cite(HBOND)}.{chosen}"
        if any(x.inferred for x in found):
            text += " Where the donor has no hydrogen atoms in the file, the hydrogen bonds were inferred from the heavy atoms alone."
        return text
    return {
        "salt_bridge": f"Salt bridges were assigned for opposite charges at most {far} Å apart",
        "pi_stack": f"Pi stacking was assigned for ring centres at most {far} Å apart, within {C.PI_ANGLE}° of parallel or perpendicular, with an offset of at most {C.PI_OFFSET} Å",
        "cation_pi": f"Cation-pi contacts were assigned for distances from charge to ring centre of at most {far} Å, with an offset of at most {C.PI_OFFSET} Å",
        "halogen": f"Halogen bonds were assigned for distances from halogen to acceptor of at most {far} Å, with angles of {C.HALOGEN_ANGLE_DONOR} ± {C.HALOGEN_ANGLE_DEV}° at the halogen "
                   f"and {C.HALOGEN_ANGLE_ACCEPTOR} ± {C.HALOGEN_ANGLE_DEV}° at the acceptor",
        "hydrophobic": f"Hydrophobic contacts were assigned for carbon-carbon distances of at most {far} Å, and the closest pair of each residue is given",
    }[kind] + f" {cite(PLIP)}.{chosen}"


def methods(project, loaded, reference=None):
    s, lig, inter = loaded
    used, name, i = [], os.path.basename, lig.atoms[0]

    def cite(work):
        if work not in used:
            used.append(work)
        return f"[{used.index(work) + 1}]"
    stem = name(project.structure_path).split(".")[0]
    source = f"PDB entry {stem.upper()}" if is_code(stem) else f"the file {name(project.structure_path)}"
    out = [f"The contacts of the ligand {project.ligand_name or s.resname[i]} (chain {s.chain[i] or '-'}, residue {s.resid[i]}) were determined and drawn with easyFILM {version('easyfilm')} {cite(EASYFILM)} "
           f"and PyMOL {version('pymol')} {cite(PYMOL.format(version('pymol')))}, from {source}."]
    if project.pose_path:
        out.append(f"The docked ligand was taken from {name(project.pose_path)}.")
    if reference:
        out.append(f"The crystal ligand ({name(project.reference_path)}, {reference.label}) was placed by superposing the backbones where its file has them.")
        if reference.rmsd is not None:
            out.append(f"The RMSD between the docked and the crystal ligand is {reference.rmsd:.2f} Å (heavy atoms, equivalent atoms counted once, ligand not fitted).")
    if s.motion:
        n = len(s.motion.frames)
        out.append(f"The trajectory {name(project.trajectory_path)} was read with MDAnalysis {cite(MDANALYSIS)}. Contacts were determined in {n} frames spread evenly over its "
                   f"{s.motion.frames[-1] + 1} frames, from the coordinates as they are in the file; only the motion shown in the film was superposed and smoothed. "
                   f"Contacts present in at least {OFTEN:.0%} of these frames are given, and bonds that form or break. Distances are means over the frames in which the contact is present.")
    shown = [inter[k] for k in project.shown(s, inter)]
    groups = {kind: [x for x in shown if x.kind == kind] for kind in NAMES}
    out += [_rule(kind, found, cite, project.limits) for kind, found in groups.items() if found]
    text = [" ".join(out), ""]
    for kind, found in groups.items():
        if found:
            told = [f"{partner_name(s, x)} ({x.distance:.2f} Å" + ("" if x.share is None else f", {x.share:.0%} of the frames") + ")" for x in found]
            text.append(f"{NAMES[kind]}: {', '.join(told)}.")
    if not shown:
        text.append("No contacts are shown.")
    if left := len(inter) - len(shown):
        text.append(f"{left} further contact{'s were' if left > 1 else ' was'} found but left out of the film.")
    text += ["", "References", *(f"[{n}] {work}" for n, work in enumerate(used, 1)), "",
             "Before you use this text: add how the structure was made, and cite the paper of the PDB entry if there is one."
             + (" In a biased simulation, such as umbrella sampling, the shares of the frames are not populations." if s.motion else "")]
    return "\n".join(text) + "\n"


def save_methods(project, loaded, path, reference=None):
    text = methods(project, loaded, reference)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
