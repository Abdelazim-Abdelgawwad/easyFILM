"""What the user chose. Everything else follows from it."""
import json
import os
from dataclasses import asdict, dataclass, field

import numpy as np

from .film.scene import Camera
from .model.cutoffs import own_limits
from .model.energy import load_profile
from .model.interactions import contact_key, find_interactions
from .model.ligands import find_ligands, isolate, ligand_from_selection
from .model.structure import LoadError, join, load
from .model.reference import load_reference
from .model.trajectory import TOPOLOGIES, follow, load_trajectory, reacts
from .render.chart import FONT, follows
from .render.cards import MORE
from .render.look import LIGAND_COLORS, LIGAND_LOOKS, PROTEIN_LOOKS
from .render.sizes import SHAPES

NO_LIGAND = "No ligand found. Choose one with --ligand CHAIN:RESID"
LONGEST_NAME = 30
LONGEST = dict(title=("title", 100), subtitle=("subtitle", 120), heading=("heading of the closing card", 40), author=("name on the closing card", 60), group=("group on the closing card", 90))


def _written(text, what, most, fonts):
    from matplotlib.ft2font import FT2Font
    text = text.strip()
    if len(text) > most:
        raise LoadError(f"The {what} can have at most {most} characters.")
    has = set().union(*(FT2Font(f).get_charmap() for f in fonts))
    if bad := [c for c in dict.fromkeys(text) if ord(c) not in has or not c.isprintable()]:
        raise LoadError(f"The letters of the film do not have {' '.join(c if c.isprintable() else repr(c) for c in bad)}. Write the {what} without.")
    return text


def ligand_name(text):
    """The name as it can be written in the film, or LoadError."""
    return _written(text, "name of the ligand", LONGEST_NAME, [FONT])


def card_text(field, text):
    """The same for the words of the title and the closing card."""
    return _written(text, *LONGEST[field], [FONT, MORE])


@dataclass
class Project:
    structure_path: str
    ligand_label: str = ""  # "" = the best candidate; a label from find_ligands, or CHAIN:RESID
    altloc: str = ""
    length_s: float = 20.0
    hidden: set = field(default_factory=set)  # contact_key of every contact left out
    limits: dict = field(default_factory=dict)  # {kind of contact: largest distance} where it is not the usual one, see model/cutoffs.py
    picked: set = field(default_factory=set)  # CHAIN:RESID of residues shown although they touch nothing
    user_view: Camera | None = None
    view_index: int = 0  # which automatic view
    pose_path: str = ""  # the docked ligand, if it has its own file
    reference_path: str = ""  # crystal structure, or only its ligand
    reference_ligand: str = ""  # which copy; "" = the nearest
    show_rmsd: bool = False  # in the film
    protein_look: str = "porcelain"  # see render/look.py
    ligand_look: str = "licorice"
    ligand_color: str = "violet"  # of its carbons
    trajectory_path: str = ""  # structure_path is then its topology
    ligand_name: str = ""  # beside that length; "" = as in the file
    show_distance: bool = True  # where a bond forms or breaks in a trajectory: its length, in the film
    shape: str = "wide"  # of the film, see render/sizes.py
    view_shape: str = "wide"  # of the film when user_view was chosen
    title: str = ""  # over the first seconds; "" = none
    subtitle: str = ""
    closing: bool = False  # a card after the film, which makes it longer
    heading: str = ""  # of that card; "" = what fits what is found
    author: str = ""
    group: str = ""
    show_found: bool = True  # on that card: the contacts, or the bonds that change
    made_with: bool = True
    energy_path: str = ""  # free energy along the first of these lengths; then shown instead of the length over the trajectory

    def words(self):
        """The choices for the title and the closing card."""
        return {k: getattr(self, k) for k in (*LONGEST, "closing", "show_found", "made_with")}

    def read(self, more=()):
        """(whole structure, possible ligands)"""
        if self.trajectory_path:
            if self.pose_path or self.reference_path:
                raise LoadError("A trajectory cannot be combined with a docked pose or a crystal structure yet.")
            s = load_trajectory(self.structure_path, self.trajectory_path, more)
            found = find_ligands(s)
            return s, sorted(found, key=lambda x: not reacts(s, x)) if 1 < len(found) < 9 else found  # else it takes too long
        if self.structure_path.lower().endswith(TOPOLOGIES):
            raise LoadError("This is a topology, without a structure in it. Add its trajectory.")
        s = load(self.structure_path)
        if not self.pose_path:
            return s, find_ligands(s)
        s, n = join(s, load(self.pose_path))
        return s, [x for x in find_ligands(s) if max(x.atoms) >= n]

    def load_reference(self, s, lig):
        return load_reference(self.reference_path, s, lig, self.reference_ligand) if self.reference_path else None

    def load_energy(self, s, inter):
        if not self.energy_path:
            return None
        energy = load_profile(self.energy_path)
        follows(energy, s, inter)
        return energy

    def load(self, more=None):
        """(structure with only the chosen ligand version, ligand, interactions).
        more: frames of the trajectory to read besides the usual ones; the motion is then not smoothed"""
        whole, found = self.read(more or ())
        s, lig = isolate(whole, self._choose(whole, found))
        if s.motion:
            s, inter = follow(s, lig, calm=more is None, limits=self.limits)
            return s, lig, inter
        return s, lig, find_interactions(s, lig, self.limits)

    def shown(self, s, inter):
        """Numbers of the interactions that are in the film."""
        return [k for k, x in enumerate(inter) if contact_key(s, x) not in self.hidden]

    def lost(self, s, inter):
        """Contacts this project leaves out that the structure does not have (any more)."""
        return sorted(self.hidden - {contact_key(s, x) for x in inter})

    def _choose(self, s, found):
        for lig in found:
            if self.ligand_label == lig.label and self.altloc in ("", lig.altloc):
                return lig
        if ":" in self.ligand_label:
            try:
                return ligand_from_selection(s, *self.ligand_label.split(":", 1))
            except ValueError as e:
                raise LoadError(str(e)) from None
        if self.ligand_label:
            raise LoadError(f"Ligand {self.ligand_label} is not in {self.structure_path}.")
        if not found:
            raise LoadError(NO_LIGAND)
        return found[0]

    def as_dict(self):
        """Plain data, as in the project file."""
        d = asdict(self)
        for k in ("structure_path", "pose_path", "reference_path", "trajectory_path", "energy_path"):
            d[k] = d[k] and os.path.abspath(d[k])
        d["hidden"], d["picked"] = sorted(self.hidden), sorted(self.picked)
        v = self.user_view
        d["user_view"] = v and dict(rotation=v.rotation.tolist(), center=v.center.tolist(), distance=float(v.distance))
        return d

    def save(self, path):
        d = self.as_dict()
        part = f"{path}.part"
        with open(part, "w") as f:
            json.dump(d, f, indent=1)
        os.replace(part, path)

    @staticmethod
    def open(path):
        try:
            with open(path) as f:
                d = json.load(f)
            v = d.pop("user_view")
            d.pop("water", None)  # an option of earlier versions
            view = v and Camera(np.array(v["rotation"], float), np.array(v["center"], float), float(v["distance"]))
            if view and not (view.rotation.shape == (3, 3) and np.allclose(view.rotation @ view.rotation.T, np.eye(3), atol=1e-3)
                             and view.center.shape == (3,) and np.isfinite(view.center).all() and 0 < view.distance < 1e5):
                raise ValueError("user_view is not a camera")
            p = Project(**(d | dict(hidden=set(d["hidden"]), picked=set(d.get("picked", ())), user_view=view)))
            for name, kind in (("structure_path", str), ("ligand_label", str), ("altloc", str), ("length_s", (int, float)), ("view_index", int),
                               ("pose_path", str), ("trajectory_path", str), ("reference_path", str), ("reference_ligand", str), ("show_rmsd", bool), ("show_distance", bool), ("ligand_name", str), ("energy_path", str), *((k, str) for k in LONGEST), ("closing", bool), ("show_found", bool), ("made_with", bool)):
                if not isinstance(getattr(p, name), kind):
                    raise ValueError(f"{name} has the wrong type")
            p.limits = own_limits(p.limits)
            ligand_name(p.ligand_name)
            for k in LONGEST:
                card_text(k, getattr(p, k))
            if p.protein_look not in PROTEIN_LOOKS or p.ligand_look not in LIGAND_LOOKS or p.ligand_color not in LIGAND_COLORS or p.shape not in SHAPES or p.view_shape not in SHAPES:
                raise ValueError("this version does not know its look or its shape")
            if not all(isinstance(k, str) and ":" in k for k in p.picked):
                raise ValueError("picked has something else than CHAIN:RESID")
            if not all(isinstance(k, str) for k in p.hidden) or not 0 <= p.length_s < 1e4 or not 0 <= p.view_index < 100:
                raise ValueError("a value is out of range")
            return p
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            raise LoadError(f"Cannot read project {path}: {e}") from None
