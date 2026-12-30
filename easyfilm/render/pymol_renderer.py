"""Draw a FrameScene with PyMOL's ray tracer. One renderer per process: PyMOL is global."""
import io
import os
from dataclasses import replace

import gemmi
import numpy as np
from chempy import Atom, Bond
from chempy.brick import Brick
from chempy.models import Indexed
from PIL import Image, ImageDraw, ImageFont
from pymol import cgo, cmd

from ..film.scene import FIELD_OF_VIEW
from ..model.interactions import residue_name
from ..model.ligands import is_buffer
from ..model.structure import near
from .chart import FONT, chart, labels, on_glass, on_white, place
from .look import COLORS, INTERACTION_COLORS, LIGAND_COLORS, LIGAND_LOOKS, PROTEIN_LOOKS
from .sizes import film_size, text_unit

SETTINGS = dict(
    antialias=1, ray_shadows=1, ray_shadow_decay_factor=0.1, ray_shadow_decay_range=2, depth_cue=1, ray_opaque_background=1, orthoscopic=0, field_of_view=FIELD_OF_VIEW,
    cartoon_fancy_helices=1, cartoon_smooth_loops=0, cartoon_flat_cycles=1, cartoon_oval_length=1.3, cartoon_loop_radius=0.25,
    cartoon_ring_mode=3, cartoon_ladder_mode=1, transparency_mode=1, ray_transparency_oblique=1,
    ray_transparency_oblique_power=3, sphere_quality=3, stick_quality=16, valence=0, specular=0.15, shininess=50,
    ray_transparency_shadows=1, light_count=3, hash_max=200, spec_count=1, ray_trace_mode=0, ambient=0.28, direct=0.65, reflect=0.35,
    auto_zoom=0, auto_show_classified=0,
)
GONE = 0.002   # below this a representation is switched off
STRAND = "P+O5'+C5'+C4'+C3'+O3'"
GHOST = 0.12   # opacity of target parts that would hide the ligand
SKIN_WIDTH, SKIN_LEVEL = 2.2, 0.13  # A, electrons per A^3: how smooth the glass surface is, and how close to the atoms
SURFACE_FLOOR = 0.15  # a fainter surface keeps bright rims, so it is drawn at this and mixed in


def beside(at, half, drawn, taken, size):
    """Middle of a text of this half size near `at` where it covers least. drawn: points of what is drawn, taken: the texts so far, this one is added."""
    (x, y), (w, h), best = at, size, None
    unit = text_unit(size)
    for far in (0.03, 0.05, 0.075, 0.105, 0.14):
        for turn in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            c = np.array([x + np.cos(turn) * (far * unit + half[0]), y + np.sin(turn) * (far * unit + half[1])])
            c = np.clip(c, half, [w - half[0], h - half[1]])
            cost = 60 * far + 2 * (np.abs(drawn - c) < half).all(1).sum() + 100 * sum((np.abs(c - d) < half + e).all() for d, e in taken)
            if best is None or cost < best[0]:
                best = cost, c
    taken.append((best[1], half))
    return best[1]


class PymolRenderer:
    def __init__(self, structure, ligand, interactions, quality="draft", threads=0, size=None, reference=None, show_rmsd=False, looks=("porcelain", "licorice"), distances=True, ligand_name="", energy=None):
        self.reference = reference
        self.show_rmsd = show_rmsd
        self.distances = distances  # of bonds that change, as a curve
        self.glass = True  # what the curve is on; the window has it on white
        self.ligand_name = ligand_name  # beside them
        self.cards = None  # cards.Cards, for a film with a title or a closing card
        self.energy = energy  # its profile, instead of the curve
        self.s, self.lig, self.inter = structure, ligand, interactions
        self.size = size or film_size(quality)
        self.ghosts, self.is_solid = frozenset(), None
        self.moment, self.drawn = None, {}  # object: its atoms, in PyMOL's order
        cmd.reinitialize()
        cmd.bg_color("white")
        cmd.set("max_threads", threads or os.cpu_count())
        for k, v in SETTINGS.items():
            cmd.set(k, v)
        for k, v in COLORS.items():
            cmd.set_color(k, list(v))
        self.radius = float(np.linalg.norm(structure.xyz - structure.xyz[list(ligand.atoms)].mean(0), axis=1).max()) + 8
        own = set(ligand.atoms)
        self.bonded = {i for x in interactions if x.kind in ("metal", "covalent") for i in x.ligand_atoms + x.target_atoms if i not in own}
        self.sheets, self.sheet_color = set(), PROTEIN_LOOKS[looks[0]][1]
        self._build()
        self.set_look(*looks)

    def set_look(self, protein, ligand, color="violet"):
        self.carbon = LIGAND_COLORS[color]
        cmd.set_color("ef_ligC", list(self.carbon))
        cmd.recolor()
        helix, sheet, loop, self.clear, _ = PROTEIN_LOOKS[protein]
        if self.has_target:
            for color, which in ((loop, "not ss H+S"), (helix, "ss H"), (sheet, "ss S")):
                cmd.color(color, f"target and segi protein and ({which})")
            self.sheet_color = sheet
            if self.linked:
                cmd.color(sheet, "links and segi protein")
            cmd.set("cartoon_transparency", self.clear, "target")
            self.is_solid = None  # the ghosts have their own setting
        stick, ball, metal = LIGAND_LOOKS[ligand]
        cmd.set("stick_radius", stick, "lig")
        self._bonded(stick)
        cmd.hide("spheres", "lig")
        if ball:
            cmd.show("spheres", "lig")
            cmd.set("sphere_scale", ball, "lig")
        if self.metals:
            cmd.show("spheres", self.metals)
            cmd.set("sphere_scale", metal, self.metals)
        self._keep()

    # ---------- objects ----------
    def _load(self, name, atoms, s=None):
        """Our atoms and our bonds; PyMOL would leave metals unbonded."""
        s, m, new = s or self.s, Indexed(), {}
        for k, i in enumerate(atoms):
            a = Atom()
            a.symbol, a.name, a.resn, a.chain, a.resi = (str(x[i]) for x in (s.element, s.name, s.resname, s.chain, s.resid))
            a.resi_number = int("".join(c for c in a.resi if c in "-0123456789") or 0)
            a.segi = str(s.kind[i])  # selections by kind; long id lists are cut off by PyMOL
            a.coord, a.hetatm = s.xyz[i].tolist(), int(s.kind[i] not in ("protein", "nucleic"))
            m.atom.append(a)
            new[int(i)] = k
        for i, j in s.bonds:
            if i in new and j in new:
                b = Bond()
                b.index, b.order = [new[i], new[j]], 1
                m.bond.append(b)
        m.update_index()
        cmd.load_model(m, name, zoom=0)
        if s.motion:
            order = []
            cmd.iterate(name, "order.append(ID)", space=dict(order=order))
            self.drawn[name] = np.asarray(atoms, int)[order]
        cmd.hide("everything", name)

    def _build(self):
        s, lig = self.s, list(self.lig.atoms)
        own = np.zeros(len(s.xyz), bool)
        own[lig] = True
        heavy = ~np.isin(s.element, ["H", "D"])
        target = np.flatnonzero(np.isin(s.kind, ["protein", "nucleic", "lipid"]) & ~own & heavy)
        self._load("lig", np.flatnonzero(own & (heavy | self._polar_h())))
        cmd.show("sticks", "lig")
        metals = "+".join({str(e) for e in s.element[lig] if gemmi.Element(str(e)).is_metal})
        self.metals = metals and f"lig and elem {metals}"
        self._color("lig", "ef_ligC")

        self.has_target = bool(len(target))
        if self.has_target:
            polymer = np.isin(s.kind, ["protein", "nucleic", "lipid"])
            loaded = np.flatnonzero(polymer & heavy)  # with a residue that was chosen as the ligand: its chain must not look broken
            self._load("target", loaded)
            self.target_id = {int(i): k for k, i in enumerate(loaded)}  # PyMOL numbers the atoms anew
            cmd.dss("target")
            cmd.iterate("target and segi protein and name CA and ss S", "sheets.add((chain, resi))", space=dict(sheets=self.sheets))
            cmd.show("cartoon", "target and polymer")
            cmd.color("ef_nucleic", "target and segi nucleic")
            cmd.color("ef_lipid", "target and segi lipid")
            self._rings(cmd.hide, {(s.chain[i], s.resid[i]) for i in lig if s.kind[i] == "nucleic"})
            cmd.set("cartoon_ladder_color", "ef_base")
            cmd.set("cartoon_ring_color", "ef_base")
            cmd.show("sticks", "target and segi lipid")
            cmd.set("stick_radius", 0.12, "target")

        self.skin = target[s.kind[target] == "protein"]  # not the DNA: a ligand between its bases would be hidden

        if self.reference:
            r = self.reference.structure
            self._load("crystal", range(len(r.xyz)), r)
            cmd.show("sticks", "crystal")
            cmd.set("stick_radius", 0.17, "crystal")
            cmd.set("sphere_scale", 0.3, "crystal")
            self.crystal = "ef_crystal_na" if (self.s.kind == "nucleic").any() else "ef_crystal"  # nucleic acids are teal already
            cmd.color(self.crystal, "crystal")
            symbols = "+".join({str(e) for e in r.element if gemmi.Element(str(e)).is_metal})
            if symbols:
                cmd.show("spheres", f"crystal and elem {symbols}")

        self.target, self.bases = target, set()
        self._residues(None)

        # cofactors, other ligands, structural metals: there, but quiet. Not water, salt or a second version of the ligand.
        metal = np.array([gemmi.Element(str(e)).is_metal for e in s.element])
        buffer = {r: is_buffer(r) for r in set(s.resname)}
        molecule = (s.kind == "other") & ~np.array([buffer[r] for r in s.resname])
        reacts = {(s.chain[i], s.resid[i]) for i in self.bonded}
        reacts = np.array([r in reacts for r in zip(s.chain, s.resid)]) & np.isin(s.kind, ["other", "ion", "water"])
        guests = np.flatnonzero((((molecule | ((s.kind == "ion") & metal)) & heavy) | (reacts & (heavy | self._polar_h()))) & ~own)
        close = {(s.chain[guests[i]], s.resid[guests[i]]) for i in near(s.xyz[guests], s.xyz[lig], 1.0)[0] if not reacts[guests[i]]} if len(guests) else set()
        guests = [i for i in guests if (s.chain[i], s.resid[i]) not in close]
        self.has_others = bool(guests)
        if guests:
            self._load("others", guests)
            cmd.show("sticks", "others")
            cmd.set("stick_radius", 0.13, "others")
            cmd.set("sphere_scale", 0.28, "others")
            cmd.color("ef_guest", "others")
            for chain, resid in {(s.chain[i], s.resid[i]) for x in self.inter for i in x.target_atoms if s.kind[i] == "other"}:  # the drug, if a residue was chosen
                self._color(f"(others and chain {chain} and resi {resid})", "ef_resC")
            symbols = "+".join({str(s.element[i]) for i in guests if metal[i]})
            if symbols:
                cmd.show("spheres", f"others and elem {symbols}")

    def _move(self, moment):
        self.moment, self.s = moment, replace(self.s, xyz=self.s.motion.at(moment).astype(float))
        for name, atoms in self.drawn.items():
            if name in cmd.get_names("objects"):
                cmd.load_coords(self.s.xyz[atoms], name, 1)
        cmd.delete("surf")

    def _surface(self):
        """A smooth closed skin. PyMOL's own molecular surface is jagged unless it is made very slowly."""
        grid, low, step = self._density()
        cmd.load_brick(Brick.from_numpy(grid, [step] * 3, low), "_density")
        cmd.disable("_density")  # has to stay: the skin is made from it when it is drawn
        cmd.isosurface("surf", "_density", SKIN_LEVEL)
        cmd.color("ef_surf", "surf")

    def _density(self, step=1.2, room=8.0):
        """(grid, its corner, step): electrons per A^3, each atom a gaussian. Same as PyMOL's map_new, which takes seconds."""
        xyz = self.s.xyz[self.skin]
        z = np.array([gemmi.Element(str(e)).atomic_number for e in self.s.element[self.skin]])
        low = xyz.min(0) - room
        at, part = np.divmod((xyz - low) / step, 1)
        grid = np.zeros(np.ceil((np.ptp(xyz, axis=0) + 2 * room) / step).astype(int) + 1)
        for corner in np.ndindex(2, 2, 2):  # share each atom among the eight grid points around it
            np.add.at(grid, tuple((at.astype(int) + corner).T), z * np.where(corner, part, 1 - part).prod(1))
        f = np.meshgrid(*map(np.fft.fftfreq, grid.shape), indexing="ij", sparse=True)
        width2 = (SKIN_WIDTH / step) ** 2 - 1 / 6  # the sharing has already spread the atoms by 1/6
        blur = np.exp(-2 * np.pi ** 2 * width2 * (f[0] ** 2 + f[1] ** 2 + f[2] ** 2))
        return np.fft.ifftn(np.fft.fftn(grid) * blur).real / step ** 3, low, step

    def _residues(self, partners):
        """The residues drawn as sticks; None: those of every interaction."""
        s = self.s
        self.partners = partners
        bonded = {(s.chain[i], s.resid[i]) for i in self.bonded}
        if partners is None:
            partners = {(s.chain[i], s.resid[i]) for x in self.inter for i in x.target_atoms}
        atoms = [i for i in self.target if (s.chain[i], s.resid[i]) in partners - bonded and not self._hidden_backbone(i, partners)]
        bases = {(s.chain[i], s.resid[i]) for i in atoms if s.kind[i] == "nucleic"}
        whole = {(s.chain[i], s.resid[i]) for i in atoms if s.kind[i] == "nucleic" and s.name[i] == "C1'"}
        self.held = bases - whole  # drawn without their sugar
        if whole:  # up to the next phosphorus, which is inside the strand: no atom may end in the air
            atoms = sorted({*atoms, *(j for b in s.bonds for i, j in (b, b[::-1]) if s.name[i] == "O3'" and s.name[j] == "P" and (s.chain[i], s.resid[i]) in whole)})
        cmd.delete("residues")
        self.has_residues = bool(atoms)
        if atoms:
            self._load("residues", atoms)
            cmd.show("sticks", "residues")
            cmd.set("stick_radius", 0.15, "residues")
            self._color("residues", "ef_resC")
        strands = {(s.chain[i], s.resid[i]) for i in atoms if s.kind[i] == "protein"} & self.sheets
        self._glass(bases)
        self._sugars()
        self._links(strands, set(atoms))

    def _rings(self, switch, bases):
        for chain, resid in bases:
            switch("cartoon", f"target and segi nucleic and chain {chain} and resi {resid} and not name {STRAND}")  # the rings, not the strand

    def _glass(self, bases):
        """The bases drawn as sticks have their cartoon in an object of its own, which is there only while the sticks are not."""
        if bases == self.bases:
            return
        self._rings(cmd.show, self.bases - bases)
        self._rings(cmd.hide, bases - self.bases)
        self.bases = bases
        cmd.delete("glass")
        self.drawn.pop("glass", None)
        if not bases:
            return
        self._cartoon("glass", bases, lambda i: True)

    def _cartoon(self, name, bases, wanted):
        """These nucleotides, of them the wanted atoms, as they look in the DNA."""
        s = self.s
        order = list(dict.fromkeys((s.chain[i], s.resid[i]) for i in self.target if s.kind[i] == "nucleic"))
        around = {r for k, r in enumerate(order) if bases & set(order[max(0, k - 1):k + 2])}  # they give the strand its bend
        self._load(name, [i for i in self.target if s.kind[i] == "nucleic" and (s.chain[i], s.resid[i]) in around and wanted(i)])
        cmd.show("cartoon", f"{name} and name {STRAND}")
        for chain, resid in bases:
            cmd.show("cartoon", f"{name} and chain {chain} and resi {resid}")
        cmd.color("ef_nucleic", name)
        for radius in ("cartoon_tube_radius", "cartoon_loop_radius"):  # PyMOL draws no ring without its strand: too thin to be seen
            cmd.set(radius, 0.0001, name)
        self.is_solid = None

    def _sugars(self):
        """The sugar of a base that is drawn without it, as in the DNA."""
        s = self.s
        cmd.delete("sugar")
        self.drawn.pop("sugar", None)
        if self.held:
            self._cartoon("sugar", self.held, lambda i: "'" in s.name[i] or s.name[i] in ("P", "OP1", "OP2", "O1P", "O2P"))

    def _links(self, strands, sticks):
        """The real bonds that join what is drawn as sticks to its strand, in the colour of that: of a sugar, and of an amino acid in a sheet,
        whose flat ribbon does not go through its atoms (in a helix or a loop it does)."""
        s, held, ring = self.s, self.held, ("C1'", "C2'", "C3'", "C4'", "O4'")
        cmd.delete("links")
        self.drawn.pop("links", None)
        self.linked = set()
        bonds = [b for b in s.bonds if any((s.chain[i], s.resid[i]) in held and "'" in s.name[i] for i in b)
                 and not all(s.name[i] in ring for i in b) and "H" not in s.element[list(b)] and "D" not in s.element[list(b)]]
        bonds = [b for b in bonds if all(s.kind[i] == "nucleic" for i in b)]
        chain = [b for b in s.bonds if any((s.chain[i], s.resid[i]) in strands for i in b) and {str(s.name[i]) for i in b} in ({"N", "CA"}, {"CA", "C"}, {"C", "N"})
                 and all(s.kind[i] == "protein" for i in b) and not set(b) <= sticks]
        ends = {i for b in chain for i in b if (s.chain[i], s.resid[i]) not in self.sheets}  # the sheet ends here: on to the loop, which goes through its CA
        chain += [b for b in s.bonds if set(b) & ends and {str(s.name[i]) for i in b} in ({"N", "CA"}, {"CA", "C"}) and b not in chain]
        self.linked = {(s.chain[i], s.resid[i]) for b in chain for i in b}
        self.ghosts = None  # these are not among them
        if not (bonds := bonds + chain):
            return
        self._load("links", sorted({i for b in bonds for i in b}), replace(s, bonds=bonds))
        cmd.show("sticks", "links")
        cmd.set("stick_radius", 0.15, "links")
        cmd.color("ef_base", "links and segi nucleic")
        cmd.color(self.sheet_color, "links and segi protein")
        self.is_solid = None

    def _keep(self):
        """A copy of what is bonded to the ligand, for the pictures without the protein: hiding the rest of a large one takes seconds."""
        s = self.s
        cmd.delete("kept")
        self.drawn.pop("kept", None)
        bonded = {(s.kind[i], s.chain[i], s.resid[i]) for i in self.bonded}
        self.has_kept = bool(bonded)
        if not bonded:
            return
        objects = " or ".join({"target", "others"} & set(cmd.get_names("objects")))
        cmd.create("kept", f"({objects}) and ({' or '.join(f'(segi {k} and chain {c} and resi {r})' for k, c, r in bonded)})", zoom=0)
        cmd.hide("cartoon", "kept")
        cmd.hide("sticks", "kept and segi protein and name N+C")
        cmd.disable("kept")
        if s.motion:
            at = {(k, c, r, n): i for i, (k, c, r, n) in enumerate(zip(s.kind, s.chain, s.resid, s.name))}
            order = []
            cmd.iterate("kept", "order.append((segi, chain, resi, name))", space=dict(order=order))
            self.drawn["kept"] = np.array([at[x] for x in order])

    def _bonded(self, stick):
        """What has a real bond to the ligand is drawn like the ligand, there from the start, in the colour of its strand."""
        for i in self.bonded:
            if self.s.kind[i] in ("other", "ion", "water"):
                one = f"(others and chain {self.s.chain[i]} and resi {self.s.resid[i]})"
                cmd.show("sticks", one)
                cmd.set_bond("stick_radius", stick, one)
                self._color(one, "ef_resC")
                if gemmi.Element(str(self.s.element[i])).is_metal or self.s.kind[i] == "ion":
                    cmd.show("spheres", one)
                continue
            nucleic = self.s.kind[i] == "nucleic"
            one = f"(target and segi {self.s.kind[i]} and chain {self.s.chain[i]} and resi {self.s.resid[i]})"
            drawn = one if nucleic else f"{one} and not name N+C+O"
            cmd.show("sticks", drawn)
            cmd.set_bond("stick_radius", stick, one)
            if (self.s.chain[i], self.s.resid[i]) in self.sheets:  # its real bonds to the ribbon, see _links()
                chain = f"(({one} and name N+C) or (target and name N+C and bound_to ({one} and name N+C)))"
                cmd.show("sticks", chain)
                cmd.set_bond("stick_radius", 0.15, chain, f"{chain} or ({one} and name CA)")
            if nucleic:
                self._rings(cmd.hide, {(self.s.chain[i], self.s.resid[i])})
            for symbol in ("N", "O", "S"):
                cmd.color(f"ef_{symbol}", f"{drawn} and elem {symbol}")

    def _polar_h(self):
        polar = np.zeros(len(self.s.xyz), bool)
        moving = set().union(*self.s.motion.bonds) if self.s.motion else set()
        for a, b in moving:  # a proton that goes elsewhere, also from a carbon
            polar[[a, b]] = np.isin(self.s.element[[a, b]], ["H", "D"])
        for a, b in self.s.bonds:
            for h, x in ((a, b), (b, a)):
                polar[h] |= self.s.element[h] in ("H", "D") and self.s.element[x] in ("N", "O")
        return polar

    def _hidden_backbone(self, i, partners):
        """Backbone atoms are drawn only for residues that use them in an interaction."""
        s = self.s
        if not any((s.chain[j], s.resid[j]) == (s.chain[i], s.resid[i]) for x in self.inter for j in x.target_atoms):
            return False  # picked by the user: all of it
        if s.kind[i] == "nucleic":
            back = lambda j: "'" in s.name[j] or s.name[j] in ("P", "OP1", "OP2", "O1P", "O2P")
            return back(i) and not any(back(j) and (s.chain[j], s.resid[j]) == (s.chain[i], s.resid[i]) for x in self.inter for j in x.target_atoms)
        if s.kind[i] != "protein" or s.name[i] not in ("N", "C", "O"):
            return False
        return not any(s.name[j] in ("N", "O", "OXT") and (s.chain[j], s.resid[j]) == (s.chain[i], s.resid[i])
                       for x in self.inter for j in x.target_atoms)

    def _color(self, obj, carbon):
        for symbol in {a.symbol for a in cmd.get_model(obj).atom}:
            if symbol == "C":
                color = carbon
            elif gemmi.Element(symbol).is_metal:
                color = "ef_metal"
            else:
                color = f"ef_{symbol}" if f"ef_{symbol}" in COLORS else "ef_other"
            cmd.color(color, f"{obj} and elem {symbol}")

    def _contact(self, k, flow):
        """Interaction k as a string of beads, largest in the middle (a solid stick for a real bond)."""
        x = self.inter[k]
        a, b = (self.s.xyz[list(t)].mean(0) for t in (x.ligand_atoms, x.target_atoms))
        rgb = INTERACTION_COLORS[x.kind]
        obj = []
        if x.kind in ("metal", "covalent"):
            one, other = self._ends(x)
            middle = (a + b) / 2
            for p, q, tone in ((a, middle, one), (b, middle, other)):
                obj += [cgo.CUSTOM_CYLINDER, *p, *q, 0.24, *tone, *tone, 2.0, 0.0]  # 2 = round cap
        else:
            n = max(4, round(np.linalg.norm(b - a) / 0.38))
            obj += [cgo.COLOR, *rgb]
            for u in (np.arange(n) + flow % 1) / n:  # a bead is born and ends with size 0, so the string can move
                size = (0.10 if x.kind == "hydrophobic" else 0.16) * np.sin(np.pi * u) ** 0.4
                if size > 0.01:
                    obj += [cgo.SPHERE, *(a + (b - a) * u), size]
        cmd.load_cgo([float(v) for v in obj], f"contact{k}", zoom=0)

    def _ends(self, x):
        """The colours of the two halves of a real bond: gold with a metal, else those of its atoms, like every other bond."""
        if x.kind == "metal":
            return [INTERACTION_COLORS["metal"]] * 2
        out, objects = [], " or ".join(n for n in ("lig", "target", "others") if n in cmd.get_names("objects"))
        for i in x.ligand_atoms + x.target_atoms:
            colors = []
            cmd.iterate(f"({objects}) and chain {self.s.chain[i]} and resi {self.s.resid[i]} and name \"{self.s.name[i]}\"", "colors.append(color)", space=dict(colors=colors))
            out.append(cmd.get_color_tuple(colors[0]) if colors else COLORS["ef_H"])
        return out

    # ---------- drawing ----------
    def _camera(self, scene):
        cam = scene.camera
        reach = self.radius + float(np.linalg.norm(cam.center - self.s.xyz[list(self.lig.atoms)].mean(0)))
        near = max(1.0, cam.distance - (reach if scene.front is None else min(scene.front, reach)))
        far = cam.distance + (reach if scene.back is None else min(scene.back, reach))
        # haze runs from 5 A behind the centre to the back plane, so nothing is seen to be cut off there
        cmd.set("fog_start", min(0.99, (cam.distance + 5 - near) / (far - near)))
        cmd.set_view([*cam.rotation.T.flatten(), 0.0, 0.0, -cam.distance, *cam.center, near, far, 0.0])

    def _apply(self, scene):
        """Show everything that is not gone, solid. Returns what is only partly there: [(on/off switch, weight)].
        draw() mixes those in as pictures, because PyMOL's own transparency jumps at both ends of a fade."""
        soft = []

        def show(a, switch):
            switch(a > GONE)
            if GONE < a < 1:
                soft.append((switch, a))

        def toggle(*names):
            def switch(on):
                for n in names + (("sugar",) * bool(self.held) + ("links",) * bool(self.held or self.linked)) * ("residues" in names):
                    (cmd.enable if on else cmd.disable)(n)
                if self.bases:
                    there = cmd.get_names("objects", 1)
                    (cmd.enable if "target" in there and "residues" not in there else cmd.disable)("glass")
            return switch

        op = scene.opacity
        if scene.moment is not None and scene.moment != self.moment:
            self._move(scene.moment)
        if scene.partners != self.partners:
            self._residues(scene.partners)
        for has, obj, key in ((self.has_target, "target", "target"), (self.has_others, "others", "target"), (self.has_residues, "residues", "residues"), (True, "lig", "ligand"), (self.reference, "crystal", "reference")):
            if has:
                show(op[key], toggle(obj))
        if len(self.skin):
            a = op["surface"]
            if a > GONE:
                if "surf" not in cmd.get_names("objects"):  # built only when needed
                    self._surface()
                cmd.set("transparency", 1 - max(a, SURFACE_FLOOR), "surf")
            show(min(1.0, a / SURFACE_FLOOR), toggle("surf"))
        if scene.faded != self.ghosts:
            self._ghosts(scene.faded)
        if scene.faded and op["faded"] < 1:
            self._solid(op["faded"] > GONE)
            if op["faded"] > GONE:
                soft.append((self._solid, op["faded"]))
        else:
            self._solid(True)

        for name in cmd.get_names("objects"):
            if name.startswith("contact"):
                cmd.delete(name)
        by_alpha = {}
        for k, a in scene.interactions.items():
            if a > GONE:
                self._contact(k, scene.flow)
                by_alpha.setdefault(a, []).append(f"contact{k}")
        for a, names in by_alpha.items():
            show(a, toggle(*names))
        return soft

    def _ghosts(self, residues):
        """Remember which target atoms can turn into ghosts."""
        self.ghosts, self.is_solid = residues, None
        cmd.delete("_ghosts")
        atoms = [i for i, r in enumerate(zip(self.s.chain, self.s.resid)) if r in residues and r not in self.linked]  # where a side chain is joined to the ribbon, that is seen
        if atoms and self.has_target:
            cmd.select_list("_ghosts", "target", [self.target_id[i] for i in atoms if i in self.target_id], mode="id")
            cmd.disable("_ghosts")

    def _solid(self, on):
        if on == self.is_solid:
            return
        self.is_solid = on
        for chain, resid in self.bases:
            clear, one = self.clear if on or (chain, resid) not in self.ghosts else 1 - GHOST, f"chain {chain} and resi {resid}"
            for name in ("glass", "sugar")[:1 + ((chain, resid) in self.held)]:
                cmd.set("cartoon_transparency", clear, f"{name} and {one}")
                cmd.set("cartoon_transparency", 1, f"{name} and (name P+O5'+O3' or not byres ({name} and name C1' and rep cartoon))")  # the hair
            if (chain, resid) in self.held:
                cmd.set("stick_transparency", clear, f"links and ({one} or (name P and bound_to (links and {one})))")
        for chain, resid in self.linked:
            cmd.set("stick_transparency", self.clear, f"links and segi protein and chain {chain} and resi {resid}")
        if "_ghosts" not in cmd.get_names("selections"):
            return
        for setting, solid in (("cartoon_transparency", self.clear), ("stick_transparency", 0)):
            cmd.set(setting, solid if on else 1 - GHOST, "_ghosts")

    def _shoot(self, size):
        return Image.open(io.BytesIO(cmd.png(None, width=size[0], height=size[1], ray=1, quiet=1))).convert("RGB")

    def _picture(self, scene):
        soft = self._apply(scene)
        img = self._shoot(self.size)
        # faintest first; groups fading together share one pass
        for weight in sorted({w for _, w in soft}):
            for switch, w in soft:
                if w == weight:
                    switch(False)
            img = Image.blend(self._shoot(self.size), img, weight)
        return img

    def _without_target(self, scene):
        """(the picture without protein, DNA and the like; the same without residues and contacts). What is bonded to the ligand stays in both."""
        near = replace(scene, opacity=scene.opacity | dict(target=0.0, surface=0.0))
        real = {k: a for k, a in scene.interactions.items() if self.inter[k].kind in ("metal", "covalent")}
        if self.has_kept:
            cmd.enable("kept")
        try:
            return self._picture(near), self._picture(replace(near, opacity=near.opacity | dict(residues=0.0), interactions=real))
        finally:
            if self.has_kept:
                cmd.disable("kept")

    def draw(self, scene, path, names=False):
        self._camera(scene)
        img = self.compose(scene, names)
        part = f"{path}.part.png"
        img.save(part, "PNG")
        os.replace(part, path)

    def compose(self, scene, names=False):
        """The picture from where PyMOL looks now, with all that is written on it."""
        img = self._picture(scene)
        if self.cards and scene.closing:
            near, bare = self._without_target(scene)
            far, close = self.cards.fades(scene, self.size)
            img = Image.composite(Image.composite(bare, near, close), img, far.point(lambda v: round(v * scene.closing)))
        for panel, a, card in self.panels(scene, self.size):
            at = place(scene.corner, self.size, panel.size)
            if card and self.glass:
                img = on_glass(img, panel, at, a)
            elif card:
                img.paste(on_white(panel).convert("RGB"), at, Image.new("L", panel.size, round(255 * a)))
            else:
                img.paste(panel, at, panel.getchannel("A").point(lambda v: round(v * a)))
        if names:
            img = self._names(img, scene)
        for words, veil, a in self.cards.layers(scene, self.size) if self.cards else ():
            for layer in (veil, words):
                img.paste(layer, (0, 0), layer.getchannel("A").point(lambda v: round(v * a)))
        return img

    def panels(self, scene, size):
        """[(picture, opacity, on a card?)] of what is written in a corner of a film of this size. The window shows the same."""
        unit, out = text_unit(size), []
        if self.reference and (a := scene.opacity["reference"]) > GONE:
            rows = [("Docked", self.carbon), ("Crystal structure", COLORS[self.crystal])]
            if self.show_rmsd and self.reference.rmsd is not None:
                rows.append((f"RMSD {self.reference.rmsd:.2f} Å", None))
            out.append((labels(rows, unit), a, False))
        if self.distances and scene.told is not None and (a := scene.opacity["residues"]) > GONE and (panel := chart(self.s, self.inter, scene.told, scene.moment, unit, self.ligand_name, self.energy)):
            out.append((panel, a, True))
        return [(x, a * (1 - scene.closing), card) for x, a, card in out if scene.closing < 1]  # the closing card says it in words

    def _names(self, img, scene):
        """The residues by name, and the length of every contact, each where it covers least."""
        img, (w, h), s = img.copy(), self.size, self.s
        unit = text_unit((w, h))
        pen, small, large = ImageDraw.Draw(img), ImageFont.truetype(FONT, round(unit * 0.026)), ImageFont.truetype(FONT, round(unit * 0.034))
        at = lambda xyz: scene.camera.to_screen(np.atleast_2d(xyz))[:, :2] * [h / 2, -h / 2] + [w / 2, h / 2]
        own = set(self.lig.atoms)
        there = {k: x for k, x in enumerate(self.inter) if scene.interactions.get(k, 0) > GONE}
        touched = {(s.chain[i], s.resid[i]) for x in self.inter for i in x.target_atoms}
        rows = []  # (text, where, colour, font)
        for r in sorted({(s.chain[i], s.resid[i]) for x in there.values() for i in x.target_atoms if i not in own} | ((scene.partners or set()) - touched)):
            atoms = np.flatnonzero((s.chain == r[0]) & (s.resid == r[1]) & ~np.isin(s.element, ["H", "D"]))
            side = [i for i in atoms if s.name[i] not in ("N", "C", "O", "P", "OP1", "OP2") and "'" not in s.name[i]]
            if len(atoms):
                rows.append((residue_name(s, atoms[0]), s.xyz[side or atoms].mean(0), (58, 14, 42), large))
        for x in there.values():
            a, b = (s.xyz[list(t)].mean(0) for t in (x.ligand_atoms, x.target_atoms))
            rows.append((f"{x.distance:.2f} Å",  # as in the list; what is drawn of a trajectory is smoothed
                         (a + b) / 2, tuple(round(200 * c) for c in INTERACTION_COLORS[x.kind]), small))
        drawn = at(s.xyz[[i for i in range(len(s.xyz)) if i in own or (s.chain[i], s.resid[i]) in (scene.partners or ())]])
        beads = np.vstack([at(np.linspace(*(s.xyz[list(t)].mean(0) for t in (x.ligand_atoms, x.target_atoms)), 5)) for x in there.values()] or [np.zeros((0, 2))])
        drawn, taken = np.vstack([drawn, beads]), []
        for text, where, color, font in rows:
            x, y = at(where)[0]
            if not (0 <= x <= w and 0 <= y <= h):
                continue
            left, top, right, bottom = pen.textbbox((0, 0), text, font, anchor="mm")
            half = np.array([right - left, bottom - top]) / 2 + unit * 0.006
            c = beside((x, y), half, drawn, taken, (w, h))
            pen.text(tuple(c), text, color, font, anchor="mm", stroke_width=max(1, round(unit / 220)), stroke_fill="white")
        return img

    def visible_fraction(self, scene):
        """Share of the ligand's picture that nothing (at least half opaque) covers."""
        size = tuple(round(240 * x / max(self.size)) for x in self.size)
        solid = {k: float(v >= 0.5) for k, v in scene.opacity.items()}

        def shot(**change):
            self._apply(replace(scene, opacity=solid | dict(reference=0.0) | change, interactions={}))
            return np.asarray(self._shoot(size)).astype(int)

        self._camera(scene)
        for k in ("ray_shadows", "depth_cue"):  # a shadow of the ligand is not the ligand
            cmd.set(k, 0)
        try:
            with_ligand, without = shot(ligand=1.0), shot(ligand=0.0)
            alone = shot(ligand=1.0, target=0.0, surface=0.0, residues=0.0)
        finally:
            for k in ("ray_shadows", "depth_cue"):
                cmd.set(k, SETTINGS[k])
        whole = (np.abs(alone - 255).max(2) > 6).sum()
        return min(1.0, float((np.abs(with_ligand - without).max(2) > 6).sum() / whole)) if whole else 0.0
