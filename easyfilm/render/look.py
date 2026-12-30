"""Colours of the film; no PyMOL here, the window uses them too."""


def _rgb(**colors):
    return {k: tuple(int(v[i:i + 2], 16) / 255 for i in (0, 2, 4)) for k, v in colors.items()}


# The "porcelain" look: a white ceramic protein, colour only for nucleic acid, ligand and contacts.
COLORS = _rgb(
    ef_ligC="7A1F5C", ef_metal="E0A21B", ef_N="2966C7", ef_O="E03038", ef_Cl="4DBF40", ef_F="6FC9D6", ef_S="E8C22E",
    ef_P="F28019", ef_other="999999", ef_H="EBEBEB",
    ef_loop="E9E4DE", ef_helix="EDE8E2", ef_sheet="DDD6CE", ef_nucleic="2F9E94", ef_base="7CC7BE", ef_lipid="D9CBA8",
    ef_resC="B9B2AA", ef_guest="A79CA6", ef_crystal="6CC4B8", ef_crystal_na="E88FB4", ef_surf="BFDDEF",
    ef_glass="BFDCEB", ef_blue="7FAED6", ef_sand="EDBE72",
)
INTERACTION_COLORS = _rgb(
    hbond="F0563A", pi_stack="6C4BD1", cation_pi="E58A00", salt_bridge="D81B72", halogen="0E9AA7", hydrophobic="8C8C96",
    metal="E0A21B", covalent="595959",
)
KIND_NAMES = dict(metal="Metal bonds", covalent="Covalent bonds", hbond="Hydrogen bonds", salt_bridge="Salt bridges",
                  pi_stack="Pi stacking", cation_pi="Cation and ring", halogen="Halogen bonds", hydrophobic="Hydrophobic contacts")

# What the user can choose; the first is the default.
PROTEIN_LOOKS = {  # name: (helix, sheet, loop, transparency, opacity of the surface)
    "porcelain": ("ef_helix", "ef_sheet", "ef_loop", 0.0, 0.0),
    "glass": ("ef_glass", "ef_glass", "ef_glass", 0.6, 0.0),
    "surface": ("ef_helix", "ef_sheet", "ef_loop", 0.0, 0.3),
    "colour": ("ef_blue", "ef_sand", "ef_loop", 0.0, 0.0),
}
LIGAND_COLORS = _rgb(violet="7A1F5C", dark="4A4A4F", light="A9A9AE", pink="E27BB1", brown="8A5A3C")  # of its carbons; the first is the default
LIGAND_LOOKS = {  # name: (stick radius, size of the atoms, size of the metals); None: no ball
    "licorice": (0.24, None, 0.42),
    "cpk": (0.13, 0.27, 0.42),
    "spheres": (0.24, 1.0, 1.0),
}
