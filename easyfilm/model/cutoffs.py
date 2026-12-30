"""Every interaction threshold and where it comes from. Edit here to change the detector.

PLIP = defaults of the Protein-Ligand Interaction Profiler, plip/basic/config.py 3.1.0b1 (checked 2026-12-25),
Schake et al., Nucleic Acids Res. 2025, gkaf361. The papers in brackets are the ones PLIP cites for each value.
Distances in A, angles in degrees.
"""
HBOND_DIST = 3.5          # donor to acceptor; PLIP before its +0.6 A tolerance (Hubbard & Haider 2001)
HBOND_ANGLE_AT_H = 120    # donor-H-acceptor, when hydrogens are in the file; stricter than PLIP (100)
HBOND_ANGLE_HEAVY = 90    # neighbour-donor-acceptor and donor-acceptor-neighbour (McDonald & Thornton, JMB 1994, 238, 777)
PI_DIST = 5.5             # ring centre to ring centre; PLIP (McGaughey 1998)
PI_ANGLE = 30             # deviation from parallel or perpendicular; PLIP
PI_OFFSET = 2.0           # sideways shift of the rings, also used for cation-pi; PLIP
CATION_PI_DIST = 6.0      # charge to ring centre; PLIP (Gallivan & Dougherty 1999)
SALT_BRIDGE_DIST = 5.5    # charge centre to charge centre; PLIP (Barlow & Thornton 1983, +1.5 A)
HALOGEN_DIST = 4.0        # halogen to acceptor; PLIP (Auffinger 2004, +0.5 A)
HALOGEN_ANGLE_DONOR = 165     # C-X-acceptor; PLIP (Auffinger 2004)
HALOGEN_ANGLE_ACCEPTOR = 120  # X-acceptor-neighbour; PLIP (Auffinger 2004)
HALOGEN_ANGLE_DEV = 30        # allowed deviation of both; PLIP
HYDROPHOBIC_DIST = 4.0    # carbon to carbon; PLIP
NEAREST, FARTHEST = 2.0, 7.0  # what the user can choose for these distances; interactions.py looks at atoms up to 9 A from the ligand


def limits(own=()):
    """{kind: largest distance}, with the user's own ones. A bond to a metal and a covalent bond have none: they are bonds."""
    return dict(hbond=HBOND_DIST, salt_bridge=SALT_BRIDGE_DIST, pi_stack=PI_DIST, cation_pi=CATION_PI_DIST, halogen=HALOGEN_DIST, hydrophobic=HYDROPHOBIC_DIST) | dict(own)


def own_limits(chosen):
    """Those of {kind: distance} that are not the usual ones, or ValueError."""
    usual = limits()
    for kind, d in chosen.items():
        if kind not in usual or type(d) not in (int, float) or not NEAREST <= d <= FARTHEST:
            raise ValueError(f"The distance of a contact is written as KIND=NUMBER, with {', '.join(usual)} and {NEAREST} to {FARTHEST} \u00c5, not {kind}={d}.")
    return {kind: float(d) for kind, d in chosen.items() if d != usual[kind]}

# Reading chemistry from bond lengths (typical values: Allen et al., J. Chem. Soc. Perkin Trans. 2 1987, S1)
METAL_CARBON_SLACK = 0.15  # a metal-carbon bond is at most this much longer than the covalent radii (Cordero 2008)
CARBONYL_MAX = 1.30       # a one-neighbour O closer than this to C is C=O or carboxylate, never a donor
NITRILE_MAX = 1.20        # a one-neighbour N closer than this to C is a nitrile, never a donor
AROMATIC_BOND_MAX = 1.45  # every bond of an aromatic five-ring
AROMATIC_S_BOND_MAX = 1.80
SIX_RING_BOND_MAX = 1.55  # six-rings are recognised by flatness; this only excludes broken geometry
SUBSTITUENT_PLANARITY = 0.3  # atoms attached to an aromatic ring lie this close to its plane
RING_PLANARITY = 0.1      # largest distance of a ring atom from the ring plane
PYRAMIDAL = 0.25          # a three-bonded N further than this from its neighbours' plane is sp3
