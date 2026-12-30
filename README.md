<p align="center">
  <img alt="easyFILM" src="docs/images/logo.png" width="460">
</p>

<h3 align="center">Films of ligands and their targets: how they bind, interact and react</h3>

<p align="center">
  <a href="LICENSE"><img alt="License: GPL-3.0" src="https://img.shields.io/badge/license-GPL--3.0-1c86cc?style=flat-square"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-1c86cc?style=flat-square">
  <img alt="Tested on Linux" src="https://img.shields.io/badge/tested%20on-Linux-22c3c8?style=flat-square">
  <img alt="Drawn with PyMOL" src="https://img.shields.io/badge/drawn%20with-PyMOL-22c3c8?style=flat-square">
  <img alt="Status: released" src="https://img.shields.io/badge/status-released-2ea44f?style=flat-square">
  <img alt="Views" src="https://hits.sh/github.com/Abdelazim-Abdelgawwad/easyFILM.svg?style=flat-square&label=views&color=1c86cc">
</p>

<p align="center">
  <a href="#install">Install</a> &nbsp;|&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;|&nbsp;
  <a href="#what-you-can-film">What you can film</a> &nbsp;|&nbsp;
  <a href="docs/guide.md">Guide</a> &nbsp;|&nbsp;
  <a href="#citing">Citing</a>
</p>

<p align="center">
  <a href="docs/images/Pt-N7.mp4"><img alt="Platinum binds N7 of a guanine in DNA while its water leaves" src="docs/images/Pt-N7.webp" width="100%"></a>
</p>

<p align="center"><b>A reaction, found and filmed by the program.</b> Platinum binds N7 of a guanine while its water leaves.<br>
Click for the <a href="docs/images/Pt-N7.mp4">full film</a>.</p>

**The goal of easyFILM is to give you a good video for your presentation**, for a talk,
a lecture or a post, without having to learn how to make one.

Open a structure or a trajectory. easyFILM finds the ligand, works out its contacts
with the protein, DNA or RNA, plans the camera and draws the film. No scripting is
needed.

- **Any ligand.** Metal complexes are treated as whole ligands, with their bonds to
  the metal drawn. Ligands without a metal work the same way.
- **Reactions.** Bonds that form or break in a simulation are found by themselves.
  The film slows down, the camera moves closer, and the length of the bond runs
  along as a curve. When two bonds change, the camera looks for a side from which
  both are seen.
- **Films and figures.** Films in 1920x1080, or upright and square for a phone or a
  post; 3600-pixel pictures with residue names and distances; and 2D diagrams.

<p align="center"><img alt="The easyFILM window" src="docs/images/window.png" width="860"></p>

## Examples

### Platinum binds DNA

The film at the top comes from a simulation of a Ru(II)–Pt(II) complex with DNA.
Before the reaction the platinum carries a water molecule; at the end it is bound to
N7 of guanine DG8. Both bonds were found by the program, and their lengths are
those of the simulation.

The photobinding of these complexes to DNA is studied in:

> A. M. A. Abdelgawwad, D. Roca-Sanjuán, M. E. Alberto, A. Francés-Monerris,
> *Intercalation Favors DNA Covalent Photobinding in Photoresponsive Dual PDT/PCT
> Bimetallic Assemblies*, J. Chem. Inf. Model. **2026**, 66 (12), 7154–7167.
> [doi:10.1021/acs.jcim.6c00922](https://doi.org/10.1021/acs.jcim.6c00922)

### The same reaction on its free energy profile

<p align="center"><img alt="Platinum near N7 of guanine DG8, with a dot at the top of the free energy barrier" src="docs/images/energy.png" width="860"></p>

Give easyFILM the free energy profile you computed, here from umbrella sampling and
WHAM, and it is drawn in the film. The dot follows the Pt–N7 distance: here it is
2.82 Å, at the top of the barrier. The dot shows where the frame is on the profile,
not the energy of that single frame.

### Which residues touch the ligand, and when

<p align="center"><img alt="Contacts of the complex with each DNA residue over the simulation" src="docs/images/contacts.png" width="860"></p>

One picture for the whole simulation. The hydrogen bond with DG8 gives way to the
bond with platinum, while the neighbouring bases stack on the complex. This is the
same umbrella sampling run, so the percentages describe its frames, not how long a
contact lasts without the bias.

### The contacts as a 2D diagram

<p align="center"><img alt="The Ru(II) complex of 3FXZ drawn flat, with the residues it touches and the distances" src="docs/images/diagram.png" width="560"></p>

For a paper, with text that can be read in print. Metal complexes are drawn with their
bonds to the metal, and every contact has its length in Å. Here it is PDB entry 3FXZ.

1. Open a structure, a docked pose or a trajectory.
2. In the list of contacts, click those your figure does not need.
3. Choose **2D diagram**. The drawing opens in its own window, so you see it first.
4. **Save** keeps it as PNG (600 dpi), PDF or SVG.

A structure with its hydrogens, such as a docked pose, gives the best double bonds. Most
crystal structures have none, so look the double bonds over before you publish.

### A picture with names and distances

<p align="center"><img alt="The Ru(II) complex of 3FXZ in its pocket, with the names of the residues and the length of every contact" src="docs/images/names.png" width="860"></p>

Turn the molecule as you like it, tick **Names and distances in pictures**, and choose
**Save a picture**. It is 3600 pixels along the longer side.

### Nine docked poses side by side

<p align="center"><img alt="Nine docked poses of the Ru(II) complex in PAK1, from the same side, with their contacts counted" src="docs/images/poses.png" width="860"></p>

The Ru(II) complex of 3FXZ, docked into PAK1 with easyFFDock. All poses are seen from the
same side; [how to make this picture](#compare-docked-poses-side-by-side).

### A Ru(II) complex in PAK1 kinase (3FXZ)

<p align="center">
  <a href="docs/images/3FXZ.mp4"><img alt="A film of the Ru(II) complex in PAK1 (PDB 3FXZ)" src="docs/images/3FXZ.webp" width="100%"></a>
</p>

Made from the PDB entry alone, with `easyfilm make tests/data/3FXZ.pdb -o films`.
Four hydrogen bonds are red and three hydrophobic contacts are grey. Shown at one and
a half times the speed; click it for the [full film](docs/images/3FXZ.mp4).

## What you can film

| You have | You get |
|----------|---------|
| A complex, by its PDB code or from a file | the ligand and its contacts |
| A docked pose, such as one from easyFFDock | the same, for the docked ligand |
| Several docked poses | one picture with up to nine of them side by side |
| A docked pose and a crystal structure | both ligands together, with the RMSD if you want it |
| A topology and a trajectory (Amber, GROMACS, CHARMM/NAMD) | the simulation, with contacts that come and go |
| A reaction, such as umbrella sampling or QM/MM | each bond forming or breaking, with its length on the screen |
| A paper to illustrate | a picture of the view you choose, with names and distances if you want them |

Contacts found: hydrogen bonds, π stacking, cation–π, salt bridges, halogen
bonds, hydrophobic contacts, and metal or covalent bonds to the target.

## Install

Needs Linux and conda (Miniforge or Miniconda). No GPU is needed. Tested on Ubuntu and on
clusters with PBS and Slurm.

```bash
git clone https://github.com/Abdelazim-Abdelgawwad/easyFILM.git
cd easyFILM
conda env create -f environment.yml
conda activate easyfilm
```

## Quick start

```bash
easyfilm
```

Choose **Open a structure**, take `tests/data/3FXZ.pdb`, and choose
**Make a draft**.

### Get a better film with "Use this view"

easyFILM chooses a camera by itself, but you know best what your film should
show. Turn and zoom the molecule with the mouse until the interaction is clear,
then choose **Use this view**. The whole film is planned again around your view:
it still starts with the whole structure and moves in, but ends at the close-up
you chose. **Automatic view** goes back.

### Choose the ligand

easyFILM lists the ligands it finds, the one with the most contacts first, and starts
with that one. A metal complex counts as one ligand, also if it has several residues.

- **From the list.** Under **Ligand**, click another one.
- **Any other residue.** Write it as `chain:number` in the box below the list and press
  Enter: `A:301` is residue 301 of chain A. This works for amino acids and DNA or RNA
  bases too: the film is then about that residue and its contacts, with the drug as well
  as with the residues around it. Try `A:189` in `tests/data/3PTB.pdb`.
- **Without a window.** `easyfilm list complex.pdb` shows the ligands. A line such as
  `BEN  chain A 1` means `--ligand A:1`.

Use the chain and the number, not the residue name: `MOL` or `BEN` alone is not accepted,
because a file can hold several with the same name. In a trajectory without chains, use
the chain letter that the list shows, usually `A`, as in `A:43`. In a PDB file without
chains, write only `:43`.

### Compare docked poses side by side

One picture, not a film, with 2 to 9 poses seen from the same side:

1. Open the protein, or one of the docked complexes. The menu entry is grey until
   something is open.
2. Choose **Open**, then **Docked poses, side by side**.
3. Hold Ctrl and click the pose files, 2 to 9 of them. Each holds a whole complex, or
   only the ligand if it belongs to the open protein.
4. The picture opens in its own window; **Save** keeps it as PNG.

Above each pose you see its number, taken from the file name, and its contacts, such as
"1 hydrogen bond, 1 hydrophobic contact". The number is only a name: easyFILM does not score or
rank the poses.

### Also in the window

- Click a residue in the picture to see its name and show it as sticks; click it
  again to hide it.
- Click a contact in the list to leave it out of the film.
- Choose how the protein and the ligand look, and the colour of the ligand's carbons.
- Write a PDB code on the first page, such as 3FXZ, and the entry is downloaded.
  For the next one, choose **Open**, then **A PDB code**.
- Choose 9:16 or 1:1 beside the length for a film for a phone or a post. The camera is
  fitted to the new shape, so the ligand and its contacts stay in the picture.
- **Add a docked pose** takes a ligand that has its own file. **Add the crystal structure**
  shows the crystal ligand beside yours, with the RMSD; **Show in the film** writes it in
  the film.
- **Distances**, beside the contacts: up to which distance a hydrogen bond, a hydrophobic contact
  and the others count, if your work uses other limits than the usual ones.
- **Title and closing card**: write your own title, name and group. The card at the end lists
  what was found: the contacts, or for a reaction the bonds that form and break. When a bond
  forms, the camera moves close to it there and shows the whole residue it is with.
- **Save contacts** writes all contacts and their lengths as a table (CSV), or **As text for
  a paper**: what was done, with the limits used, the distances and the references.
- **Save project** keeps your view, looks and choices; open the file later to go on.
- **Make the film** also writes a smaller copy for LinkedIn and similar sites.
- With a trajectory, **Save contacts**, then **Over time, as a picture**, shows which
  residues touch the ligand, when, and in how many of the frames.
- With a reaction, **Add an energy profile** puts your free energy curve in the film,
  with a dot that follows the bond. The file is the output of WHAM, or two columns:
  the distance in Å and the energy.
- With a reaction, **Save reaction** makes one picture for a paper: before,
  during and after, with the lengths of the bonds. **Ligand name shown** is what the
  ligand is called there and in the film, for example "Ru-Pt complex" instead of "mol".

<p align="center"><img alt="Before, during and after platinum binds N7, with the lengths of both bonds" src="docs/images/reaction.png" width="860"></p>

### Without a window

| Goal | Command |
|------|---------|
| Make a quick draft | `easyfilm make complex.pdb --draft -o films` |
| A structure from the PDB | `easyfilm make 3FXZ -o films` |
| An upright film for a phone | `easyfilm make complex.pdb --shape tall -o films` |
| A 2D diagram instead of a film | `easyfilm make complex.pdb --diagram pdf -o figures` |
| Docked poses side by side | `easyfilm poses pose1.pdb pose2.pdb --target receptor.pdb -o figures` |
| See which ligands are in a file | `easyfilm list complex.pdb` |
| Choose the ligand | `easyfilm make complex.pdb --ligand A:1301 -o films` |
| A longer film, in seconds | `easyfilm make complex.pdb --length 30 -o films` |
| Make the film of a saved project | `easyfilm render my_project.json -o films` |
| Film a pose from easyFFDock | `easyfilm make receptor.pdb --pose run1_pose1.pdb -o films` |
| Add its crystal structure and the RMSD | `... --reference crystal.pdb --show-rmsd` |
| Film a trajectory | `easyfilm make complex.prmtop --trajectory run.nc -o films` |
| A picture of a reaction instead of a film | `... --trajectory run.nc --reaction-summary` |
| A picture of the contacts over time instead of a film | `... --trajectory run.nc --contacts-over-time` |
| A text for the methods section of a paper | `easyfilm make 3FXZ --methods -o films` |
| Your free energy profile in the film | `... --trajectory run.nc --energy-profile wham.dat` |
| Name the ligand beside its distances | `... --trajectory run.nc --ligand-name "Ru-Pt complex"` |
| Other limits for the contacts | `... --limit hbond=3.0 --limit hydrophobic=3.5` |
| A title and a closing card | `... --title "My complex" --subtitle "QM/MM" --author "My name" --group "My group"` |
| Change the look | `--protein-look glass --ligand-look cpk --ligand-color dark` |

A 20 s film of 3FXZ took 8 minutes as a draft and 34 minutes in 1920x1080 on 12
processor cores. Large systems take several times as long.

The [guide](docs/guide.md) explains trajectories, crystal structures, how each contact
is counted, and the checks easyFILM makes.

## Part of a family

easyFILM completes [easyPARM](https://github.com/Abdelazim-Abdelgawwad/easyPARM) and
easyFFDock (coming soon): one gives the
metal complex its force field, one docks it, and easyFILM shows the result.

| Step | Program | What you get |
|------|---------|--------------|
| 1. Parameters | easyPARM | the Amber force field of the metal complex |
| 2. Docking | easyFFDock | the docked pose, `run1_pose1.pdb` |
| 3. Film | **easyFILM** | a film of the pose, of the pose beside its crystal structure, or of the simulation |

It also works alone: any PDB or mmCIF file with a ligand will do, with or
without a metal.

## Citing

easyFILM is not yet published; the full reference will be given here.

> Abdelazim M. A. Abdelgawwad, *easyFILM: Films of Ligand Interactions from
> Structures and Trajectories*. https://github.com/Abdelazim-Abdelgawwad/easyFILM

If your complex was parameterized with easyPARM, please cite it as well:

> A. M. A. Abdelgawwad, A. Francés-Monerris, *easyPARM: Automated, Versatile,
> and Reliable Force Field Parameters for Metal-Containing Molecules with Unique
> Labeling of Coordinating Atoms*, J. Chem. Theory Comput. **2025**.
> doi:10.1021/acs.jctc.4c01272

## License

GPL-3.0 — see [LICENSE](LICENSE). The typeface Poppins has its own open licence,
in `easyfilm/app/fonts/OFL.txt`.
