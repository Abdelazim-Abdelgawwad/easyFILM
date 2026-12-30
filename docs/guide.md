# easyFILM guide

Open a structure or a trajectory, and get a film of how a ligand binds, interacts and reacts with a protein, DNA, RNA
or lipids. Metal complexes are treated as whole ligands. No scripting.

The film shows the whole structure, moves in to the ligand, lets the contacts appear one kind after another as strings
of beads, and goes slowly around the ligand. The protein is white, nucleic acids are teal, and only the ligand and its
contacts have strong colours. Parts that would hide the ligand turn to glass.

## A first film

1. Start the program: `easyfilm`
2. Choose **Open a structure** and take `tests/data/3FXZ.pdb`, or write the code of a PDB entry and choose **Download**. Entries are kept in
   the folder `easyFILM` in your home folder, and are loaded from the internet only once. Later, both are under **Open**.
   If it is not the ligand you want, click another one in the list, or write a residue as `chain:number`, for example `A:301`, and press Enter.
   An amino acid or a DNA or RNA base can be chosen too. Its contacts with the drug and with other residues are then shown, but not its bonds to its neighbours in the chain.
3. Look at the contacts on the left. Click a bead to leave a contact out of the film.
4. Drag the hexagon along the string to see the film. If you want another close-up, turn the molecule with the mouse
   and choose **Use this view**. The film is planned again around it; this is the best way to a better film if the automatic
   camera does not show what matters to you. **Automatic view** goes back.
5. Under **Look**, choose how the protein (Porcelain, Glass, Glass surface, Coloured by shape) and the ligand (Licorice, CPK, Spheres)
   are drawn. **Its carbons** sets the colour of the carbon atoms of the ligand: violet, dark grey, light grey, pink or brown. It only
   sets the ligand apart; the other atoms keep their usual colours.
6. Choose **Make a draft** for a small, quick film, or **Make the film** for 1920x1080. The box before
   the length sets the shape: 16:9 for a talk, 9:16 (1080x1920) for a phone, or 1:1 (1080x1080) for a post. The camera is planned for
   that shape, and the window shows what will be in the film.

**Save a picture** draws what you see in the window, with its contacts, as a PNG for a paper: 3600 pixels along the longer
side, which is 30 cm at 300 dpi or 15 cm at 600 dpi. With **Names and distances in pictures** it also names the residues in contact
and writes the length of every contact beside it. In a trajectory this is the mean length while the contact is there, as in the table.

**2D diagram** draws the ligand flat, with the residues around it and the length of each contact in Å. It opens in its own window; **Save** there
keeps it as PNG (600 dpi), PDF or SVG. It shows the contacts that are on in the list, so leave out what your figure does not need, and choose
**2D diagram** again. At its own size, at most 17.8 cm (the full width of a journal page), no text is smaller than 8 pt; do not shrink it in the
paper. In a trajectory the length is the mean while the contact is there, with the share of the frames.
Bonds and rings come from the structure, and double bonds from the valences. If the file has no hydrogens, as most crystal structures,
they are judged from lengths and angles, so look them over; a docked pose with its hydrogens gives a better drawing. Bonds to a metal have no
direction in space here. Parts of the ligand that are not bonded to the rest are not drawn.

**Click a residue** in the picture to read its name and its contacts. A residue without contacts is then shown as sticks, in the
film and in pictures; click it again to hide it.

The films are saved next to the structure, in a folder that ends in `_films`, together with the project (`.json`) and
the contacts as a table (`.csv`). The full film comes with a second, smaller mp4 for LinkedIn and similar sites.

**Title and closing card** opens a page on the left. The title stands over the first seconds and goes before the camera moves in. The
closing card adds 4 seconds after the film. If a bond of the ligand forms or breaks in a trajectory, it says which, with its length in a typical
frame before and after; otherwise it lists the contacts that are on in the list, in a trajectory with the share of the frames. The RMSD is
there if **Show in the film** is on. When a bond has formed, the camera turns slowly to where its neighbours do not cover it, and goes close:
the ligand around the bond and the whole residue it is with stay in the picture, a far end of a large ligand may not. With your own view it
does not go close, and the whole ligand stays. Every word can be yours, and an empty field is not shown. The program cannot know how a trajectory was
made (MD, QM/MM), so write that in the subtitle. On its way to the closing
card the camera turns a little (at most 36 degrees) if a contact would be hidden there, also with your own view, and the contacts stay
beside the words. Only what is next to the words fades. The window shows the same, and while you turn the molecule the words on plain white. On the command
line: `--title`, `--subtitle`, `--closing`, `--heading`, `--author`, `--group`, `--no-found`, `--no-made-with`.

**Save contacts**, **As text for a paper**, or `--methods` instead of a film, writes a text for the methods section: the limits used for the
contacts that are on in the list, their distances, and the references. Read it before you use it; how the structure was made is for you to add.

## A docked ligand and its crystal structure

If the docked ligand has its own file, open the protein and choose **Add a docked pose**. **Add the crystal structure**
takes the complete structure, or a file with only its ligand. The crystal ligand appears beside yours near the end of the
film, thinner and in one colour: teal, or rose if there is DNA or RNA, which is teal already. A complete crystal structure
is laid over yours by its protein or nucleic acid; a file with only a ligand is taken as it is.

The RMSD is over heavy atoms, with equivalent atoms counted once and without fitting the ligand. It is in the film only if
you choose **Show in the film**, below the names of the two ligands from the moment the crystal ligand appears. There is none if the two ligands do not have the same atoms and bonds.

## Several docked poses

Open the protein, or one of the complexes, choose **Open**, **Docked poses, side by side**, and take 2 to 9 files. Each holds a complex, or only
a ligand that belongs to the open protein. You get one picture with all poses from the same side and their contacts counted; **Save** keeps it.
The order is by the number in the name. The number is not a score, and easyFILM does not rank the poses.

## A trajectory

Choose **Open**, take the topology (prmtop, parm7, psf, gro, tpr or top), and then its trajectory (nc, dcd, xtc, trr ...). With a
PDB file, open it and choose **Add a trajectory**. The film shows the whole structure, moves in, and plays the trajectory.

- 300 frames are used, evenly spread. Water and free ions are left out, molecules cut by the periodic box are put together,
  and the backbone around the ligand is held still. What you see is smoothed; contacts and distances come from the frames as they are.
- The list says in what share of these frames a contact is there. One that is there in less than 30 % is left out, except a real bond.
- DNA or RNA without protein lies across the screen, seen from its side.
- Bonds near the ligand are found again in every frame, so one that forms or breaks (umbrella sampling, QM/MM) is shown when it
  happens: with DNA, an amino acid, a cofactor, a metal, water, within the ligand, or a proton that moves. The bonds listed in the
  topology do not matter for this. A bond without a metal forms at 0.3 Å over the sum of the covalent radii. There the film slows down and the camera goes closer to that bond, then back. Otherwise it keeps the whole ligand in the
  picture. This is so with your own view too; it goes closer from the same side.
  The residue that is bonded to the ligand is drawn like the ligand, and never turns to glass.
- The length of such a bond is written in a corner of the film with its curve over the whole trajectory, two bonds at most, those of a proton last. The numbers
  are those of the frame named below them, not smoothed. A length far above that of a bond leaves the curve at the top. Untick
  **Length of the changing bond in the film**, or add `--no-distance`, to leave it out.
- **Add an energy profile**, or `--energy-profile FILE`, shows a free energy profile you have computed instead of that curve. easyFILM does not
  compute it. The file is what WHAM writes, or two columns: the length of the first bond named in the box, in Å, and the energy.
  Other coordinates, such as a difference of two distances, are not possible yet; a file whose range does not fit is refused. The unit is written only if the file has the
  probabilities from which it follows (kcal/mol or kJ/mol). Frame numbers are not written then. The dot is at the length the bond has at that moment: it says where on the
  profile the frame is, not the energy of the frame. It moves smoothly, while the numbers above it change twice a second. Bins without data are gaps.
- **Save contacts**, **Over time, as a picture**, or `--contacts-over-time` instead of a film, shows for each residue when it touches the
  ligand. "94% of frames" means: in 94 of 100 of the frames looked at, at least one contact of any kind is there. Residues below 30% are left out; contacts
  hidden in the list are still counted. In umbrella sampling or another biased run this is not how long the contact lasts in reality.
- **Save reaction**, below the contacts, or `--reaction-summary` instead of a film, makes one picture for a paper: before,
  during and after the change, from the same side, with the lengths of at most two bonds over the trajectory. It is offered only if a
  bond forms or breaks. These are single frames as they are in the file, not smoothed, so what is drawn is what is written. Every frame
  near the change is looked at (at most 200) for one in which the bonds are half way. If there is none, the panel is called "Just after";
  if two bonds change one after the other, it is "Between". A length above the scale leaves the curve at the top.
- **Ligand name shown**, or `--ligand-name`, is what the film and the reaction summary call the ligand beside these lengths, for example
  "Ru-Pt complex" instead of the "mol43" of the file. At most 30 characters; superscripts such as ⁺ and Greek letters are not in the font.
- Umbrella windows joined in one file are steps along a coordinate, not time. The film passes from one to the next smoothly.
- Not yet: a membrane kept level, and a docked pose or crystal structure together with a trajectory.

## Without a window

    easyfilm list tests/data/3FXZ.pdb
    easyfilm make tests/data/3FXZ.pdb --draft -o films
    easyfilm make tests/data/5GWI.pdb --ligand A:1301 --length 30 -o films
    easyfilm make protein.pdb --pose docked.pdb --reference crystal.pdb --show-rmsd -o films
    easyfilm make tests/data/3FXZ.pdb --protein-look glass --ligand-look cpk --ligand-color dark -o films
    easyfilm make complex.prmtop --trajectory run.nc -o films
    easyfilm make 3FXZ --shape tall -o films
    easyfilm make tests/data/3FXZ.pdb --diagram pdf -o figures
    easyfilm poses run1_pose1.pdb run1_pose2.pdb run1_pose3.pdb --target protein.pdb -o figures
    easyfilm render my_project.json -o films

A film with the same settings and the same file name takes the place of the one before, also if the structure file has changed since.

If a film is stopped, start it again with the same settings and folder: it goes on from the pictures it already has.

## How long it takes

Pictures are ray traced on the processor. On 12 cores, a 20 s film of 3FXZ (one protein chain) took 8 minutes as a
draft and 34 minutes in full size (with the glass surface about two hours, estimated from single pictures); 5GWI (two chains with DNA) takes several times as long.

## What the contacts mean

Distances are in Å, between the two atoms, or between the two centres for rings and charged groups.

| Contact | Beads | Counted when |
|---|---|---|
| Hydrogen bond | orange-red | donor to acceptor at most 3.5, with suitable angles |
| Pi stacking | violet | ring centres at most 5.5 apart, parallel or at right angles within 30°, shifted at most 2.0 |
| Cation and ring | orange | charge to ring centre at most 6.0, shifted at most 2.0 |
| Salt bridge | pink | opposite charges at most 5.5 apart |
| Halogen bond | blue-green | halogen to acceptor at most 4.0, with suitable angles |
| Hydrophobic contact | grey | carbon to carbon at most 4.0 |
| Metal or covalent bond to the target | solid stick | from the file, or by the sizes of the atoms |

**Distances**, beside **Contacts**, changes the distance of each kind, from 2.0 to 7.0 Å; the angles stay as they are. The film, the list, the 2D
diagram, the pictures and the text for a paper then all use it, the text says that it was set for this work, and a saved project keeps it. With a
trajectory the contacts are looked for again in every frame, which takes as long as opening it. A hydrophobic limit below about 3.6 Å leaves
few contacts, because two carbon atoms that touch are already 3.4 Å apart. On the command line: `--limit hbond=3.0 --limit hydrophobic=3.5`.
The names are `hbond`, `salt_bridge`, `pi_stack`, `cation_pi`, `halogen` and `hydrophobic`.

All limits and their sources are in `easyfilm/model/cutoffs.py`. The metal bonds inside the ligand are drawn but not
listed: they are part of the ligand.

The beads move so that the eye finds them. The direction has no meaning.

**inferred** means that the file does not hold everything needed to be sure. Most crystal structures have no hydrogen
atoms, so a hydrogen bond is judged from the heavy atoms alone. easyFILM never adds hydrogens by itself.

## Checks

Before drawing, easyFILM checks that the ligand is in the picture, large enough and not hidden, and that the camera moves
calmly. If a close-up fails, it tries the next best one. After drawing it looks for pictures that flicker and draws those
again. Your own view is never changed; you are only told what is wrong with it.

## Limits

- A reaction is looked for within 6 Å of the ligand. Water that reacts is kept if it bonds to the ligand, not if only to the protein.
- One structure or trajectory per film, and no captions yet.
- Charges of the ligand are known only if the file gives them, so salt bridges of an uncharged-looking ligand are missed.
- In a structure, water never counts as a contact, also not water that is bound to the metal, unless it has the residue name of the complex.
- Distances are measured in the structure as it is. They are not energies.
- Trajectories have been tested with Amber files (parm7 and dcd). GROMACS and CHARMM/NAMD files are read, but no real run of
  theirs has been tried yet, and no membrane.

## Tests

    python -m pytest

