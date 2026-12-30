"""The window. It holds one Project; everything shown follows from it."""
import gc
import os
import shutil
import sys
import time
from dataclasses import replace

from PyQt5 import QtCore, QtGui, QtWidgets

from ..film.timeline import CLOSING, FPS, MIN_LENGTH, build_film, frames_of, spans, story, with_contacts, with_look
from ..model.cutoffs import FARTHEST, NEAREST, limits, own_limits
from ..model.download import fetch
from ..model.interactions import contact_key, residue_name, to_csv
from ..model.methods import save_methods
from ..model.trajectory import TOPOLOGIES
from ..model.structure import LoadError
from ..project import Project, card_text, ligand_name
from ..render.cards import Cards, found
from ..render.chart import curves
from ..render.contacts import contacts_over_time
from ..render.job import DiagramJob, PictureJob, PosesJob, RenderJob, SummaryJob
from ..render.look import KIND_NAMES, LIGAND_COLORS, LIGAND_LOOKS, PROTEIN_LOOKS
from ..render.sizes import SHAPES, aspect
from .theme import LOOK_NAMES, STYLE, load_fonts
from .widgets import BeadLine, Choice, ContactList, FileRow, Framed, PlayButton, Preview, StartPicture, Wordmark, icon

Qt = QtCore.Qt
TRAJECTORIES = "Trajectories (*.nc *.ncdf *.dcd *.xtc *.trr *.mdcrd *.crd);;All files (*)"
FILES = "Structures and topologies (*.pdb *.ent *.cif *.mmcif *.pdb.gz *.cif.gz *.prmtop *.parm7 *.top *.psf *.gro *.tpr);;easyFILM projects (*.json);;All files (*)"
STAGES = {"waiting": "Starting", "checking": "Checking the camera", "drawing": "Drawing", "looking for flicker": "Looking for flicker", "making the film": "Writing the mp4", "done": "Done",
          "drawing the picture": "Drawing the picture. This can take a minute or more"}
PICTURE = 3600  # pixels along the longer side: 30 cm at 300 dpi
KINDS = {".png": "PNG pictures (*.png)", ".pdf": "PDF (*.pdf)", ".svg": "SVG (*.svg)"}
LONGEST = 120   # seconds in the length box; a project can ask for more


class Work(QtCore.QThread):
    """Run a function away from the window; report the result or the error."""
    ready, failed = QtCore.pyqtSignal(object), QtCore.pyqtSignal(str)

    def __init__(self, function):
        super().__init__()
        self.function = function

    def run(self):
        try:
            self.ready.emit(self.function())
        except Exception as e:
            self.failed.emit(str(e) or type(e).__name__)


class Window(QtWidgets.QMainWindow):
    def __init__(self, viewer=None, job=RenderJob, picture=PictureJob, summary=SummaryJob, diagram=DiagramJob, poses=PosesJob):
        super().__init__()
        self.make_job, self.make_picture, self.make_summary, self.make_diagram, self.make_poses, self.job, self.works = job, picture, summary, diagram, poses, None, set()
        self.asking = None  # the box in which a file is chosen, while it is there
        self.preview = self.to_show = None  # to_show: title, name and folder of a picture that is shown before it is saved
        self.job_project, self.job_name, self.turned, self.reading = None, "", False, False
        self.then = None  # where to go when the film is planned: "start" or "end"
        self.project = self.loaded = self.reference = self.film = self.last_film = None
        self.ligands, self.request, self.opening = [], 0, 0  # numbers of the newest film and the newest opening asked for
        self.setWindowTitle("easyFILM")
        self.setWindowIcon(QtGui.QIcon(icon(256)))
        self.setStyleSheet(STYLE)
        self.resize(1360, 860)
        self.setAcceptDrops(True)
        self._build(viewer)
        self.start_button.setFocus()
        self.rebuild = QtCore.QTimer(self, singleShot=True, interval=250, timeout=self._make_film)
        self.watch = QtCore.QTimer(self, interval=300, timeout=self._look_at_job)
        self.clock = QtCore.QTimer(self, interval=33, timeout=self._next_frame)
        self.strip = QtCore.QTimer(self, singleShot=True, interval=400, timeout=self._take_pictures)
        self._enable()

    # ---------- layout ----------
    def _build(self, viewer):
        def button(text, act, main=False, **k):
            b = QtWidgets.QPushButton(text, clicked=lambda *_: act(), **k)
            if main:
                b.setObjectName("main")
            return b

        def column(*margins, w=None):
            w = w or QtWidgets.QWidget()
            box = QtWidgets.QVBoxLayout(w)
            box.setContentsMargins(*margins)
            return w, box

        label = lambda text, name: QtWidgets.QLabel(text, objectName=name)
        self.pages = QtWidgets.QStackedWidget()  # the start picture, and the cinema
        self.setCentralWidget(self.pages)
        start, box = column(76, 60, 60, 60, w=StartPicture())
        box.addStretch()
        mark = QtWidgets.QLabel()
        mark.setPixmap(icon(92))
        box.addWidget(mark)
        box.addSpacing(18)
        box.addWidget(Wordmark(92, line=True))
        box.addSpacing(8)
        box.addWidget(label("See how ligands bind, interact and react.", "lead"))
        box.addSpacing(30)
        self.start_button = button("Open a structure", self.ask_open)
        self.start_button.setObjectName("start")
        box.addWidget(self.start_button, 0, Qt.AlignLeft)
        box.addSpacing(12)
        self.start_note = label("PDB or mmCIF. You can also drop the file here.", "note")
        self.start_note.setWordWrap(True)
        self.start_note.setFixedWidth(440)
        box.addWidget(self.start_note)
        box.addSpacing(14)
        self.code = QtWidgets.QLineEdit(placeholderText="PDB code, such as 3FXZ")
        self.code.setAccessibleName("PDB code")
        self.code.setFixedWidth(230)
        self.code_button = button("Download", lambda: self.open_code(self.code.text()))
        self.code.returnPressed.connect(self.code_button.click)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.code)
        row.addWidget(self.code_button)
        row.addStretch()
        box.addLayout(row)
        box.addStretch()
        box.addWidget(label("Developed by Abdelazim M. A. Abdelgawwad", "note"))
        self.pages.addWidget(start)
        root = QtWidgets.QWidget(objectName="cinema")
        root.setAttribute(Qt.WA_StyledBackground)
        self.pages.addWidget(root)
        outer = QtWidgets.QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        panel, side = column(24, 16, 10, 20)
        self.panel = panel
        panel.setFixedWidth(340)
        side.setSpacing(6)
        row = QtWidgets.QHBoxLayout()
        mark = QtWidgets.QLabel()
        mark.setPixmap(icon(26))
        row.addWidget(mark)
        row.addWidget(Wordmark(21))
        row.addStretch()
        side.addLayout(row)
        self.title, self.file = label("", "name"), label("", "file")
        side.addWidget(self.title)
        side.addWidget(self.file)
        row = QtWidgets.QHBoxLayout()
        self.open_button, self.save_button = QtWidgets.QPushButton("Open"), button("Save project", self.ask_save)
        menu = QtWidgets.QMenu(self.open_button)
        menu.addAction("A file", self.ask_open)
        menu.addAction("A PDB code", self.ask_code)
        self.poses_action = menu.addAction("Docked poses, side by side", self.ask_poses)
        self.open_button.setMenu(menu)
        row.addWidget(self.open_button)
        row.addWidget(self.save_button)
        row.addStretch()
        side.addSpacing(8)
        side.addLayout(row)
        # in this window: a small one of its own flickers where Linux windows are shown by Windows
        self.code_row = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(self.code_row)
        row.setContentsMargins(0, 0, 0, 0)
        self.new_code = QtWidgets.QLineEdit(placeholderText="PDB code, such as 3FXZ")
        self.new_code.setAccessibleName("PDB code of another structure")
        self.new_code.returnPressed.connect(self._code_typed)
        self.new_code.editingFinished.connect(self.code_row.hide)
        self.new_code_button = button("Download", self._code_typed, focusPolicy=Qt.NoFocus)  # else the field would close before the click counts
        row.addWidget(self.new_code, 1)
        row.addWidget(self.new_code_button)
        self.code_row.hide()
        side.addWidget(self.code_row)
        self.details = QtWidgets.QWidget()  # empty until a structure is open
        self.words = self._words_page(button, label)
        self.distances_page = self._distances_page(button, label)
        for page in (self.details, self.words, self.distances_page):
            side.addWidget(page, 1)
        self._show_page(self.details)
        side.addStretch()
        side = QtWidgets.QVBoxLayout(self.details)
        side.setContentsMargins(0, 0, 0, 0)
        self.pose_row = FileRow("Add a docked pose", lambda: self._ask_extra("Docked pose", self.set_pose), lambda: self.set_pose(""))
        self.pose_row.setToolTip("Only if the docked ligand is not in the same file as the protein")
        self.reference_row = FileRow("Add the crystal structure", lambda: self._ask_extra("Crystal structure", self.set_reference), lambda: self.set_reference(""))
        self.reference_row.setToolTip("The complete structure, or only its ligand. It appears near the end of the film")
        self.trajectory_row = FileRow("Add a trajectory", self.ask_trajectory, lambda: self.set_trajectory(""))
        self.trajectory_row.setToolTip("Of the same atoms as this structure")
        side.addWidget(self.trajectory_row)
        side.addWidget(self.pose_row)
        side.addWidget(self.reference_row)
        self.cards_button = button("Title and closing card", lambda: self._show_page(self.words, self.title_edit))
        self.cards_button.setToolTip("Your own title over the first seconds, and at the end a card with what was found and your name")
        side.addWidget(self.cards_button)
        self.copies = Choice()
        self.copies.setAccessibleName("Ligand of the crystal structure")
        self.copies.activated.connect(lambda k: self._extra(reference_ligand=self.reference.choices[k]))
        side.addWidget(self.copies)
        row = QtWidgets.QHBoxLayout()
        self.rmsd, self.rmsd_shown = label("", "rmsd"), QtWidgets.QCheckBox("Show in the film")
        self.rmsd_shown.clicked.connect(self._rmsd_wanted)
        row.addWidget(self.rmsd)
        row.addStretch()
        row.addWidget(self.rmsd_shown)
        side.addLayout(row)
        side.addWidget(label("Ligand", "head"))
        self.ligand_list = QtWidgets.QListWidget(objectName="ligands")
        self.ligand_list.setAccessibleName("Ligand")
        self.ligand_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.ligand_list.currentRowChanged.connect(self._ligand_picked)
        side.addWidget(self.ligand_list)
        self.other = QtWidgets.QLineEdit(placeholderText="Another one, for example A:301")
        self.other.setAccessibleName("Another ligand, as chain:residue")
        self.other.returnPressed.connect(self._other_ligand)
        side.addWidget(self.other)
        side.addWidget(label("Look", "head"))
        self.protein_look, self.ligand_look, self.ligand_color = Choice(), Choice(), Choice()
        grid = QtWidgets.QGridLayout()
        for k, (box, name, looks) in enumerate(((self.protein_look, "Protein", PROTEIN_LOOKS), (self.ligand_look, "Ligand", LIGAND_LOOKS),
                                                 (self.ligand_color, "Its carbons", LIGAND_COLORS))):
            box.addItems([LOOK_NAMES[x] for x in looks])
            box.setAccessibleName("Colour of the carbons of the ligand" if looks is LIGAND_COLORS else f"Look of the {name.lower()}")
            box.activated.connect(self._look_picked)
            grid.addWidget(QtWidgets.QLabel(name), k, 0)
            grid.addWidget(box, k, 1)
        grid.setColumnStretch(1, 1)
        side.addLayout(grid)
        self.limits_button = button("Distances", self._show_limits)
        self.limits_button.setToolTip("Up to which distance a hydrogen bond, a hydrophobic contact and the others count")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(label("Contacts", "head"))
        row.addStretch()
        row.addWidget(self.limits_button)
        side.addLayout(row)
        self.contacts = ContactList()
        self.contacts.hidden_changed.connect(self._hidden)
        side.addWidget(self.contacts, 1)
        self.names = QtWidgets.QCheckBox("Names and distances in pictures")
        self.names.setToolTip("\"Save a picture\" then writes the residues and the length of every contact beside them")
        side.addWidget(self.names)
        self.distances = QtWidgets.QCheckBox("Length of the changing bond in the film")
        self.distances.setToolTip("A small curve that runs with the trajectory")
        self.distances.clicked.connect(self._distances_wanted)
        side.addWidget(self.distances)
        self.ligand_name, self.name_label = QtWidgets.QLineEdit(), QtWidgets.QLabel("Ligand name shown")
        self.ligand_name.setAccessibleName("Name of the ligand beside the length of the changing bond")
        self.ligand_name.setToolTip("Beside the length of the bond in the film, and in the reaction summary. Empty: the name in the file")
        self.ligand_name.editingFinished.connect(self._named)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.name_label)
        row.addWidget(self.ligand_name, 1)
        side.addLayout(row)
        self.energy_row = FileRow("Add an energy profile", self.ask_energy, lambda: self.set_energy(""))
        self.energy_row.setToolTip("Free energy along the length of the changing bond, from WHAM or as two columns. A dot follows it in the film")
        side.addWidget(self.energy_row)
        self.summary_button = button("Save reaction", self.ask_summary)
        self.summary_button.setToolTip("One picture for a paper: before, during and after the bond changes, with its length over the trajectory")
        self.contacts_button = QtWidgets.QPushButton("Save contacts")
        menu = QtWidgets.QMenu(self.contacts_button)
        menu.addAction("As a table", self.ask_csv)
        self.over_time = menu.addAction("Over time, as a picture", self.ask_contacts)
        menu.addAction("As text for a paper", self.ask_methods)
        self.contacts_button.setMenu(menu)
        self.contacts_button.setToolTip("As a table, or as text for the methods section of a paper. With a trajectory also as a picture of which residues touch the ligand, and when")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.contacts_button)
        row.addWidget(self.summary_button)
        row.addStretch()
        side.addLayout(row)
        for w in (self.copies, self.rmsd, self.rmsd_shown, self.distances, self.name_label, self.ligand_name, self.energy_row, self.summary_button):
            w.hide()  # until they apply; the window would open too tall for a laptop
        outer.addWidget(panel)

        right = QtWidgets.QVBoxLayout()
        right.setSpacing(0)
        outer.addLayout(right, 1)
        right.setContentsMargins(14, 20, 24, 12)
        self.stage = QtWidgets.QStackedWidget()
        empty, box = column(60, 60, 60, 60)
        box.addWidget(label("Waiting for a ligand", "lead"), 0, Qt.AlignCenter)
        self.stage.addWidget(empty)
        self.viewer = viewer or self._viewer()
        self.frame = Framed(self.viewer)
        self.stage.addWidget(self.frame)
        if hasattr(self.viewer, "moved"):
            self.viewer.moved.connect(self._viewer_moved)
        if hasattr(self.viewer, "picked"):
            self.viewer.picked.connect(self._residue_picked)
        right.addWidget(self.stage, 1)

        strip, box = column(0, 12, 0, 0)
        self.play_button = PlayButton(self.play)
        self.beads = BeadLine()
        self.beads.frame_chosen.connect(self._frame_chosen)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.play_button, 0, Qt.AlignTop)
        row.addWidget(self.beads, 1)
        box.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(8)
        row.addSpacing(8)
        self.view_button = button("Use this view", self.use_view)
        self.view_button.setToolTip("Turn the molecule as you like, then use this as the close-up of the film")
        self.auto_button = button("Automatic view", self.automatic_view)
        self.picture_button = button("Save a picture", self.ask_picture)
        self.picture_button.setToolTip("What you see here, with its contacts, in full quality for a paper or a poster")
        self.diagram_button = button("2D diagram", self.show_diagram)
        self.diagram_button.setToolTip("The ligand drawn flat, with the contacts that are on in the list. You see it first, then save it as PNG, PDF or SVG")
        self.length = QtWidgets.QSpinBox(minimum=int(MIN_LENGTH), maximum=LONGEST, value=20, suffix=" s")
        self.length.setAccessibleName("Length of the film")
        self.length.setButtonSymbols(QtWidgets.QSpinBox.NoButtons)
        self.length.setToolTip("Type the seconds, or use the arrow keys or the mouse wheel")
        self.length.valueChanged.connect(self._length_changed)
        self.shape = Choice()
        self.shape.addItems([f"{a}:{b}" for a, b in SHAPES.values()])
        self.shape.setAccessibleName("Shape of the film")
        self.shape.setToolTip("16:9 for a talk, 9:16 for a phone, 1:1 for a post")
        self.shape.activated.connect(self._shape_picked)
        self.draft_button = button("Make a draft", lambda: self.make("draft"))
        self.final_button = button("Make the film", lambda: self.make("final"), main=True)
        self.cancel_button = button("Stop", self.cancel)
        for w in (self.view_button, self.auto_button, self.picture_button, self.diagram_button):
            row.addWidget(w)
        row.addStretch()
        for w in (self.shape, self.length, self.draft_button, self.final_button, self.cancel_button):
            row.addWidget(w)
        box.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addSpacing(8)
        self.note = label("", "note")
        self.note.setWordWrap(True)
        self.note.setMinimumHeight(24)
        self.show_button = button("Show the film", self.show_film)
        row.addWidget(self.note, 1)
        box.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addSpacing(8)
        self.job_note = label("", "note")  # its own line: news of the film being made must not wipe out other messages
        self.job_note.setWordWrap(True)
        row.addWidget(self.job_note, 1)
        row.addWidget(self.show_button)
        box.addLayout(row)
        right.addWidget(strip)

    def _words_page(self, button, label):
        """In the place of the choices, not in a window of its own, which can flicker."""
        page = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(page)
        side.setContentsMargins(0, 0, 0, 0)

        def line(field, text, name):
            w = QtWidgets.QLineEdit(placeholderText=text)
            w.setAccessibleName(name)
            w.editingFinished.connect(lambda: self._word_written(w, field))
            side.addWidget(w)
            return w

        def box(field, text):
            w = QtWidgets.QCheckBox(text)
            w.clicked.connect(lambda on: self._words_changed("end", **{field: on}))
            side.addWidget(w)
            return w
        side.addWidget(label("Title", "head"))
        self.title_edit = line("title", "Title of the film", "Title")
        self.subtitle_edit = line("subtitle", "Below it, for example the method", "Subtitle")
        side.addWidget(label("Closing card", "head"))
        self.closing_box = box("closing", f"Show it at the end, {CLOSING} s more")
        self.heading_edit = line("heading", "", "Heading of the closing card")
        self.author_edit = line("author", "Your name", "Your name")
        self.group_edit = line("group", "Your group", "Your group")
        self.found_box, self.made_box = box("show_found", "List what was found"), box("made_with", "Made with easyFILM")
        note = label("Empty fields are not shown. The heading is chosen by the program if you leave it empty.", "note")
        note.setWordWrap(True)
        side.addWidget(note)
        self.cards_done = button("Done", self._words_done)
        side.addWidget(self.cards_done, 0, Qt.AlignLeft)
        side.addStretch()
        return page

    def _distances_page(self, button, label):
        page = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(page)
        side.setContentsMargins(0, 0, 0, 0)
        side.addWidget(label("Contacts count up to", "head"))
        grid, self.limit_boxes = QtWidgets.QGridLayout(), {}
        for k, kind in enumerate(limits()):
            box = self.limit_boxes[kind] = QtWidgets.QDoubleSpinBox(minimum=NEAREST, maximum=FARTHEST, singleStep=0.1, decimals=2, suffix=" Å")
            box.setLocale(QtCore.QLocale.c())  # a point, as in papers, wherever the computer is
            box.setButtonSymbols(QtWidgets.QDoubleSpinBox.NoButtons)
            box.setAccessibleName(f"Largest distance: {KIND_NAMES[kind]}")
            grid.addWidget(QtWidgets.QLabel(KIND_NAMES[kind]), k, 0)
            grid.addWidget(box, k, 1)
        grid.setColumnStretch(0, 1)
        side.addLayout(grid)
        note = label("Hydrogen bonds: donor to acceptor. Hydrophobic: carbon to carbon. Rings and charges: from their centres. The angles stay as they are.", "note")
        note.setWordWrap(True)
        side.addWidget(note)
        row = QtWidgets.QHBoxLayout()
        self.limits_done = button("Use these", lambda: self.set_limits({k: b.value() for k, b in self.limit_boxes.items()}))
        self.limits_usual = button("Usual values", lambda: self._fill_limits({}))
        row.addWidget(self.limits_done)
        row.addWidget(self.limits_usual)
        row.addStretch()
        side.addLayout(row)
        side.addStretch()
        return page

    def _fill_limits(self, own):
        for kind, d in limits(own).items():
            self.limit_boxes[kind].setValue(d)

    def _show_limits(self):
        self._fill_limits(self.project.limits)
        self._show_page(self.distances_page, self.limit_boxes["hbond"])

    def set_limits(self, chosen):
        self._show_page(self.details, self.limits_button)
        own = own_limits(chosen)
        if own == self.project.limits:
            return
        self.say("Looking for the contacts again")
        project, ligands = replace(self.project, limits=own), self.ligands

        def read():
            project_now, *rest = self._read(project, ligands)
            gone = project_now.lost(rest[1][0], rest[1][2])  # too long now, so there is nothing to leave out
            return replace(project_now, hidden=project_now.hidden - set(gone)), *rest
        self._open_work(read)

    def _show_page(self, page, focus=None):
        for w in (self.details, self.words, self.distances_page):
            w.hide()  # first: with two there, the window would grow to hold them
        page.show()
        if focus:
            focus.setFocus()

    def _word_written(self, w, field):
        try:
            text = card_text(field, w.text())
        except LoadError as e:
            w.setText(getattr(self.project, field))
            return self.say(str(e), wrong=True)
        w.setText(text)
        if text != getattr(self.project, field):
            first = field in ("title", "subtitle")
            self._words_changed("start" if first else "end", **{field: text}, **({} if first else dict(closing=True)))

    def _words_done(self):
        """Back to the beginning: while the words were written the picture was at the card."""
        self._show_page(self.details, self.cards_button)
        self.turned = False
        self._go_to(0)
        if self.then:
            self.then = "start"

    def _words_changed(self, where, **k):
        self._stop_playing()
        self.turned = False
        self._change(**k)
        self.closing_box.setChecked(self.project.closing)
        self._texts()
        self.then = where  # the film is planned anew and then shows them

    def _viewer(self):
        from .viewer import Viewer
        return Viewer(self.open)

    def say(self, text, wrong=False, where=None):
        if where is None and self.project is None:
            where = self.start_note
        note = where or self.note
        note.setText(text)
        note.setProperty("wrong", wrong)
        note.style().unpolish(note)
        note.style().polish(note)

    def _enable(self):
        have, busy = self.film is not None, self.job is not None
        if self.asking is None:
            self.pages.setCurrentIndex(self.project is not None)
        for w in (self.play_button, self.save_button):
            w.setEnabled(have)
        for w in (self.view_button, self.length, self.shape, self.contacts, self.protein_look, self.ligand_look, self.ligand_color, self.distances, self.ligand_name, self.energy_row, self.contacts_button, self.cards_button, self.words, self.limits_button, self.distances_page):
            w.setEnabled(have and not self.reading)
        self.reference_row.button.setEnabled(have)
        self.auto_button.setEnabled(have and not self.reading and self.project.user_view is not None)
        for w in (self.draft_button, self.final_button, self.picture_button, self.diagram_button, self.names, self.summary_button):
            w.setEnabled(have and not busy)
        self.poses_action.setEnabled(have and not busy)
        for w in (self.draft_button, self.final_button):  # their place is for the other button
            w.setVisible(not busy)
        self.cancel_button.setVisible(busy)
        self.show_button.setVisible(self.last_film is not None and not busy)

    # ---------- opening ----------
    def _open_work(self, function):
        """Only the newest opening counts: a slow older one must not replace it."""
        self.opening += 1
        mine = self.opening

        def end(act):
            if mine == self.opening:
                self.reading = False
                self._enable()
                act()
        self.reading = True  # what is read has the choices made until now; later ones would be lost
        self._enable()
        self._work(function, lambda r: end(lambda: self._opened(r)), lambda text: end(lambda: self.say(text, wrong=True)))

    def _work(self, function, ready, failed=None):
        w = Work(function)
        self.works.add(w)  # keep it alive until it has finished
        gc.disable()  # it would run in that thread too, and free parts of the window while Qt uses them
        w.ready.connect(ready)
        w.failed.connect(failed or (lambda text: self.say(text, wrong=True)))
        w.finished.connect(lambda: (self.works.discard(w), self.works or gc.enable()))
        w.start()

    def _inside(self, title, box):
        """Run a box as a page of this window. In a window of its own it can come up behind this one, or not stay in front."""
        page = QtWidgets.QWidget(objectName="cinema")
        page.setAttribute(Qt.WA_StyledBackground)
        rows = QtWidgets.QVBoxLayout(page)
        rows.setContentsMargins(40, 28, 40, 32)
        box.setParent(page, Qt.Widget)
        box.setSizeGripEnabled(False)
        files = isinstance(box, QtWidgets.QFileDialog)
        if files:
            rows.addWidget(QtWidgets.QLabel(title, objectName="lead"))
        rows.addWidget(box, 1, Qt.Alignment() if files else Qt.AlignCenter)
        before, self.asking = self.asking, box
        self.pages.addWidget(page)
        self.pages.setCurrentWidget(page)
        (box.findChild(QtWidgets.QLineEdit) or box).setFocus()
        try:
            return box.exec_()
        finally:
            self.asking = before
            self.pages.setCurrentIndex(self.project is not None)
            self.pages.removeWidget(page)
            page.deleteLater()

    def _ask_file(self, title, start, filter_, mode=QtWidgets.QFileDialog.ExistingFile):
        """[path, ..., chosen filter]; the path is "" if none was chosen."""
        folder, name = os.path.split(start) if mode == QtWidgets.QFileDialog.AnyFile else (start, "")
        box = QtWidgets.QFileDialog(None, title, folder, filter_)
        box.setOptions(QtWidgets.QFileDialog.DontUseNativeDialog | QtWidgets.QFileDialog.DontConfirmOverwrite)
        box.setFileMode(mode)
        box.findChild(QtWidgets.QSplitter).setSizes([190, 900])
        if mode == QtWidgets.QFileDialog.AnyFile:
            box.setAcceptMode(QtWidgets.QFileDialog.AcceptSave)
            box.selectFile(name)
        ok = self._inside(title, box)
        return [*(box.selectedFiles() if ok else [""]), box.selectedNameFilter()]

    def _yes(self, title, question):
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Question, title, question, QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
        return self._inside(title, box) == QtWidgets.QMessageBox.Yes

    def ask_open(self):
        if path := self._ask_file("Open a structure", "", FILES)[0]:
            self.open(path)

    def open(self, path):
        if path.lower().endswith((".nc", ".ncdf", ".dcd", ".xtc", ".trr", ".mdcrd", ".crd")):
            return self.say("This is a trajectory. Open its topology or structure first, then choose this file.", wrong=True)
        trajectory = ""
        if path.lower().endswith(TOPOLOGIES):
            trajectory = self._ask_file("Its trajectory", os.path.dirname(path), TRAJECTORIES)[0]
            if not trajectory:
                return self.say("A topology needs its trajectory. Open it again and choose both.", wrong=True)
        self.say(f"Reading {os.path.basename(trajectory or path)}")

        def read():
            project = Project.open(path) if path.endswith(".json") else Project(path, trajectory_path=trajectory)
            return self._read(project)
        self._open_work(read)

    def ask_code(self):
        self.new_code.clear()
        self.code_row.show()
        self.new_code.setFocus()

    def _code_typed(self):
        self.code_row.hide()
        if code := self.new_code.text().strip():
            self.open_code(code)

    def open_code(self, code):
        self.say(f"Getting {code.strip().upper()} from the Protein Data Bank")
        self._open_work(lambda: self._read(Project(fetch(code))))

    def _ask_extra(self, title, act):
        if path := self._ask_file(title, os.path.dirname(self.project.structure_path), FILES.replace("easyFILM projects (*.json);;", ""))[0]:
            act(path)

    def ask_trajectory(self):
        if path := self._ask_file("Trajectory", os.path.dirname(self.project.structure_path), TRAJECTORIES)[0]:
            self.set_trajectory(path)

    def set_trajectory(self, path):
        p = self.project
        if not path and p.structure_path.lower().endswith(TOPOLOGIES):
            return self.say("A topology cannot be shown without its trajectory.", wrong=True)
        self.say(f"Reading {os.path.basename(path or p.structure_path)}")
        project = Project(p.structure_path, length_s=p.length_s, limits=p.limits, trajectory_path=path, protein_look=p.protein_look, ligand_look=p.ligand_look, ligand_color=p.ligand_color, shape=p.shape, **p.words())
        self._open_work(lambda: self._read(project))

    def set_pose(self, path):
        """Another ligand, so the choices made for the one before do not count any more."""
        p = self.project
        self.say(f"Reading {os.path.basename(path or p.structure_path)}")
        project = Project(p.structure_path, length_s=p.length_s, limits=p.limits, pose_path=path, reference_path=p.reference_path, show_rmsd=p.show_rmsd,
                          protein_look=p.protein_look, ligand_look=p.ligand_look, ligand_color=p.ligand_color, shape=p.shape, **p.words())
        self._open_work(lambda: self._read(project))

    def set_reference(self, path):
        if path:
            self.say(f"Reading {os.path.basename(path)}")
        self._extra(reference_path=path, reference_ligand="")

    def _extra(self, **k):
        project, ligands = replace(self.project, **k), self.ligands
        self._open_work(lambda: self._read(project, ligands))

    @staticmethod
    def _read(project, ligands=None):
        if ligands is None:
            ligands = project.read()[1]
        if not ligands and not project.ligand_label:
            return project, [], None, None, None
        loaded = project.load()
        project.load_energy(loaded[0], loaded[2])  # says what is wrong with it
        reference = project.load_reference(*loaded[:2])
        # what the film shows stands in the project, so that a saved project names its ligand
        return replace(project, ligand_label=project.ligand_label or loaded[1].label, altloc=loaded[1].altloc), ligands, loaded, reference, build_film(project, loaded, reference)

    def _opened(self, result):
        self.project, self.ligands, self.loaded, self.reference, self.film = result
        self.request += 1  # a film still being planned for the structure before is not wanted any more
        self.rebuild.stop()
        self._stop_playing()
        name = os.path.basename(self.project.structure_path)
        self.title.setText(name.split(".")[0])
        self.file.setText(name)
        self.setWindowTitle(f"{name} – easyFILM")
        self.other.clear()
        self.then = None
        self._show_page(self.details)
        self._show_extras()
        if self.loaded is None:
            self.ligand_list.clear()
            self.ligand_list.setFixedHeight(0)
            self.contacts.model().clear()
            self.stage.setCurrentIndex(0)
            self.beads.clear()
            self._enable()
            self.other.setFocus()
            return self.say("No ligand found in this file. If it has its own file, add the docked pose on the left. Otherwise write the ligand as chain:residue, for example A:301.", wrong=True)
        s, lig, inter = self.loaded
        for w in (self.ligand_list, self.length):
            w.blockSignals(True)
        self.ligand_list.clear()
        for x in self.ligands:
            self.ligand_list.addItem(x.label + (f", version {x.altloc}" if x.altloc else ""))
        self.ligand_list.setCurrentRow(next((k for k, x in enumerate(self.ligands) if (x.label, x.altloc) == (lig.label, lig.altloc)), -1))
        self.ligand_list.setFixedHeight(min(4, max(1, len(self.ligands))) * 36 + 2)
        self.length.setMaximum(max(LONGEST, round(self.project.length_s)))
        self.length.setValue(round(self.project.length_s))
        for w in (self.ligand_list, self.length):
            w.blockSignals(False)
        self.contacts.fill(s, inter, self.project.hidden)
        self.stage.setCurrentWidget(self.frame)
        self.shape.setCurrentIndex(list(SHAPES).index(self.project.shape))
        self.frame.set_aspect(aspect(self.project.shape))
        self.viewer.load(s, lig, inter, self.reference)
        self.viewer.set_look(self.project.protein_look, self.project.ligand_look, self.project.ligand_color)
        self._texts()
        self.ligand_name.setText(self.project.ligand_name)
        self.ligand_name.setPlaceholderText(residue_name(s, lig.atoms[0]))
        for w in (self.distances, self.name_label, self.ligand_name, self.energy_row, self.summary_button):
            w.setVisible(bool(curves(s, inter)))
        self.energy_row.set(self.project.energy_path)
        self.over_time.setVisible(bool(s.motion))
        self.heading_edit.setPlaceholderText(found(s, lig, inter, range(len(inter)))[0])
        for w, field in ((self.title_edit, "title"), (self.subtitle_edit, "subtitle"), (self.heading_edit, "heading"), (self.author_edit, "author"), (self.group_edit, "group")):
            w.setText(getattr(self.project, field))
        for w, field in ((self.closing_box, "closing"), (self.found_box, "show_found"), (self.made_box, "made_with")):
            w.setChecked(getattr(self.project, field))
        self.distances.setChecked(self.project.show_distance)
        self.protein_look.setCurrentIndex(list(PROTEIN_LOOKS).index(self.project.protein_look))
        self.ligand_look.setCurrentIndex(list(LIGAND_LOOKS).index(self.project.ligand_look))
        self.ligand_color.setCurrentIndex(list(LIGAND_COLORS).index(self.project.ligand_color))
        self.beads.set_done(None)
        self._film_ready(self.film)
        self.beads.setFocus()
        self._go_to(0)  # so that Play shows the whole structure and then the way in
        n, lost = len(inter), self.project.lost(s, inter)
        if lost:
            return self.say("This project leaves out contacts that are not in the structure: " + ", ".join(x.replace("|", " ") for x in lost), wrong=True)
        if self.reference:
            return self.say(self.reference.note or f"The crystal ligand ({self.reference.label}) appears near the end of the film.", wrong=bool(self.reference.note))
        if s.motion:
            return self.say(f"{len(s.motion.frames)} frames of the trajectory are used, evenly spread. {n} contact{'s' * (n != 1)} found; the list says how often each is there. Press Play to see it move.")
        self.say("No contacts found within the cut-offs. The film shows the ligand in its place." if not n else
                 f"{n} contact{'s' * (n != 1)} found. Click a bead to leave a contact out. Turn the molecule and choose \"Use this view\" to set the close-up yourself.")

    def _show_extras(self):
        r = self.reference
        self.trajectory_row.set(self.project.trajectory_path)
        for w in (self.pose_row, self.reference_row):  # not together with a trajectory yet
            w.setVisible(not self.project.trajectory_path)
        self.trajectory_row.setVisible(not (self.project.pose_path or self.project.reference_path))
        self.pose_row.set(self.project.pose_path)
        self.reference_row.set(self.project.reference_path)
        self.copies.clear()
        if r:
            self.copies.addItems(r.choices)
            self.copies.setCurrentIndex(r.choices.index(r.label))
            self.rmsd.setText(f"RMSD {r.rmsd:.2f} Å" if r.rmsd is not None else "No RMSD")
            self.rmsd.setToolTip("Heavy atoms, equivalent atoms counted once, ligand not fitted")
            self.rmsd_shown.setEnabled(r.rmsd is not None)
        self.copies.setVisible(bool(r) and len(r.choices) > 1)
        self.rmsd.setVisible(bool(r))
        self.rmsd_shown.setVisible(bool(r))
        self.rmsd_shown.setChecked(self.project.show_rmsd)

    def _ligand_picked(self, row):
        if 0 <= row < len(self.ligands):
            self._switch(self.ligands[row].label, self.ligands[row].altloc)

    def _other_ligand(self):
        text = self.other.text().strip()
        if ":" in text:
            self._switch(text, "")
        else:
            self.say("Write the ligand as chain:residue, for example A:301.", wrong=True)

    def _switch(self, label, altloc):
        project = replace(self.project, ligand_label=label, altloc=altloc, hidden=set(), user_view=None, view_index=0, reference_ligand="", ligand_name="", energy_path="")
        ligands = self.ligands
        self.say("Looking at the other ligand")
        self._open_work(lambda: self._read(project, ligands))

    # ---------- the film ----------
    def _change(self, **k):
        self.project = replace(self.project, **k)
        self.request += 1  # a plan made before this change must not undo it
        self.beads.set_done(None)
        self._enable()
        self.rebuild.start()

    def _hidden(self, numbers):
        s, _, inter = self.loaded
        self._change(hidden={contact_key(s, inter[k]) for k in numbers})
        self._texts()
        self.film = with_contacts(self.film, s, inter, self.project.shown(s, inter), self.project.picked)
        self.beads.set_film(self.film, [x.kind for x in inter])
        seen = spans(story(self.film))["orbit"][0]  # from here on every contact is there
        self._go_to(self.beads.frame if self.turned or self.clock.isActive() else max(seen, self.beads.frame), keep_camera=self.turned)

    def _residue_picked(self, i):
        """A click on a residue names it, and shows it as sticks or hides it again."""
        if self.film is None or self.reading:
            return
        s, lig, inter = self.loaded
        name = residue_name(s, i)
        if i in lig.atoms:
            return self.say(f"{name}, atom {s.name[i]}: this is the ligand.")
        mine = [x for x in inter if any((s.chain[j], s.resid[j]) == (s.chain[i], s.resid[i]) for j in x.target_atoms)]
        if mine:
            return self.say(f"{name}: " + ", ".join(f"{KIND_NAMES[x.kind].lower()} {x.distance:.2f} Å" for x in mine) + ". Its contacts are in the list on the left.")
        if s.kind[i] not in ("protein", "nucleic", "lipid"):
            return self.say(f"{name}, atom {s.name[i]}.")
        key = f"{s.chain[i]}:{s.resid[i]}"
        new = key not in self.project.picked
        self._change(picked=self.project.picked ^ {key})
        self.film = with_contacts(self.film, s, inter, self.project.shown(s, inter), self.project.picked)
        self._go_to(self.beads.frame if self.turned else max(self.beads.frame, spans(story(self.film))["approach"][1]), keep_camera=self.turned)
        self.say(f"{name} is now shown in the film and in pictures. Click it again to hide it." if new else f"{name} is hidden again.")

    def _look_picked(self):
        looks = list(PROTEIN_LOOKS)[self.protein_look.currentIndex()], list(LIGAND_LOOKS)[self.ligand_look.currentIndex()], list(LIGAND_COLORS)[self.ligand_color.currentIndex()]
        self.viewer.set_look(*looks)
        self._change(protein_look=looks[0], ligand_look=looks[1], ligand_color=looks[2])
        self.film = with_look(self.film, looks[0])
        self._go_to(self.beads.frame, keep_camera=self.turned)

    def _rmsd_wanted(self, on):
        self._change(show_rmsd=on)
        self._texts()
        self._go_to(story(self.film) - 1 if on else self.beads.frame, keep_camera=self.turned)  # it comes with the crystal ligand
        self.say("The RMSD is in the film from the moment the crystal ligand appears." if on else "The film does not show the RMSD.")

    def _distances_wanted(self, on):
        self._change(show_distance=on)
        self._texts()
        self._go_to(self.beads.frame, keep_camera=self.turned)

    def _texts(self):
        self.viewer.set_texts(self.project.show_distance, self.project.show_rmsd, self.project.ligand_name, self.project.load_energy(self.loaded[0], self.loaded[2]), Cards(self.project, *self.loaded, self.reference))

    def _named(self):
        try:
            name = ligand_name(self.ligand_name.text())
        except LoadError as e:
            self.ligand_name.setText(self.project.ligand_name)
            return self.say(str(e), wrong=True)
        self.ligand_name.setText(name)
        if name == self.project.ligand_name:
            return
        self._change(ligand_name=name)
        self._texts()
        self._go_to(self.beads.frame, keep_camera=self.turned)
        self.say(f"The film and the reaction summary now call the ligand {name or self.ligand_name.placeholderText()}.")

    def ask_energy(self):
        if path := self._ask_file("Energy profile", os.path.dirname(self.project.structure_path), "All files (*)")[0]:
            self.set_energy(path)

    def set_energy(self, path):
        try:
            energy = replace(self.project, energy_path=path).load_energy(self.loaded[0], self.loaded[2])
        except (LoadError, OSError) as e:
            return self.say(str(e), wrong=True)
        self._change(energy_path=path, show_distance=self.project.show_distance or bool(path))
        self.distances.setChecked(self.project.show_distance)
        self.energy_row.set(path)
        self._texts()
        self._go_to(self.beads.frame, keep_camera=self.turned)
        if energy:
            self.say("The dot on the profile follows the first distance." + ("" if energy.unit else " The file does not say the unit of the energy, so none is written."))
        else:
            self.say("The film shows the length of the bond over the trajectory again.")

    def _length_changed(self, seconds):
        self._change(length_s=float(seconds))

    def _shape_picked(self, k):
        self.turned = False  # a view for another shape
        self._change(shape=list(SHAPES)[k])  # the frame follows with the film: the one of before would look cut in it
        self.say(f"Fitting the film to {self.shape.currentText()} ...")

    def use_view(self):
        self._change(user_view=own_view(self.viewer.camera(), *self.loaded[:2], self.film[self.beads.frame].moment), view_shape=self.project.shape)
        self.turned = False
        self.say("The film now uses your view as its close-up. The checks can warn about it but never change it.")

    def automatic_view(self):
        self._change(user_view=None, view_index=0)
        self.turned = False
        self.say("The film chooses its own close-up again.")

    def _make_film(self):
        self.request += 1
        mine, project, loaded, reference = self.request, self.project, self.loaded, self.reference
        self._work(lambda: (mine, build_film(project, loaded, reference)), lambda r: self._film_ready(r[1]) if r[0] == self.request else None)

    def _film_ready(self, film):
        share = self.beads.frame / max(1, self.beads.frames - 1)
        self.film = film
        if self.frame.aspect != aspect(self.project.shape):
            self.frame.set_aspect(aspect(self.project.shape))
            self.say(f"The film is now {self.shape.currentText()}, with the camera fitted to it.")
        self.beads.set_film(film, [x.kind for x in self.loaded[2]])
        self._enable()
        if self.then:
            share, self.then = float(self.then == "end" and self.project.closing), None
        self._go_to(round(share * (len(film) - 1)), keep_camera=self.turned)
        self.strip.start()

    def _go_to(self, k, keep_camera=False):
        self.turned = self.turned and keep_camera
        self.beads.set_frame(k)
        self.viewer.show_scene(self.film[k], keep_camera)

    def _take_pictures(self):
        """The strip of film. Taken from the live view, so not while the film plays or the user has turned it."""
        if self.film is None or not hasattr(self.viewer, "pictures"):
            return
        if self.works or self.rebuild.isActive() or self.clock.isActive() or self.turned or QtWidgets.QApplication.mouseButtons():
            return self.strip.start()
        self.beads.set_pictures(self.viewer.pictures([self.film[k] for k in self.beads.picture_frames()]))
        self._go_to(self.beads.frame)

    def _frame_chosen(self, k):
        self._stop_playing()
        self._go_to(k)

    def play(self):
        if self.clock.isActive():
            return self._stop_playing()
        if self.beads.frame >= len(self.film) - 1:
            self.beads.set_frame(0)
        self.started = time.time() - self.beads.frame / FPS
        self._play_button("Pause")
        self.clock.start()

    def _stop_playing(self):
        self.clock.stop()
        self._play_button("Play")

    def _play_button(self, text):
        self.play_button.setText(text)
        self.play_button.setToolTip(text)

    def _next_frame(self):
        k = int((time.time() - self.started) * FPS)  # by the clock: a slow view drops frames, the speed stays right
        if k >= len(self.film):
            k = len(self.film) - 1
            self._stop_playing()
        self._go_to(k)

    def _viewer_moved(self):
        self._stop_playing()
        self.turned = True  # not to be lost before "Use this view"

    # ---------- making it ----------
    def folder(self):
        return os.path.splitext(os.path.abspath(self.project.structure_path))[0] + "_films"

    def make(self, quality):
        self._stop_playing()
        self._start(self.make_job(self.project, self.folder(), quality), self.project)

    def _start(self, job, project):
        self.job, self.job_project, self.to_show = job, project, None
        self.job_name = f"{os.path.basename(self.project.structure_path).split('.')[0]}, {self.loaded[1].label}"
        self.job.start()
        self.watch.start()
        self._enable()
        self._look_at_job()

    def ask_picture(self):
        path = self._ask_path("Save a picture", os.path.splitext(self.project.structure_path)[0] + "_picture.png", "PNG pictures (*.png)")
        if not path:
            return
        self._stop_playing()
        w, h = self.viewer.width(), self.viewer.height()
        size = tuple(round(PICTURE * x / max(w, h)) for x in (w, h))
        # the film on the screen can still have the length it had before
        frame = round(self.beads.frame * (frames_of(self.project) - 1) / (len(self.film) - 1))
        self._start(self.make_picture(self.project, path, self.viewer.camera(), frame, size, self.names.isChecked()), None)

    def ask_summary(self):
        if path := self._ask_path("Save reaction summary", os.path.splitext(self.project.structure_path)[0] + "_reaction.png", "PNG pictures (*.png)"):
            self._stop_playing()
            self._start(self.make_summary(self.project, path), None)

    def show_diagram(self):
        folder = QtCore.QTemporaryDir()
        self._start(self.make_diagram(self.project, *(folder.filePath("picture" + x) for x in KINDS)), None)
        self.to_show = "2D diagram", "_2D", folder, list(KINDS)

    def ask_poses(self):
        """Files with a complex each, or only with the ligand of this target."""
        paths = self._ask_file("Choose from 2 to 9 docked poses", os.path.dirname(self.project.structure_path), FILES.replace("easyFILM projects (*.json);;", ""), QtWidgets.QFileDialog.ExistingFiles)[:-1]
        if any(paths):
            folder = QtCore.QTemporaryDir()
            self._stop_playing()
            self._start(self.make_poses(self.project, folder.filePath("picture.png"), paths), None)
            self.to_show = "Docked poses", "_poses", folder, [".png"]

    def _show_preview(self):
        title, end, folder, kinds = self.to_show
        name = os.path.splitext(self.project.structure_path)[0] + end + ".png"
        self.preview = Preview(self, title, {x: folder.filePath("picture" + x) for x in kinds}, lambda p: self._save_preview(p, name))
        self.preview.folder = folder  # the files live as long as this window
        self.preview.show()

    def _save_preview(self, preview, name):
        preview.hide()  # it would cover the question
        path = self._ask_path(f"Save {preview.windowTitle()}", name, ";;".join(KINDS[x] for x in preview.files))
        preview.show()
        if path:
            try:
                shutil.copyfile(preview.files[os.path.splitext(path)[1]], path)
                self.say(f"Saved {path}", where=preview.note)
            except OSError as e:
                self.say(f"Could not save: {e}", wrong=True, where=preview.note)

    def cancel(self):
        if self.job:
            self.job.cancel()

    def _look_at_job(self):
        r = self.job.wait(0)
        if r is None:
            done, n = self.job.progress()
            if self.project is self.job_project:
                self.beads.set_done(done / max(1, n) if self.job.stage != "checking" else 0)
            text = f"{self.job_name}: {STAGES.get(self.job.stage, self.job.stage)}"
            if self.job.stage == "drawing":
                text += f" {done} of {n} pictures"
            self.say(text, where=self.job_note)
            return
        self.watch.stop()
        self.job = None
        if not r.ok:
            self.beads.set_done(None)
            self.say(r.error, r.error != "Cancelled.", self.job_note)
        elif self.to_show:
            self.say("", where=self.job_note)
            self._show_preview()
        else:
            self.last_film = r.picture or r.mp4
            self.show_button.setText("Show the picture" if r.picture else "Show the film")
            if self.project is self.job_project:
                self.beads.set_done(1.0)
            changed = any(f.fixed and f.check != "flicker" for f in r.findings)
            left = [f"{f.message} (at {f.frame / FPS:.1f} s)" for f in r.findings if not f.fixed]
            checks = "" if r.picture else ("  Please check: " + " ".join(left) if left else "  All checks passed.")
            self.say(f"Saved {self.last_film}" + checks
                     + ("  The close-up is another one than here, because the first did not show the ligand well." if changed else ""), bool(left), self.job_note)
        self._enable()

    def show_film(self):
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self.last_film))

    # ---------- saving ----------
    def _ask_path(self, title, name, filter_):
        path, chosen = self._ask_file(title, name, filter_, QtWidgets.QFileDialog.AnyFile)
        suffixes = [f[f.index("*") + 1:-1] for f in filter_.split(";;")]
        suffix = next((x for x in suffixes if f"*{x})" in chosen), suffixes[0])
        if path and not path.endswith(tuple(suffixes)):
            path += suffix
        return "" if os.path.exists(path) and not self._yes(title, f"{os.path.basename(path)} is already there. Replace it?") else path

    def _save(self, title, name, filter_, act):
        if path := self._ask_path(title, name, filter_):
            try:
                act(path)
                self.say(f"Saved {path}")
            except (LoadError, OSError) as e:
                self.say(f"Could not save: {e}", wrong=True)

    def ask_save(self):
        self._save("Save the project", os.path.splitext(self.project.structure_path)[0] + ".json", "easyFILM projects (*.json)", self.project.save)

    def ask_csv(self):
        self._save("Save the contacts", os.path.splitext(self.project.structure_path)[0] + "_contacts.csv", "Tables (*.csv)",
                   lambda path: to_csv(self.loaded[0], self.loaded[2], path))

    def ask_contacts(self):
        s, lig, _ = self.loaded
        self._save("Save contacts over time", os.path.splitext(self.project.structure_path)[0] + "_contacts.png", "PNG pictures (*.png)",
                   lambda path: contacts_over_time(s, lig, path, self.project.ligand_name))

    def ask_methods(self):
        self._save("Save the text for a paper", os.path.splitext(self.project.structure_path)[0] + "_methods.txt", "Text (*.txt)",
                   lambda path: save_methods(self.project, self.loaded, path, self.reference))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.open(e.mimeData().urls()[0].toLocalFile())

    def closeEvent(self, e):
        self.hide()  # a large file can take a while to let go
        if self.asking:
            self.asking.reject()
        self.cancel()
        if self.job:
            self.job.wait(5)
        for w in list(self.works):
            w.wait()
        super().closeEvent(e)


def own_view(camera, s, lig, moment):
    """The user's camera for the ligand where the structure has it: in a trajectory, the film adds the ligand's way itself."""
    if not s.motion:
        return camera
    atoms = list(lig.atoms)
    return replace(camera, center=camera.center + s.xyz[atoms].mean(0) - s.motion.at(moment)[atoms].mean(0))


def run(path=None):
    QtCore.QCoreApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
    QtCore.QCoreApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    app = QtWidgets.QApplication(sys.argv[:1])
    load_fonts()
    w = Window()

    def report(kind, error, trace):  # PyQt would end the program, and with it a film being made
        sys.__excepthook__(kind, error, trace)
        w.say(f"Something went wrong: {kind.__name__}: {error}", wrong=True)
    sys.excepthook = report
    w.show()
    if path:
        w.open(path)
    return app.exec_()
