"""The parts that make this window its own: the start picture, the round play button, the contacts and the strip of film."""
import os

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from ..film.camera import WIDE
from ..film.timeline import FPS, spans, story
from ..model.interactions import contact_key, partner_name
from ..render.look import INTERACTION_COLORS, KIND_NAMES
from .theme import AQUA, AQUA_LIGHT, BLUE, INK, MIST, SKY, WHITE, NIGHT, NAVY, NAVY_LINE, SHOT_NAMES, color

Qt = QtCore.Qt
NUMBER, KIND, DISTANCE, INFERRED = (Qt.UserRole + k for k in range(4))  # NUMBER is None for the heading of a kind


class ContactDelegate(QtWidgets.QStyledItemDelegate):
    """A bead (filled: in the film, ring: left out), the residue, the distance. 'inferred' is written out."""

    def sizeHint(self, option, index):
        return QtCore.QSize(100, 38 if index.data(NUMBER) is None else 30)

    def paint(self, p, option, index):
        p.save()
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = option.rect
        if option.state & QtWidgets.QStyle.State_HasFocus:
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor(255, 255, 255, 26))
            p.drawRoundedRect(r.adjusted(0, 1, -4, -1), 14, 14)
        on, head = index.data(Qt.CheckStateRole), index.data(NUMBER) is None
        f = QtGui.QFont(option.font)
        tone = QtGui.QColor(INTERACTION_COLORS_ON_NAVY[index.data(KIND)])
        size = 7 if head else 5
        centre = QtCore.QPointF(r.left() + 14, r.center().y() + (3 if head else 1))
        if not head:  # beads of one kind hang on one string
            p.setPen(QtGui.QPen(QtGui.QColor(NAVY_LINE), 1))
            last = index.row() + 1 == index.model().rowCount() or index.sibling(index.row() + 1, 0).data(NUMBER) is None
            p.drawLine(QtCore.QPointF(centre.x(), r.top() - 8), QtCore.QPointF(centre.x(), centre.y() if last else r.bottom() + 1))
        p.setPen(QtGui.QPen(tone, 2))
        p.setBrush(tone if on == Qt.Checked else QtGui.QColor(NAVY))
        p.drawEllipse(centre, size, size)
        if on == Qt.PartiallyChecked:
            p.setBrush(tone)
            p.drawEllipse(centre, 2, 2)
        f.setWeight(QtGui.QFont.Bold if head else QtGui.QFont.Normal)
        p.setFont(f)
        p.setPen(QtGui.QColor(WHITE if on else MIST))
        box = r.adjusted(32, 5 if head else 0, -10, 0)
        p.drawText(box, Qt.AlignVCenter | Qt.AlignLeft, index.data(Qt.DisplayRole))
        if not head:
            p.drawText(box, Qt.AlignVCenter | Qt.AlignRight, index.data(DISTANCE))
            if index.data(INFERRED):
                p.setPen(QtGui.QColor(MIST))
                p.drawText(box.adjusted(0, 0, -58, 0), Qt.AlignVCenter | Qt.AlignRight, "inferred")
        p.restore()


# grey and violet are too dark on navy
INTERACTION_COLORS_ON_NAVY = {k: color(v).name() for k, v in INTERACTION_COLORS.items()} | dict(hydrophobic="#B9B9C4", pi_stack="#9C83EE", covalent="#C9C9C9")


class FileRow(QtWidgets.QWidget):
    """An extra file: a button to choose it, or its name and a button to take it away."""
    def __init__(self, what, choose, remove):
        super().__init__()
        self.button = QtWidgets.QPushButton(what, clicked=lambda *_: choose())
        self.name = QtWidgets.QLabel(objectName="extra")
        self.remove = QtWidgets.QPushButton("Remove", clicked=lambda *_: remove())
        self.remove.setAccessibleName(f"Remove: {what}")
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.button)
        row.addWidget(self.name, 1)
        row.addWidget(self.remove)
        self.set("")

    def set(self, path):
        self.button.setVisible(not path)
        self.name.setVisible(bool(path))
        self.remove.setVisible(bool(path))
        text = path.replace("\\", "/").rsplit("/", 1)[-1]
        self.name.setText(self.name.fontMetrics().elidedText(text, QtCore.Qt.ElideMiddle, 190))
        self.name.setToolTip(path)


class ContactList(QtWidgets.QListView):
    """Click or Space on a bead takes a contact out of the film or puts it back; on a heading, the whole kind."""
    hidden_changed = QtCore.pyqtSignal(set)

    def __init__(self):
        super().__init__()
        self.setItemDelegate(ContactDelegate(self))
        self.setModel(QtGui.QStandardItemModel(self))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setAccessibleName("Contacts")
        self.clicked.connect(self.toggle)

    def fill(self, structure, interactions, hidden):
        m = self.model()
        m.clear()
        for kind in KIND_NAMES:
            mine = [k for k, x in enumerate(interactions) if x.kind == kind]
            if not mine:
                continue
            self._add(f"{KIND_NAMES[kind]}", None, kind, True, "", False)
            for k in mine:
                x = interactions[k]
                self._add(partner_name(structure, x), k, kind, contact_key(structure, x) not in hidden, f"{x.distance:.2f} Å" if x.share is None else f"{x.share:.0%}", x.inferred)
                m.item(m.rowCount() - 1).setToolTip(
                    f"{'/'.join(structure.name[i] for i in x.ligand_atoms[:3])} of the ligand to {partner_name(structure, x)}"
                    + (f". There in {x.share:.0%} of the frames looked at, then {x.distance:.2f} Å on average" if x.share is not None else "")
                    + (". Inferred: the file does not hold everything needed to be sure." if x.inferred else ""))
        self._headings()

    def _add(self, text, number, kind, on, distance, inferred):
        it = QtGui.QStandardItem(text)
        it.setEditable(False)
        for role, v in ((NUMBER, number), (KIND, kind), (DISTANCE, distance), (INFERRED, inferred), (Qt.CheckStateRole, Qt.Checked if on else Qt.Unchecked)):
            it.setData(v, role)
        self.model().appendRow(it)

    def _items(self):
        return [self.model().item(k) for k in range(self.model().rowCount())]

    def _headings(self):
        for head in self._items():
            if head.data(NUMBER) is None:
                on = {i.checkState() for i in self._items() if i.data(KIND) == head.data(KIND) and i.data(NUMBER) is not None}
                head.setData(on.pop() if len(on) == 1 else Qt.PartiallyChecked, Qt.CheckStateRole)

    def toggle(self, index):
        it = self.model().itemFromIndex(index)
        new = Qt.Unchecked if it.checkState() == Qt.Checked else Qt.Checked
        for i in self._items():
            if i is it or (it.data(NUMBER) is None and i.data(KIND) == it.data(KIND)):
                i.setData(new, Qt.CheckStateRole)
        self._headings()
        self.hidden_changed.emit({i.data(NUMBER) for i in self._items() if i.data(NUMBER) is not None and i.checkState() == Qt.Unchecked})

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Space, Qt.Key_Return) and self.currentIndex().isValid():
            self.toggle(self.currentIndex())
        else:
            super().keyPressEvent(e)


def hexagon(x, y, r, turn=0):
    a = np.radians(turn) + np.arange(6) * np.pi / 3
    return QtGui.QPolygonF([QtCore.QPointF(x + r * u, y + r * v) for u, v in zip(np.cos(a), np.sin(a))])


def _shade(top, bottom, high, low):
    g = QtGui.QLinearGradient(0, top, 0, bottom)
    g.setColorAt(0, QtGui.QColor(high))
    g.setColorAt(1, QtGui.QColor(low))
    return QtGui.QBrush(g)


def icon(size):
    """The blue tile of easyFFDock; its metal complex is a play button here."""
    im = QtGui.QPixmap(size, size)
    im.fill(Qt.transparent)
    p = QtGui.QPainter(im)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.scale(size / 100, size / 100)
    g = QtGui.QLinearGradient(0, 0, 100, 100)
    g.setColorAt(0, QtGui.QColor(BLUE))
    g.setColorAt(1, QtGui.QColor(NAVY))
    p.setPen(Qt.NoPen)
    p.setBrush(g)
    p.drawRoundedRect(QtCore.QRectF(1, 1, 98, 98), 25, 25)
    p.setBrush(Qt.white)
    p.setPen(QtGui.QPen(Qt.white, 8, join=Qt.RoundJoin))
    p.drawPolygon(hexagon(50, 50, 31, 30))
    atoms = [QtCore.QPointF(50 + 23 * np.cos(a), 50 + 23 * np.sin(a)) for a in np.radians([0, 120, 240])]
    p.setBrush(QtGui.QColor(SKY))
    p.setPen(QtGui.QPen(QtGui.QColor(SKY), 5, join=Qt.RoundJoin))
    p.drawPolygon(QtGui.QPolygonF(atoms))
    p.setPen(QtGui.QPen(QtGui.QColor(INK), 5))
    for a in atoms:
        p.drawLine(QtCore.QPointF(50, 50), a)
    p.setBrush(QtGui.QColor(INK))
    p.setPen(Qt.NoPen)
    for a in atoms:
        p.drawEllipse(a, 6, 6)
    p.setBrush(QtGui.QColor(AQUA_LIGHT))
    p.setPen(QtGui.QPen(QtGui.QColor(INK), 2))
    p.drawEllipse(QtCore.QPointF(50, 50), 9, 9)
    p.end()
    return im


class Wordmark(QtWidgets.QWidget):
    """The name as in the logos: easy in blue, FILM in turquoise, and under it the line with the hexagons."""
    def __init__(self, size, line=False):
        super().__init__()
        self.letters, self.line = QtGui.QFont("Poppins"), line
        self.letters.setPixelSize(size)
        self.letters.setWeight(QtGui.QFont.Bold)
        m = QtGui.QFontMetricsF(self.letters)
        self.middle, self.wide = m.horizontalAdvance("easy"), m.horizontalAdvance("easyFILM")
        self.setFixedSize(int(self.wide) + 4, int(size * (1.5 if line else 1.1)))
        self.setAccessibleName("easyFILM")

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        size = self.letters.pixelSize()
        base = size * 0.8
        for text, x, high, low in (("easy", 0, SKY, BLUE), ("FILM", self.middle, AQUA_LIGHT, AQUA)):
            path = QtGui.QPainterPath()
            path.addText(x, base, self.letters, text)
            p.fillPath(path, _shade(base - 0.7 * size, base + 0.1 * size, high, low))
        if not self.line:
            return
        y, r = size * 1.25, size * 0.1
        g = QtGui.QLinearGradient(0, 0, self.wide, 0)
        g.setColorAt(0, QtGui.QColor(BLUE))
        g.setColorAt(1, QtGui.QColor(AQUA_LIGHT))
        p.setPen(QtGui.QPen(QtGui.QBrush(g), max(2, size * 0.028), cap=Qt.RoundCap))
        ends = [-1.6 * r] + [self.wide * k for k in (0.2, 0.52, 0.86)] + [self.wide + 1.4 * r]
        for a, b in zip(ends, ends[1:]):
            p.drawLine(QtCore.QPointF(a + 1.8 * r, y), QtCore.QPointF(b - 1.8 * r, y))
        for x in ends[1:-1]:
            p.drawPolygon(hexagon(x, y, r))


class StartPicture(QtWidgets.QWidget):
    """Fills the window; darker on the left, where the words are."""
    def __init__(self):
        super().__init__()
        self.picture = QtGui.QPixmap(os.path.join(os.path.dirname(__file__), "start.jpg"))

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        size = self.picture.size().scaled(self.size(), Qt.KeepAspectRatioByExpanding)
        p.drawPixmap(QtCore.QRect(QtCore.QPoint(self.width() - size.width(), (self.height() - size.height()) // 2), size), self.picture)
        shade = QtGui.QLinearGradient(0, 0, self.width() * 0.62, 0)
        dark, clear = QtGui.QColor(NIGHT), QtGui.QColor(NIGHT)
        dark.setAlpha(245)
        clear.setAlpha(0)
        shade.setColorAt(0, dark)
        shade.setColorAt(0.45, dark)
        shade.setColorAt(1, clear)
        p.fillRect(self.rect(), shade)


class Choice(QtWidgets.QComboBox):
    """The style sheet takes the arrow away; this draws one."""
    def paintEvent(self, e):
        super().paintEvent(e)
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(QtGui.QPen(QtGui.QColor(MIST), 2, cap=Qt.RoundCap, join=Qt.RoundJoin))
        x, y = self.width() - 18, self.height() / 2
        p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x - 5, y - 2), QtCore.QPointF(x, y + 3), QtCore.QPointF(x + 5, y - 2)]))


class Framed(QtWidgets.QWidget):
    """Holds the view in the shape of the film. A wide film may use all the room there is."""
    def __init__(self, view):
        super().__init__()
        self.view, self.aspect = view, WIDE
        view.setParent(self)

    def set_aspect(self, aspect):
        self.aspect = aspect
        self.resizeEvent(None)

    def resizeEvent(self, e):
        w, h = self.width(), self.height()
        if self.aspect <= 1:
            w, h = min(w, round(h * self.aspect)), min(h, round(w / self.aspect))
        self.view.setGeometry((self.width() - w) // 2, (self.height() - h) // 2, w, h)


class Preview(QtWidgets.QDialog):
    """Shows a finished picture, and saves it where and as what the user wants. files: the same picture as {suffix: path}"""
    def __init__(self, parent, title, files, save):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.files, self.image = files, QtGui.QImage(files[".png"])
        self.picture = QtWidgets.QLabel(alignment=Qt.AlignCenter)
        self.picture.setAccessibleName(title)
        self.picture.setStyleSheet("background: white; border-radius: 8px")
        self.picture.setMinimumSize(200, 200)
        self.picture.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.note = QtWidgets.QLabel("", objectName="note")
        self.note.setWordWrap(True)
        self.save_button = QtWidgets.QPushButton("Save", objectName="main", clicked=lambda *_: save(self))
        box, row = QtWidgets.QVBoxLayout(self), QtWidgets.QHBoxLayout()
        box.setContentsMargins(20, 20, 20, 16)
        row.addWidget(self.note, 1)
        row.addWidget(self.save_button)
        row.addWidget(QtWidgets.QPushButton("Close", clicked=lambda *_: self.close()))
        box.addWidget(self.picture, 1)
        box.addLayout(row)
        room = self.screen().availableGeometry() if hasattr(self, "screen") else QtWidgets.QApplication.primaryScreen().availableGeometry()
        size = self.image.size().scaled(room.width() * 2 // 3, room.height() * 3 // 4, Qt.KeepAspectRatio)
        self.resize(max(420, size.width() + 40), size.height() + 90)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.layout().activate()
        ratio = self.devicePixelRatioF()
        shown = QtGui.QPixmap.fromImage(self.image.scaled((QtCore.QSizeF(self.picture.size()) * ratio).toSize(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        shown.setDevicePixelRatio(ratio)
        self.picture.setPixmap(shown)


class PlayButton(QtWidgets.QPushButton):
    """Round and turquoise. Its text, Play or Pause, is for screen readers and the tooltip."""
    def __init__(self, act):
        super().__init__("Play", clicked=lambda *_: act())
        self.setFixedSize(66, 66)
        self.setCursor(Qt.PointingHandCursor)

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        on = self.isEnabled()
        fill = QtGui.QLinearGradient(0, 0, 0, self.height())
        fill.setColorAt(0, QtGui.QColor(AQUA_LIGHT if on else NAVY))
        fill.setColorAt(1, QtGui.QColor(AQUA if on else NAVY))
        p.setBrush(QtGui.QColor(AQUA_LIGHT) if on and self.underMouse() else QtGui.QBrush(fill))
        p.setPen(QtGui.QPen(QtGui.QColor(WHITE if self.hasFocus() else AQUA_LIGHT if on else NAVY_LINE), 2.5 if self.hasFocus() else 1))
        p.drawEllipse(QtCore.QRectF(2, 2, 62, 62))
        p.setPen(Qt.NoPen)
        p.setBrush(QtGui.QColor(INK if on else NAVY_LINE))
        if self.text() == "Pause":
            p.drawRoundedRect(QtCore.QRectF(23, 21, 7, 24), 2, 2)
            p.drawRoundedRect(QtCore.QRectF(36, 21, 7, 24), 2, 2)
        else:
            p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(26, 20), QtCore.QPointF(26, 46), QtCore.QPointF(48, 33)]))


class BeadLine(QtWidgets.QWidget):
    """The film as a strip of pictures, and under it a string of beads: one per contact, where it appears, and a ring where the
    crystal ligand appears. The hexagon is where you are; drag it. While a film is made the string fills with colour."""
    frame_chosen = QtCore.pyqtSignal(int)
    EDGE, TOP, TALL = 12, 6, 74
    PICTURES = 9

    def __init__(self):
        super().__init__()
        self.setFixedHeight(142)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.setAccessibleName("Film position")
        self.clear()

    def set_film(self, scenes, kinds):
        self.frames, self.story = len(scenes), story(scenes)
        first = {}
        for s in scenes:
            for k, v in s.interactions.items():
                if v > 0:
                    first.setdefault(k, s.index)
        self.beads = [(f, kinds[k]) for k, f in sorted(first.items(), key=lambda x: x[1])]
        self.crystal = next((s.index for s in scenes if s.opacity["reference"] >= 0.5), None)
        self.set_frame(min(self.frame, self.frames - 1))

    def picture_frames(self):
        """The frames in the middle of each picture of the strip."""
        return [int((k + 0.5) / self.PICTURES * self.frames) for k in range(self.PICTURES)]

    def set_pictures(self, pictures):
        self.pictures = pictures
        self.update()

    def clear(self):
        self.frames, self.story, self.beads, self.frame, self.done, self.crystal, self.pictures = 0, 0, [], 0, None, None, []
        self.update()

    def set_frame(self, k):
        self.frame = k
        self.setAccessibleDescription(f"{k / FPS:.1f} seconds of {self.frames / FPS:.0f}")
        self.update()

    def set_done(self, share):
        self.done = share
        self.update()

    def _x(self, frame):
        return self.EDGE + (self.width() - 2 * self.EDGE) * frame / max(1, self.frames - 1)

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHints(QtGui.QPainter.Antialiasing | QtGui.QPainter.SmoothPixmapTransform)
        if not self.frames:
            return
        self._strip(p)
        y = self.TOP + self.TALL + 20.0
        line = lambda a, b, c, w: (p.setPen(QtGui.QPen(QtGui.QColor(c), w, cap=Qt.RoundCap)), p.drawLine(QtCore.QPointF(a, y), QtCore.QPointF(b, y)))
        line(self._x(0), self._x(self.frames - 1), NAVY_LINE, 3)
        if self.done is not None:
            line(self._x(0), self._x(self.done * (self.frames - 1)), AQUA, 7)
        for name, (a, b) in [*spans(self.story).items(), ("closing", (self.story, self.frames))]:
            here = a <= self.frame < b
            p.setPen(QtGui.QColor(WHITE if here else MIST))
            box = QtCore.QRectF(self._x(a) + (0 if a else -self.EDGE + 2), y + 12, self._x(b) - self._x(a) - 6, 24)
            p.drawText(box, Qt.AlignLeft | Qt.AlignVCenter, p.fontMetrics().elidedText(SHOT_NAMES[name], Qt.ElideRight, int(box.width())))
        p.setPen(QtGui.QPen(QtGui.QColor(NAVY), 1.5))
        for frame, kind in self.beads:
            p.setBrush(QtGui.QColor(INTERACTION_COLORS_ON_NAVY[kind]))
            p.drawEllipse(QtCore.QPointF(self._x(frame), y), 7, 7)
        if self.crystal is not None:
            p.setPen(QtGui.QPen(QtGui.QColor(WHITE), 2.5))
            p.setBrush(QtGui.QColor(NAVY))
            p.drawEllipse(QtCore.QPointF(self._x(self.crystal), y), 7, 7)
        x = self._x(self.frame)
        p.setPen(QtGui.QPen(QtGui.QColor(AQUA), 2))
        p.drawLine(QtCore.QPointF(x, self.TOP - 4), QtCore.QPointF(x, y))
        p.setPen(QtGui.QPen(QtGui.QColor(WHITE), 3 if self.hasFocus() else 1.5))
        p.setBrush(QtGui.QColor(AQUA))
        p.drawPolygon(hexagon(x, y, 12, 30))

    def _strip(self, p):
        """Pictures of the film, side by side; what has been seen is bright."""
        n, wide = self.PICTURES, (self.width() - 2 * self.EDGE) / self.PICTURES
        whole = QtCore.QRectF(self.EDGE, self.TOP, self.width() - 2 * self.EDGE, self.TALL)
        shape = QtGui.QPainterPath()
        shape.addRoundedRect(whole, 10, 10)
        p.save()
        p.setClipPath(shape)
        p.fillRect(whole, QtGui.QColor(255, 255, 255, 30))
        for k, im in enumerate(self.pictures[:n]):
            box = QtCore.QRectF(self.EDGE + k * wide, self.TOP, wide - 2, self.TALL)
            scale = max(box.width() / im.width(), box.height() / im.height())
            source = QtCore.QRectF(0, 0, box.width() / scale, box.height() / scale)
            source.moveCenter(QtCore.QRectF(im.rect()).center())
            p.drawImage(box, im, source)
        x = self._x(self.frame)
        p.fillRect(QtCore.QRectF(x, self.TOP, whole.right() - x, self.TALL), QtGui.QColor(6, 18, 49, 130))
        p.restore()

    def _choose(self, k):
        if self.frames:
            self.set_frame(int(np.clip(k, 0, self.frames - 1)))
            self.frame_chosen.emit(self.frame)

    def mousePressEvent(self, e):
        self._choose(round((e.pos().x() - self.EDGE) / max(1, self.width() - 2 * self.EDGE) * (self.frames - 1)))

    def mouseMoveEvent(self, e):
        if e.buttons():
            self.mousePressEvent(e)

    def keyPressEvent(self, e):
        step = {Qt.Key_Left: -3, Qt.Key_Right: 3, Qt.Key_PageUp: -FPS, Qt.Key_PageDown: FPS, Qt.Key_Home: -10 ** 9, Qt.Key_End: 10 ** 9}.get(e.key())
        if step is None:
            super().keyPressEvent(e)
        else:
            self._choose(self.frame + step)
