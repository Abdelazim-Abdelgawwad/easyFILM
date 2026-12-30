"""The live PyMOL view inside the window."""
import os
import time

import numpy as np
from PIL import Image
from PyQt5 import QtCore, QtGui, QtWidgets

from ..film.scene import Camera, atom_at, settled


class Viewer(QtWidgets.QWidget):
    """load(), show_scene(), camera(). The window needs nothing else, so tests can put something simple in its place."""
    moved = QtCore.pyqtSignal()  # the user turned, moved or zoomed
    picked = QtCore.pyqtSignal(int)  # the user clicked this atom

    def __init__(self, open_file):
        super().__init__()
        from pymol.invocation import options
        options.internal_gui = options.internal_feedback = 0
        options.multisample = 1
        from pmg_qt.pymol_gl_widget import PyMOLGLWidget
        viewer = self

        class View(PyMOLGLWidget):
            def load_dialog(self, path):  # PyMOL's drop handler calls this
                open_file(path)

            pressed = None
            before, second = (-1e9, QtCore.QPoint()), False  # the last press; is this one the second of a double click?
            right = None  # a press of the right button that PyMOL does not know of yet

            def mousePressEvent(self, ev, state=0):  # PyMOL calls this for the release too, with state 1
                if not state:
                    now = time.monotonic()
                    self.second = now - self.before[0] < 0.5 and (ev.pos() - self.before[1]).manhattanLength() < 8
                    self.before = now, ev.pos()
                    self.pressed = None if self.second else ev.pos()
                if self.second:  # PyMOL would open its own menu
                    return
                if ev.button() == QtCore.Qt.RightButton:  # the same for a click; but a drag zooms
                    if not state:
                        self.right = QtGui.QMouseEvent(ev)
                        return
                    if self.right is not None:
                        self.right = None
                        return
                super().mousePressEvent(ev, state)

            def mouseMoveEvent(self, ev):
                if self.second and ev.buttons():
                    return
                if self.right is not None and (ev.pos() - self.right.pos()).manhattanLength() > 3:
                    super().mousePressEvent(self.right)
                    self.right = None
                super().mouseMoveEvent(ev)
                if ev.buttons() and self.pressed is not None and (ev.pos() - self.pressed).manhattanLength() > 3:
                    self.pressed = None  # it is a turn, not a click
                if ev.buttons() and self.pressed is None:
                    viewer.moved.emit()

            def mouseReleaseEvent(self, ev):
                super().mouseReleaseEvent(ev)
                if self.pressed is not None and ev.button() == QtCore.Qt.LeftButton:
                    viewer.click(ev.x(), ev.y())

            def wheelEvent(self, ev):  # PyMOL's own wheel moves the clipping planes
                v = list(self.cmd.get_view())
                far = np.clip(-v[11] * 0.999 ** ev.angleDelta().y(), 15, 2000)
                v[15], v[16], v[11] = max(1.0, v[15] + far + v[11]), v[16] + far + v[11], -far
                self.cmd.set_view(v)
                viewer.moved.emit()

        self.view = View(None)
        self.view.gui = self.view
        box = QtWidgets.QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self.view)
        self.renderer = None
        self.chart = QtWidgets.QLabel(self)  # the length of a bond that changes, as in the film
        self.chart.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.card = None  # the scene, while a still picture of it with the closing card covers the view
        self.moved.connect(self._uncover)

    def load(self, structure, ligand, interactions, reference=None):
        from ..render.pymol_renderer import PymolRenderer
        self.renderer = PymolRenderer(structure, ligand, interactions, "draft", max(1, (os.cpu_count() or 2) // 2), reference=reference)
        self.renderer.glass = False  # so the box looks the same live and behind the closing card
        for k, v in dict(internal_gui=0, internal_feedback=0, mouse_selection_mode=0, logging=0).items():
            self.view.cmd.set(k, v)
        if structure.motion:  # every stick is made anew for every step
            self.view.cmd.set("stick_quality", 6)
        self.renderer._shoot = self._shoot  # quickly, as the window draws it
        self.view.cmd.mask("all")  # a click must not select atoms

    def click(self, x, y):
        if self.renderer is None:
            return
        w, h, v = self.view.width(), self.view.height(), self.view.cmd.get_view()
        i = atom_at(self.camera(), self.renderer.s.xyz, (2 * x - w) / h, 1 - 2 * y / h, v[15], v[16])
        if i is not None:
            self.picked.emit(i)

    def set_look(self, *looks):
        self.renderer.set_look(*looks)
        self.view.update()

    def set_texts(self, distances, rmsd, ligand_name, energy, cards):
        """Which of them the film has, and what the ligand is called there."""
        self.renderer.distances, self.renderer.show_rmsd, self.renderer.ligand_name, self.renderer.energy, self.renderer.cards = distances, rmsd, ligand_name, energy, cards

    def _show_chart(self, scene):
        from ..render.chart import on_white, place
        scale = self.devicePixelRatioF()
        size = round(self.width() * scale), round(self.height() * scale)
        if scene.closing and self.card is None and self.renderer.cards:
            self.renderer.size, self.card = size, scene
            img = self.renderer.compose(settled(scene)).convert("RGBA")
            self.renderer._apply(settled(scene))
            return self._show_picture(img, (0, 0))
        if (words := self.renderer.cards.layers(scene, size)) and words[0][2] >= 0.5:
            box = words[0][0].getbbox()
            img = Image.new("RGBA", size, "white")  # nothing can be half transparent over the view
            img.alpha_composite(words[0][0])
            return self._show_picture(img.crop(box), (box[0] / scale, box[1] / scale))
        if not (panels := self.renderer.panels(scene, (self.width() * scale, self.height() * scale))) or panels[0][1] < 0.5:
            return self.chart.hide()
        img = on_white(panels[0][0]) if panels[0][2] else panels[0][0]
        self._show_picture(img, place(scene.corner, (self.width(), self.height()), (img.width / scale, img.height / scale)))

    def _uncover(self):
        """The user turns the molecule: the view itself, with the words on white."""
        if self.card is not None and self.chart.width() >= self.width():
            self._show_chart(self.card)

    def _shoot(self, size):
        self.view.makeCurrent()
        self.view.paintGL()  # into the hidden buffer, so nothing flashes on the screen
        image = self.view.grabFramebuffer() if hasattr(self.view, "grabFramebuffer") else self.view.grabFrameBuffer()
        image = image.convertToFormat(QtGui.QImage.Format_RGBA8888)
        return Image.frombytes("RGBA", (image.width(), image.height()), image.constBits().asstring(image.byteCount())).convert("RGB").resize(size)

    def _show_picture(self, img, at):
        picture = QtGui.QPixmap.fromImage(QtGui.QImage(img.tobytes(), img.width, img.height, 4 * img.width, QtGui.QImage.Format_RGBA8888))
        picture.setDevicePixelRatio(self.devicePixelRatioF())
        self.chart.setPixmap(picture)
        self.chart.adjustSize()
        self.chart.move(*map(round, at))
        self.chart.show()

    def show_scene(self, scene, keep_camera=False):
        if self.renderer is None:
            return
        view = self.view.cmd.get_view()
        self.renderer._camera(scene)
        if keep_camera:
            self.view.cmd.set_view(view)
        before = self.renderer.partners
        self.renderer._apply(settled(scene))
        if self.renderer.partners != before:  # new sticks: PyMOL must not select them either
            self.view.cmd.mask("all")
        self.card = None
        self._show_chart(scene)
        self.view.update()

    def pictures(self, scenes, width=260):
        """Small pictures of these scenes, taken without showing them. The caller shows the current scene again."""
        out = []
        for s in scenes:
            self.show_scene(s)
            self.view.makeCurrent()
            self.view.paintGL()  # into the hidden buffer, so nothing flashes on the screen
            image = self.view.grabFramebuffer() if hasattr(self.view, "grabFramebuffer") else self.view.grabFrameBuffer()
            out.append(image.scaledToWidth(width, QtCore.Qt.SmoothTransformation))
        return out

    def camera(self):
        v = self.view.cmd.get_view()
        rot = np.array(v[:9]).reshape(3, 3).T
        # PyMOL keeps sideways moves apart from the centre; a Camera has only the centre
        center = np.array(v[12:15]) - np.array([v[9], v[10], 0.0]) @ rot
        return Camera(rot, center, float(-v[11]))
