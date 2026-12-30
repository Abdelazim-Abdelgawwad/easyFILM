"""The look of the window: a small cinema in navy, only the screen is white."""
import os

from PyQt5 import QtGui

# the colours of the easyFFDock and easyPARM logos
NIGHT, NAVY, NAVY_LIGHT, NAVY_LINE = "#061231", "#0B2257", "#15407F", "#4C7DB8"
BLUE, SKY = "#1B84CB", "#8AD2FA"
WHITE, MIST = "#F5FAFF", "#A9C7E6"      # text on navy, quiet text on navy
AQUA, AQUA_LIGHT, CORAL = "#17B3B8", "#2FE6E6", "#FF9C85"  # what is active; what is wrong
INK = "#081B47"  # text on aqua

SHOT_NAMES = dict(overview="Whole structure", approach="Moving in", interactions="Contacts appear", orbit="Around the ligand", hold="", closing="Closing card")


def color(rgb):
    return QtGui.QColor.fromRgbF(*rgb)


def load_fonts():
    folder = os.path.join(os.path.dirname(__file__), "fonts")
    for f in sorted(os.listdir(folder)):
        if f.endswith(".ttf"):
            QtGui.QFontDatabase.addApplicationFont(os.path.join(folder, f))


LOOK_NAMES = dict(porcelain="Porcelain", glass="Glass", surface="Glass surface", colour="Coloured by shape", licorice="Licorice", cpk="CPK, balls and sticks", spheres="Spheres, full size",
                  violet="Violet", dark="Dark grey", light="Light grey", pink="Pink", brown="Brown")
AQUA_FILL = f"qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {AQUA_LIGHT}, stop:1 {AQUA})"
GLASS, GLASS_LIGHT, EDGE = "rgba(255,255,255,18)", "rgba(255,255,255,38)", "rgba(255,255,255,46)"

STYLE = f"""
* {{ font-family: 'Poppins'; font-size: 13px; color: {WHITE}; }}
QWidget#cinema {{ background: qradialgradient(cx:0.62, cy:0.35, radius:0.95, fx:0.62, fy:0.35, stop:0 #17609F, stop:0.45 {NAVY}, stop:1 {NIGHT}); }}
QToolTip {{ background: {NIGHT}; color: {WHITE}; border: 1px solid {NAVY_LINE}; padding: 4px 6px; }}
QLabel {{ background: transparent; }}
QLabel#name {{ font-size: 25px; font-weight: 700; }}
QLabel#file, QLabel#extra {{ color: {MIST}; }}
QLabel#head {{ font-size: 15px; font-weight: 700; padding-top: 12px; }}
QLabel#rmsd {{ font-size: 18px; font-weight: 700; color: {AQUA_LIGHT}; }}
QLabel#lead {{ font-size: 20px; font-weight: 500; }}
QLabel#note {{ color: {MIST}; }}
QLabel#note[wrong="true"] {{ color: {CORAL}; font-weight: 700; }}
QListView {{ background: transparent; border: 0; outline: 0; }}
QListView#ligands::item {{ color: {WHITE}; padding: 6px 14px; border-radius: 15px; border: 1px solid transparent; }}
QListView#ligands::item:hover {{ background: {GLASS}; }}
QListView#ligands::item:selected {{ background: {GLASS_LIGHT}; border: 1px solid {AQUA}; color: {WHITE}; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background: {GLASS}; border: 1px solid {EDGE}; border-radius: 15px; padding: 6px 14px;
             selection-background-color: {AQUA}; selection-color: {INK}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border: 1px solid {AQUA}; }}
QSpinBox, QDoubleSpinBox {{ min-width: 48px; }}
QComboBox::drop-down {{ border: 0; width: 22px; }}
QComboBox QAbstractItemView {{ background: {NAVY}; border: 1px solid {NAVY_LINE}; selection-background-color: {NAVY_LIGHT}; }}
QPushButton {{ background: {GLASS}; border: 1px solid {EDGE}; border-radius: 15px; padding: 6px 16px; font-weight: 500; }}
QPushButton:hover {{ background: {GLASS_LIGHT}; border-color: {MIST}; }}
QPushButton:focus {{ border: 1px solid {AQUA}; }}
QPushButton:disabled {{ color: {NAVY_LINE}; border-color: rgba(255,255,255,20); background: transparent; }}
QPushButton#main {{ background: {AQUA_FILL}; border: 1px solid {AQUA_LIGHT}; color: {INK}; font-weight: 700; }}
QPushButton#main:hover {{ background: {AQUA_LIGHT}; }}
QPushButton#main:focus {{ border: 2px solid {WHITE}; padding: 5px 15px; }}
QPushButton#main:disabled {{ background: {NAVY_LIGHT}; border-color: {NAVY_LIGHT}; color: {NAVY_LINE}; }}
QPushButton#start {{ background: {AQUA_FILL}; border: 1px solid {AQUA_LIGHT}; border-radius: 23px; padding: 12px 34px; color: {INK}; font-size: 17px; font-weight: 700; }}
QPushButton#start:hover {{ background: {AQUA_LIGHT}; }}
QPushButton#start:focus {{ border: 2px solid {WHITE}; padding: 11px 33px; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border: 1px solid {MIST}; border-radius: 8px; background: transparent; }}
QCheckBox::indicator:checked {{ background: {AQUA}; border: 1px solid {AQUA_LIGHT}; }}
QCheckBox:focus {{ color: {AQUA_LIGHT}; }}
QDialog, QMenu {{ background: {NAVY}; }}
QDialog QTreeView, QDialog QListView {{ background: {NIGHT}; border: 1px solid {NAVY_LINE}; border-radius: 6px; alternate-background-color: {NIGHT};
             selection-background-color: {NAVY_LIGHT}; selection-color: {WHITE}; }}
QDialog QTreeView::item, QDialog QListView::item {{ padding: 3px; }}
QHeaderView {{ background: {NAVY_LIGHT}; }}
QHeaderView::section {{ background: {NAVY_LIGHT}; color: {WHITE}; border: 0; padding: 5px 8px; }}
QDialog QToolButton {{ background: {MIST}; border-radius: 6px; padding: 3px; margin: 1px; }}
QDialog QToolButton:hover, QMenu::item:selected {{ background: {AQUA}; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {NAVY_LINE}; border-radius: 4px; min-height: 30px; }}
QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: {NAVY_LINE}; border-radius: 4px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; height: 0; width: 0; }}
"""
