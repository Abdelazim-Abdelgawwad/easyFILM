"""A free energy profile the user has, from WHAM or as two columns: distance and energy."""
from dataclasses import dataclass

import numpy as np

from .structure import LoadError

GAS = {"kcal/mol": 0.0019872, "kJ/mol": 0.0083145}  # R, per kelvin
KELVIN = 250, 400  # a simulation is between these


@dataclass(frozen=True, eq=False)
class Profile:
    x: np.ndarray  # A
    y: np.ndarray  # nan where nothing was sampled
    unit: str      # "" if the file does not tell


def load_profile(path):
    rows, header = [], []
    with open(path, errors="replace") as f:
        for line in f:
            if rows and line.lower().startswith("#window"):  # WHAM writes the windows below the profile
                break
            words = line.replace(",", " ").split()
            try:
                rows.append([float(w) for w in words[:5]])
            except ValueError:
                header = header or [w.lower().lstrip("#") for w in words]
    rows = [r for r in rows if len(r) > 1 and np.isfinite(r[0])]
    v = np.array([r[:min(map(len, rows))] for r in rows])
    v = v[np.argsort(v[:, 0])] if len(v) else np.zeros((0, 2))
    there = np.flatnonzero(np.isfinite(v[:, 1]))
    if len(there) < 4 or (np.diff(v[:, 0]) <= 0).any():
        raise LoadError("This is not an energy profile. It needs a distance in the first column, each once, and its energy in the second.")
    v = v[there[0]:there[-1] + 1]
    y = np.where(np.isfinite(v[:, 1]), v[:, 1], np.nan)
    k = header.index("prob") if "prob" in header else 0
    return Profile(v[:, 0], y, _unit(y, v[:, k]) if 0 < k < v.shape[1] else "")


def _unit(y, p):
    """Energy and probability of a WHAM file give kT, and that is in the unit of the energy."""
    top = int(np.nanargmin(y))
    k = np.flatnonzero((p > 1e-3) & (y - y[top] > 0.1))  # six decimals are written
    if not len(k) or p[top] <= 0 or (p[k] >= p[top]).any():
        return ""
    kT = np.median((y[k] - y[top]) / np.log(p[top] / p[k]))
    return next((unit for unit, R in GAS.items() if KELVIN[0] < kT / R < KELVIN[1]), "")
