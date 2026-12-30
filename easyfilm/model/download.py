"""Get an entry of the Protein Data Bank by its code."""
import os
import re
import urllib.error
import urllib.request

from .structure import LoadError

ADDRESS = "https://files.rcsb.org/download/{}.cif"
FOLDER = os.path.join(os.path.expanduser("~"), "easyFILM")


def is_code(text):
    return re.fullmatch(r"[1-9][A-Za-z0-9]{3}", text.strip()) is not None


def fetch(code, folder=None):
    """The path of its file. An entry that is already there is not loaded again."""
    code = code.strip().upper()
    if not is_code(code):
        raise LoadError(f"{code or 'This'} is not a PDB code. It has four characters, for example 3FXZ.")
    path = os.path.join(folder or FOLDER, f"{code}.cif")
    if os.path.exists(path):
        return path
    try:
        with urllib.request.urlopen(ADDRESS.format(code), timeout=30) as answer:
            data = answer.read()
    except urllib.error.HTTPError as e:
        raise LoadError(f"The PDB has no file for {code}." if e.code == 404 else f"The PDB did not send {code} (error {e.code}). Try again later.") from None
    except OSError as e:  # no network, or too slow
        raise LoadError(f"Could not reach the PDB: {getattr(e, 'reason', e)}") from None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(f"{path}.part", "wb") as f:
        f.write(data)
    os.replace(f"{path}.part", path)
    return path
