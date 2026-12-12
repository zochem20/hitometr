"""Shared paths and the unchanged cleaning module supplied by participant 1."""

import os
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_clean_path = PROJECT_ROOT.parent / "eda" / "clean.py"
_spec = spec_from_file_location("_gamehit_role1_clean", _clean_path)
_clean = module_from_spec(_spec)
_spec.loader.exec_module(_clean)

clean_games = _clean.clean_games
WISHLISTS = _clean.WISHLISTS
TRAILER = _clean.TRAILER
YEAR = _clean.YEAR


def training_csv():
    """Find the default training CSV independently of the current directory."""
    return Path(os.environ.get("GAME_TRAIN_CSV", PROJECT_ROOT.parent / "data" / "train.csv")).expanduser()
