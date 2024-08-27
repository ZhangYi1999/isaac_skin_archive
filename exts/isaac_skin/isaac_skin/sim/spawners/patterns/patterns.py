from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import patterns_cfg
from isaac_skin.utils import load_skin_xml_tuple


def grid_pattern(cfg: patterns_cfg.GridPatternCfg):

    translations = []
    orientations = []

    for i in range(cfg.row):
        for j in range(cfg.col):
            x = j * cfg.offset[0]
            y = i * cfg.offset[1]
            translations.append((x, y))
            orientations.append((1, 0, 0, 0))

    return tuple(translations), tuple(orientations)


def pattern_from_file(cfg: patterns_cfg.GridPatternCfg):
    root_translation, root_orientation, cells = load_skin_xml_tuple(cfg.config_file_path)
