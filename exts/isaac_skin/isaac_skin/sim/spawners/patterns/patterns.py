from __future__ import annotations

from typing import TYPE_CHECKING

import math
import xml.etree.ElementTree as ET

if TYPE_CHECKING:
    from . import patterns_cfg


from isaac_skin.utils import get_tranlation_tuple_from_xml, get_orientation_tuple_from_xml


def grid_pattern(cfg: patterns_cfg.GridPatternCfg):

    root_translation = (0, 0, 0)
    root_orientation = (1, 0, 0, 0)
    cells = {"ids": [], "translations": [], "orientations": []}

    id = 0
    for i in range(cfg.row):
        for j in range(cfg.col):
            x = j * cfg.offset[0]
            y = i * cfg.offset[1]
            cells["ids"].append(id)
            cells["translations"].append((x, y, cfg.height))
            cells["orientations"].append((1, 0, 0, 0))
            id += 1

    return root_translation, root_orientation, cells


# def hive_pattern(cfg: patterns_cfg.HivePatternCfg):

#     root_translation = (0, 0, 0)
#     root_orientation = (1, 0, 0, 0)
#     cells = {"ids": [], "translations": [], "orientations": []}

#     id = 0
#     for row in range(cfg.row):
#         for col in range(cfg.col):
#             x = col * cfg.hexagon_radius * 1.5 * 1.1
#             if col % 2 == 0:
#                 y = row * cfg.hexagon_radius * math.sqrt(3) * 1.1
#             else:
#                 y = (row + 0.5) * cfg.hexagon_radius * math.sqrt(3) * 1.1
#             cells["ids"].append(id)
#             cells["translations"].append((x, y, cfg.height))
#             cells["orientations"].append((1, 0, 0, 0))
#             id += 1

#     return root_translation, root_orientation, cells


def hive_pattern(cfg: patterns_cfg.HivePatternCfg):
    root_translation = (0, 0, 0)
    root_orientation = (1, 0, 0, 0)
    cells = {"ids": [], "translations": [], "orientations": []}

    id = 0
    # Calculate the total width and height of the pattern
    max_x = (cfg.col - 1) * cfg.hexagon_radius * 1.5 * 1.1
    max_y = (cfg.row - 1) * cfg.hexagon_radius * math.sqrt(3) * 1.1
    # Adjust for odd columns which offset the rows
    if cfg.col > 1:
        max_y += 0.5 * cfg.hexagon_radius * math.sqrt(3) * 1.1

    # Center the pattern by shifting x and y
    x_offset = max_x / 2
    y_offset = max_y / 2

    for row in range(cfg.row):
        for col in range(cfg.col):
            x = col * cfg.hexagon_radius * 1.5 * 1.1 - x_offset
            if col % 2 == 0:
                y = row * cfg.hexagon_radius * math.sqrt(3) * 1.1 - y_offset
            else:
                y = (row + 0.5) * cfg.hexagon_radius * math.sqrt(3) * 1.1 - y_offset
            cells["ids"].append(id)
            cells["translations"].append((x, y, cfg.height))
            cells["orientations"].append((1, 0, 0, 0))
            id += 1

    return root_translation, root_orientation, cells


def pattern_from_file(cfg: patterns_cfg.FilePatternCfg):

    root = ET.parse(cfg.config_file_path)
    tf_rootCell_base = root.find(".//tf_rootCell_base")

    root_translation = get_tranlation_tuple_from_xml(tf_rootCell_base.find(".//pos/matrix"))
    root_orientation = get_orientation_tuple_from_xml(tf_rootCell_base.find(".//rot/matrix"))

    # Extract each cell's id, position, and rotation
    cells = {"ids": [], "translations": [], "orientations": []}
    for cell in root.findall(".//cell"):
        cells["ids"].append(cell.get("id"))
        cells["translations"].append(get_tranlation_tuple_from_xml(cell.find(".//pos/matrix")))
        cells["orientations"].append(get_orientation_tuple_from_xml(cell.find(".//rot/matrix")))

    return root_translation, root_orientation, cells
