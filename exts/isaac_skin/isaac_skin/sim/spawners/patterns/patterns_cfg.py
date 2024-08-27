from __future__ import annotations

import torch
from collections.abc import Callable, Sequence
from dataclasses import MISSING
from typing import Literal

from omni.isaac.lab.utils import configclass

from omni.isaac.lab.sensors.ray_caster.patterns import PatternBaseCfg

from . import patterns


@configclass
class GridPatternCfg(PatternBaseCfg):
    """Configuration for the grid pattern for creating mesh.

    .. attention::
        The points are ordered based on the :attr:`ordering` attribute.

    """

    func: Callable = patterns.grid_pattern

    row: int = MISSING
    """Number of rows."""

    col: int = MISSING
    """Number of cols."""

    offset: tuple[float, float] = MISSING
    """offset along row and col (in meters)."""


@configclass
class FilePatternCfg(PatternBaseCfg):
    """Configuration for the grid pattern for creating mesh.

    Defines a 2D grid of rays in the coordinates of the sensor.

    .. attention::
        The points are ordered based on the :attr:`ordering` attribute.

    """

    func: Callable = patterns.grid_pattern

    config_file_path: str = MISSING
    """Path of config file of skin group."""
