from __future__ import annotations

import torch
from collections.abc import Callable, Sequence
from dataclasses import MISSING
from typing import Literal

from omni.isaac.lab.utils import configclass

from . import patterns


@configclass
class PatternBaseCfg:
    """Base configuration for a pattern."""

    func: Callable[[PatternBaseCfg], tuple[list, list, dict]] = MISSING
    """Function to generate the pattern.

    The function should take in the configuration and the device name as arguments. It should return
    the pattern's starting positions and directions as a tuple of torch.Tensor.
    """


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

    height: float = MISSING
    """Height of z axis"""

    offset: tuple[float, float] = MISSING
    """offset along row and col (in meters)."""


@configclass
class HivePatternCfg(PatternBaseCfg):
    """Configuration for the grid pattern for creating mesh.

    .. attention::
        The points are ordered based on the :attr:`ordering` attribute.

    """

    func: Callable = patterns.hive_pattern

    row: int = MISSING
    """Number of rows."""

    col: int = MISSING
    """Number of cols."""

    height: float = MISSING
    """Height of z axis"""

    hexagon_radius: float = MISSING
    """Radius of 2D hexagon."""


@configclass
class FilePatternCfg(PatternBaseCfg):
    """Configuration for the grid pattern for creating mesh.

    Defines a 2D grid of rays in the coordinates of the sensor.

    .. attention::
        The points are ordered based on the :attr:`ordering` attribute.

    """

    func: Callable = patterns.pattern_from_file

    mode: Literal["cylinder", "plane"] = "cylinder"

    config_file_path: str = MISSING
    """Path of config file of skin group."""
