"""Configuration for the ray-cast sensor."""

from __future__ import annotations

import torch
from collections.abc import Callable, Sequence
from dataclasses import MISSING
from typing import Literal

from omni.isaac.lab.utils import configclass
from omni.isaac.lab.sensors.ray_caster.patterns import PatternBaseCfg

from . import custom_patterns


@configclass
class CirclePatternCfg(PatternBaseCfg):
    """Configuration for the circular pattern for ray-casting.

    Defines a single circle with rays that originate outward from the circumference.
    """

    func: Callable = custom_patterns.circle_pattern

    radius: float = MISSING
    """The radius of the circle (in meters)."""

    num_rays: int = MISSING
    """The number of rays around the circle."""
