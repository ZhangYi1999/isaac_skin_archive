from __future__ import annotations

from collections.abc import Callable
from dataclasses import MISSING
from typing import Literal

from omni.isaac.lab.sim.spawners import materials
from omni.isaac.lab.sim.spawners.meshes.meshes_cfg import MeshCfg
from omni.isaac.lab.utils import configclass


from . import meshes


@configclass
class MeshHexagonalPrismCfg(MeshCfg):
    """Configuration parameters for a hexagonal prism mesh prim with deformable properties.

    See :meth:`spawn_mesh_hexagonal_prism` for more information.
    """

    func: Callable = meshes.spawn_mesh_hexagonal_prism

    radius: float = MISSING
    """Height of the hexagon (in m)."""

    height: float = MISSING
    """Height of the prism (in m)."""


@configclass
class MeshHexagonalPrismGroupCfg(MeshHexagonalPrismCfg):
    """Configuration parameters for a hexagonal prism mesh prim with deformable properties.

    See :meth:`spawn_mesh_hexagonal_prism_group` for more information.
    """

    func: Callable = meshes.spawn_mesh_hexagonal_prism_group

    attached_mesh: str = MISSING
    """USD Path of attached Prim."""
