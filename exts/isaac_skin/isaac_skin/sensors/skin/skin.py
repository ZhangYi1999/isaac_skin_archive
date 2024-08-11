from __future__ import annotations

import numpy as np
import re
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar

import carb
import omni.physics.tensors.impl.api as physx
import warp as wp
from omni.isaac.core.prims import XFormPrimView
from pxr import UsdGeom, UsdPhysics, PhysxSchema

import omni.isaac.lab.sim as sim_utils
import omni.isaac.lab.utils.string as string_utils
from omni.isaac.lab.markers import VisualizationMarkers
from omni.isaac.lab.terrains.trimesh.utils import make_plane
from omni.isaac.lab.utils.math import convert_quat, quat_apply, quat_apply_yaw, quat_from_matrix
from omni.isaac.lab.utils.warp import convert_to_warp_mesh, raycast_mesh

from omni.isaac.lab.sensors import SensorBase
from .skin_data import SkinData
from isaac_skin.utils import load_skin_xml, quat_from_np_matrix

if TYPE_CHECKING:
    from .skin_cfg import SkinCfg


class Skin(SensorBase):
    cfg: SkinCfg
    """The configuration parameters."""

    meshes: ClassVar[dict[str, wp.Mesh]] = {}
    """The warp meshes available for raycasting.

    The keys correspond to the prim path for the meshes, and values are the corresponding warp Mesh objects.

    Note:
           We store a global dictionary of all warp meshes to prevent re-loading the mesh for different ray-cast sensor instances.
    """

    transformed_meshes: ClassVar[dict[str, wp.Mesh]] = {}
    """The container for transformed warp meshes available for raycasting."""

    def __init__(self, cfg: SkinCfg):
        super().__init__(cfg)
        self._data = SkinData()

        # read_config_file
        base_prim_path, root_pos, root_rot_matrix, cells = load_skin_xml(self.cfg.config_file_path)

        base_link_name = base_prim_path.split("/")[-1]

        cell_path = self.cfg.attached_mesh_prim_path + "/" + base_link_name + "/cell"

        cell_path = cell_path.format(ENV_REGEX_NS="/World/envs/env_.*")

        # spawn the asset
        for cell in cells:
            cell_id = cell["id"]
            cell_translation = tuple((root_pos + cell["pos"]).flatten())
            # cell_orientation = tuple(quat_from_np_matrix(root_rot_matrix * cell["rot"]).flatten())

            sim_utils.spawn_cylinder(
                prim_path=cell_path + f"_{cell_id}",
                cfg=sim_utils.CylinderCfg(
                    radius=0.01,
                    height=0.001,
                    collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                    physics_material=sim_utils.RigidBodyMaterialCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.5)),
                ),
                translation=cell_translation,
                orientation=(1, 0, 0, 0),
            )

        # set the joint

    """
    Properties
    """

    @property
    def data(self) -> SkinData:
        # return the data
        return self._data

    """
    Operations.
    """

    def reset(self, env_ids: Sequence[int] | None = None):
        # reset the timers and counters
        super().reset(env_ids)
        # resolve None
        if env_ids is None:
            env_ids = slice(None)

    """
    Implementation.
    """

    def _initialize_impl(self):
        super()._initialize_impl()

        # create simulation view
        self._physics_sim_view = physx.create_simulation_view(self._backend)
        self._physics_sim_view.set_subspace_roots("/")
        # check if the prim at path is an articulated or rigid prim
        # we do this since for physics-based view classes we can access their data directly
        # otherwise we need to use the xform view class which is slower
        found_supported_prim_class = False
        prim = sim_utils.find_first_matching_prim(self.cfg.prim_path)
        if prim is None:
            raise RuntimeError(f"Failed to find a prim at path expression: {self.cfg.prim_path}")
        # create view based on the type of prim
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            self._view = self._physics_sim_view.create_articulation_view(self.cfg.prim_path.replace(".*", "*"))
            found_supported_prim_class = True
        elif prim.HasAPI(UsdPhysics.RigidBodyAPI):
            self._view = self._physics_sim_view.create_rigid_body_view(self.cfg.prim_path.replace(".*", "*"))
            found_supported_prim_class = True
        else:
            self._view = XFormPrimView(self.cfg.prim_path, reset_xform_properties=False)
            found_supported_prim_class = True
            carb.log_warn(f"The prim at path {prim.GetPath().pathString} is not a physics prim! Using XFormPrimView.")
        # check if prim view class is found
        if not found_supported_prim_class:
            raise RuntimeError(f"Failed to find a valid prim view class for the prim paths: {self.cfg.prim_path}")

    def _initialize_rays_impl(self):
        # compute ray stars and directions
        self.ray_starts, self.ray_directions = self.cfg.pattern_cfg.func(self.cfg.pattern_cfg, self._device)
        self.num_rays = len(self.ray_directions)
        # apply offset transformation to the rays
        offset_pos = torch.tensor(list(self.cfg.offset.pos), device=self._device)
        offset_quat = torch.tensor(list(self.cfg.offset.rot), device=self._device)
        self.ray_directions = quat_apply(offset_quat.repeat(len(self.ray_directions), 1), self.ray_directions)
        self.ray_starts += offset_pos
        # repeat the rays for each sensor
        self.ray_starts = self.ray_starts.repeat(self._view.count, 1, 1)
        self.ray_directions = self.ray_directions.repeat(self._view.count, 1, 1)
        # prepare drift
        self.drift = torch.zeros(self._view.count, 3, device=self.device)
        # fill the data buffer
        self._data.pos_w = torch.zeros(self._view.count, 3, device=self._device)
        self._data.quat_w = torch.zeros(self._view.count, 4, device=self._device)
        self._data.ray_hits_w = torch.zeros(self._view.count, self.num_rays, 3, device=self._device)

    def _update_buffers_impl(self, env_ids: Sequence[int]):
        pass

    def _set_debug_vis_impl(self, debug_vis: bool):
        pass

    def _debug_vis_callback(self, event):
        pass

    def _invalidate_initialize_callback(self, event):
        # call parent
        super()._invalidate_initialize_callback(event)
        # set all existing views to None to invalidate them
        self._physics_sim_view = None
        self._view = None
