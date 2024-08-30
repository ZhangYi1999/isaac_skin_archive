from __future__ import annotations

import numpy as np
import re
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar

import carb
import omni.physics.tensors.impl.api as physx
import warp as wp

import omni

from omni.isaac.core.prims import XFormPrimView, GeometryPrimView, RigidContactView
from omni.isaac.core.utils.stage import get_current_stage
import omni.isaac.core.utils.prims as prim_utils
from omni.isaac.core.utils.transformations import pose_from_tf_matrix, tf_matrices_from_poses

from pxr import Gf, Sdf, UsdGeom, UsdPhysics, PhysxSchema
from omni.isaac.cloner import Cloner
import omni.isaac.lab.sim as sim_utils
import omni.isaac.lab.utils.string as string_utils
from omni.isaac.lab.markers import VisualizationMarkers
from omni.isaac.lab.terrains.trimesh.utils import make_plane
from omni.isaac.lab.utils.math import convert_quat, quat_apply, quat_apply_yaw, quat_from_matrix
from omni.isaac.lab.utils.warp import convert_to_warp_mesh

from omni.isaac.lab.sensors import SensorBase
from .skin_data import SkinData
from isaac_skin.utils import load_skin_xml, transform_mesh, raycast_mesh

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

        self.ray_starts_list = []
        self.ray_directions_list = []
        self.cell_rotation_matrix = []

        sim = sim_utils.SimulationContext.instance()
        self._sim_physics_dt = sim.get_physics_dt()

        # create skin for env 0
        env_zero_prim_path = self.get_all_env_prim_path(self.cfg.prim_path)[0]
        self.cfg.spawn.func(env_zero_prim_path, self.cfg.spawn)

    def get_all_env_prim_path(self, regex_path):
        root_path, asset_path = regex_path.rsplit("/", 1)
        is_regex_expression = re.match(r"^[a-zA-Z0-9/_]+$", root_path) is None

        # resolve matching prims for source prim path expression
        if is_regex_expression and root_path != "":
            source_prim_paths = sim_utils.find_matching_prim_paths(root_path)
            # if no matching prims are found, raise an error
            if len(source_prim_paths) == 0:
                raise RuntimeError(
                    f"Unable to find source prim path: '{root_path}'. Please create the prim before spawning."
                )
        else:
            source_prim_paths = [root_path]

        return [f"{source_prim_path}/{asset_path}" for source_prim_path in source_prim_paths]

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

        all_prim_paths = self.get_all_env_prim_path(self.cfg.prim_path)

        regex_mesh_paths = []

        for template_mesh_path in self.cfg.mesh_prim_paths:
            regex_mesh_paths.append(template_mesh_path.format(ENV_REGEX_NS="/World/envs/env.*"))

        all_mesh_paths = self.get_all_env_prim_path(regex_mesh_paths[0])

        self._view = XFormPrimView(all_prim_paths, reset_xform_properties=False)

        for mesh_path in all_mesh_paths:
            mesh_prim = prim_utils.get_prim_at_path(mesh_path)
            if mesh_prim.HasAPI(PhysxSchema.PhysxContactReportAPI):
                cr_api = PhysxSchema.PhysxContactReportAPI(mesh_prim)
            else:
                cr_api = PhysxSchema.PhysxContactReportAPI.Apply(mesh_prim)

            cr_api.CreateThresholdAttr().Set(0)

        # TODO: there is a bug when applying filter
        # [Warning] [omni.physx.tensors.plugin] GPU contact info for collider '/World/envs/env_0/Robot/l_upper_arm_link/skin/geometry/cell_150' is not supported
        # [Warning] [omni.physx.tensors.plugin] GPU contact filter for collider '/World/envs/env_0/Block' is not supported

        # self._cell_contact_view = self._physics_sim_view.create_rigid_contact_view(
        #     [prim_path + "/geometry/cell*" for prim_path in all_prim_paths],
        #     filter_patterns=[[mesh_path.replace(".*", "*")] for mesh_path in all_mesh_paths],
        #     max_contact_data_count=4,
        # )

        # create a rigid prim view for all mesh cells
        # self._cell_contact_view = self._physics_sim_view.create_rigid_contact_view(
        #     [prim_path + "/geometry/cell*" for prim_path in all_prim_paths]
        # )

        self._num_cells = len(sim_utils.find_matching_prim_paths(all_prim_paths[0] + "/geometry/cell.*"))

        # self._cell_geom_view = GeometryPrimView(
        #     prim_paths_expr=all_prim_paths[0] + "/geometry/cell.*",
        #     name="test",
        #     collisions=[True] * self._num_cells,
        #     contact_filter_prim_paths_expr=["/World/env/env_0/Block"],
        #     track_contact_forces=True,
        #     prepare_contact_sensors=True,
        #     disable_stablization=False,
        #     max_contact_count=100,
        # )

        # self._cell_geom_view._contact_view.initialize()

        # self._cell_contact_view = RigidContactView(
        #     prim_paths_expr=all_prim_paths[0] + "/geometry/cell.*",
        #     filter_paths_expr=["/World/env/env_0/Block"],
        #     name="_contact",
        #     prepare_contact_sensors=True,
        #     disable_stablization=False,
        #     max_contact_count=4,
        # )

        # self._cell_contact_view.initialize()

        # load the meshes by parsing the stage
        # self._initialize_warp_meshes()
        # initialize the ray start and directions
        # self._initialize_rays_impl()

    def _initialize_warp_meshes(self):
        if len(self.cfg.mesh_prim_paths) != 1:
            raise NotImplementedError(
                f"SkinRayCaster currently only supports one mesh prim in each environment. Received: {len(self.cfg.mesh_prim_paths)}"
            )

        mesh_regex = self.cfg.mesh_prim_paths[0].format(ENV_REGEX_NS="/World/envs/env_.*")
        self.cfg.mesh_prim_paths[0] = self.cfg.mesh_prim_paths[0].format(ENV_REGEX_NS="/World/envs/env_{ENV_ID}")

        self._meshview = XFormPrimView(mesh_regex, reset_xform_properties=False)

        meshes = sim_utils.find_matching_prim_paths(mesh_regex)

        # read prims to ray-cast
        for mesh_prim_path in meshes:
            # check if mesh already casted into warp mesh
            if mesh_prim_path in Skin.meshes:
                continue

            # check if the prim is a plane - handle PhysX plane as a special case
            # if a plane exists then we need to create an infinite mesh that is a plane
            mesh_prim = sim_utils.get_first_matching_child_prim(
                mesh_prim_path, lambda prim: prim.GetTypeName() == "Plane"
            )
            # if we did not find a plane then we need to read the mesh
            if mesh_prim is None:
                # obtain the mesh prim
                mesh_prim = sim_utils.get_first_matching_child_prim(
                    mesh_prim_path, lambda prim: prim.GetTypeName() == "Mesh"
                )
                # check if valid
                if mesh_prim is None or not mesh_prim.IsValid():
                    raise RuntimeError(f"Invalid mesh prim path: {mesh_prim_path}")
                # cast into UsdGeomMesh
                mesh_prim = UsdGeom.Mesh(mesh_prim)
                # read the vertices and faces
                points = np.asarray(mesh_prim.GetPointsAttr().Get())
                indices = np.asarray(mesh_prim.GetFaceVertexIndicesAttr().Get())
                wp_mesh = convert_to_warp_mesh(points, indices, device=self.device)
                # print info
                carb.log_info(
                    f"Read mesh prim: {mesh_prim.GetPath()} with {len(points)} vertices and {len(indices)} faces."
                )
            else:
                mesh = make_plane(size=(2e6, 2e6), height=0.0, center_zero=True)
                wp_mesh = convert_to_warp_mesh(mesh.vertices, mesh.faces, device=self.device)
                # print info
                carb.log_info(f"Created infinite plane mesh prim: {mesh_prim.GetPath()}.")
            # add the warp mesh to the list
            Skin.meshes[mesh_prim_path] = wp_mesh

        # throw an error if no meshes are found
        if all([mesh_prim_path not in Skin.meshes for mesh_prim_path in meshes]):
            raise RuntimeError(f"No meshes found for ray-casting! Please check the mesh prim paths: {mesh_regex}")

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
        """Fills the buffers of the sensor data."""

        # if not hasattr(self, "_cell_contact_view"):

        #     all_prim_paths = self.get_all_env_prim_path(self.cfg.prim_path)

        # net_force = self._cell_contact_view.get_net_contact_forces(dt=self._sim_physics_dt)
        # self._data.net_forces_w = net_force

        pass

    def _set_debug_vis_impl(self, debug_vis: bool):
        # set visibility of markers
        # note: parent only deals with callbacks. not their visibility
        pass

    def _debug_vis_callback(self, event):
        # show ray hit positions
        pass

    def _invalidate_initialize_callback(self, event):
        # call parent
        super()._invalidate_initialize_callback(event)
        # set all existing views to None to invalidate them
        self._physics_sim_view = None
        self._view = None
