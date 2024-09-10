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
from omni.isaac.lab.utils.math import (
    convert_quat,
    quat_apply,
    quat_apply_yaw,
    quat_from_matrix,
    quat_inv,
    quat_mul,
    quat_from_euler_xyz,
    transform_points,
    combine_frame_transforms,
)
from omni.isaac.lab.utils.warp import convert_to_warp_mesh

from omni.isaac.lab.sensors import SensorBase
from .skin_data import SkinData
from isaac_skin.utils import (
    load_skin_xml,
    transform_mesh,
    raycast_mesh,
    get_cell_index,
    transform_contact_points,
    transform_meshes,
)

if TYPE_CHECKING:
    from .skin_cfg import SkinCfg


class Skin(SensorBase):
    cfg: SkinCfg
    """The configuration parameters."""

    points_tensor: ClassVar[torch.tensor] = None

    new_meshes_list: ClassVar[list[wp.Mesh]] = []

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

        self.proximity_enable = True

        self.contact_enable = True

        self.run_once = True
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

        self.attached_prim_regex_path = root_path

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
        # torch.set_printoptions(sci_mode=False, precision=4)
        super()._initialize_impl()

        self.root_translation, self.root_orientation, self.cells = self.cfg.spawn.pattern.func(self.cfg.spawn.pattern)

        self.cell_translations = torch.tensor(
            self.cells["translations"], dtype=torch.float32, device=self._device
        ).contiguous()

        self.cell_orientations = torch.tensor(
            self.cells["orientations"], dtype=torch.float32, device=self._device
        ).contiguous()

        self.num_cells = len(self.cells["ids"])

        self.grid_radius = 1.5 * self.cfg.spawn.radius

        # TODO: How to cal dim from cell_translations
        cell_min = self.cell_translations.min(dim=0).values

        self.grid_offset = cell_min - 2 * self.grid_radius

        # self.grid = wp.HashGrid(
        #     dim_x=int(cell_range[0] / self.grid_radius) * 2,
        #     dim_y=int(cell_range[1] / self.grid_radius) * 2,
        #     dim_z=int(cell_range[2] / self.grid_radius) * 2,
        #     device=self._device,
        # )

        # if self.cfg.spawn.pattern.mode = "cylinder":

        self.grid = wp.HashGrid(
            dim_x=100,
            dim_y=100,
            dim_z=100,
            device=self._device,
        )

        pattern = self.cell_translations - self.grid_offset

        self.grid.build(
            wp.from_torch(pattern, dtype=wp.vec3),
            radius=self.grid_radius,
        )

        # create simulation view
        self._physics_sim_view = physx.create_simulation_view(self._backend)
        self._physics_sim_view.set_subspace_roots("/")

        self._prim_view = XFormPrimView(prim_paths_expr=self.cfg.prim_path, reset_xform_properties=False)

        self._cell_view = GeometryPrimView(
            prim_paths_expr=self.cfg.prim_path + "/geometry/cell.*", reset_xform_properties=False
        )

        self._initialize_warp_meshes()

        self._contact_view = self._physics_sim_view.create_rigid_contact_view(
            pattern=self.attached_prim_regex_path.replace(".*", "*"),
            filter_patterns=[mesh_regex.replace(".*", "*") for mesh_regex in self._target_mesh_regex_list],
            max_contact_data_count=self.num_cells * self.num_instances * 4,
        )

        self._initialize_rays_impl()

        self._initialize_data_buffer()

    def _initialize_warp_meshes(self):

        self._target_mesh_regex_list = []

        for i in range(len(self.cfg.mesh_prim_paths)):
            self._target_mesh_regex_list.append(self.cfg.mesh_prim_paths[i].format(ENV_REGEX_NS="/World/envs/env_.*"))
            self.cfg.mesh_prim_paths[i] = self.cfg.mesh_prim_paths[i].format(ENV_REGEX_NS="/World/envs/env_{ENV_ID}")

        mesh_regex = self._target_mesh_regex_list[0]

        self._target_mesh_view = XFormPrimView(mesh_regex, reset_xform_properties=False)

        meshes = sim_utils.find_matching_prim_paths(mesh_regex)

        points_list = []
        new_meshes_list = []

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
            for point in points.tolist():
                points_list.append(point)
            Skin.transformed_meshes[mesh_prim_path] = wp_mesh
            Skin.new_meshes_list.append(wp_mesh)

        Skin.points_tensor = torch.tensor(points_list, device=self._device)

        # throw an error if no meshes are found
        if all([mesh_prim_path not in Skin.meshes for mesh_prim_path in meshes]):
            raise RuntimeError(f"No meshes found for ray-casting! Please check the mesh prim paths: {mesh_regex}")

    def _initialize_rays_impl(self):

        # compute ray starts and directions
        self.ray_starts = self.cell_translations

        z_normal = torch.tensor([0, 0, 1], dtype=self.cell_orientations.dtype, device=self._device)

        z_normal_repeated = z_normal.repeat(self.num_cells, 1)

        self.ray_directions = transform_points(z_normal_repeated, self.cell_translations, self.cell_orientations)

        # repeat the rays for each sensor
        self.ray_starts = self.ray_starts.repeat(self.num_instances, 1, 1)
        self.ray_directions = self.ray_directions.repeat(self.num_instances, 1, 1)

    def _initialize_data_buffer(self):
        # fill the data buffer
        self._data.pos_w = torch.zeros(self.num_instances, 3, device=self._device)
        self._data.quat_w = torch.zeros(self.num_instances, 4, device=self._device)
        self._data.ray_hits_w = torch.zeros(self.num_instances, self.num_cells, 3, device=self._device)
        self._data.proximity = torch.zeros(self.num_instances, self.num_cells, device=self._device)
        self._data.net_forces_w = torch.zeros(self.num_instances, self.num_cells, 3, device=self._device)

        self._contact_list = torch.zeros((self.num_instances * self.num_cells,), device=self._device)

    def _update_buffers_impl(self, env_ids: Sequence[int]):
        """Fills the buffers of the sensor data."""

        if self.proximity_enable:

            # update ray caster
            pos_w, quat_w = self._prim_view.get_world_poses(env_ids)

            # note: we clone here because we are read-only operations
            pos_w = pos_w.clone()
            quat_w = quat_w.clone()

            # store the poses
            self._data.pos_w[env_ids] = pos_w
            self._data.quat_w[env_ids] = quat_w

            # ray cast based on the sensor poses

            # full orientation is considered
            ray_starts_w = quat_apply(quat_w.repeat(1, self.num_cells), self.ray_starts[env_ids])
            ray_starts_w += pos_w.unsqueeze(1)
            ray_directions_w = quat_apply(quat_w.repeat(1, self.num_cells), self.ray_directions[env_ids])
            # ray cast and store the hits
            # TODO: Make this work for multiple meshes?

            translations, orientations = self._target_mesh_view.get_world_poses(env_ids)

            mesh_ids = transform_meshes(Skin.points_tensor, translations, orientations, Skin.new_meshes_list)

            # mesh_ids = []

            # for env_id in env_ids:
            #     mesh_path = self.cfg.mesh_prim_paths[0].format(ENV_ID=env_id)
            #     mesh = Skin.meshes[mesh_path]

            #     x_form = self._target_mesh_view.get_world_poses([env_id.item()])
            #     new_mesh = transform_mesh(mesh, x_form)

            #     Skin.transformed_meshes[mesh_path] = new_mesh
            #     mesh_ids.append(new_mesh.id)

            ray_hits_w_output, ray_distance_output, ray_normal_output, ray_face_id_output = raycast_mesh(
                ray_starts_w,
                ray_directions_w,
                max_dist=self.cfg.max_distance,
                mesh_ids=mesh_ids,  # SkinRayCaster.meshes[self.cfg.mesh_prim_paths[0]],
                mesh_device="cuda:0",
                return_distance=True,
                return_normal=True,
                return_face_id=True,
            )
            self._data.ray_hits_w[env_ids] = ray_hits_w_output
            self._data.proximity[env_ids] = ray_distance_output

        # update contact

        # if pair_contacts_count[0] > 0:
        #     num_contacts = pair_contacts_count[0].item()
        #     if self.run_once:
        #         self.run_once = False
        #         print(f"num contacts all: {num_contacts * self.num_instances}")
        #         print(f"num contacts per env: {num_contacts}")

        if self.contact_enable:
            (forces, points, normals, distances, pair_contacts_count, pair_contacts_start_indices) = (
                self._contact_view.get_contact_data(dt=self._sim_physics_dt)
            )

            in_contact_env_ids = env_ids[pair_contacts_count.flatten()[env_ids] > 0]

            if in_contact_env_ids.size(dim=0) > 0:

                no_contact_env_ids = env_ids[pair_contacts_count.flatten()[env_ids] < 0]

                starts = pair_contacts_start_indices[in_contact_env_ids]

                counts = pair_contacts_count[in_contact_env_ids]

                indices = torch.arange(points.size(0)).unsqueeze(1).to("cuda:0")
                mask = (indices >= starts.unsqueeze(1)) & (indices < (starts + counts).unsqueeze(1))
                selected_indices = mask.nonzero(as_tuple=True)[1]

                env_contact_points = points[selected_indices]

                env_forces = forces[selected_indices]

                env_normals = normals[selected_indices]

                env_forces_vector = env_forces * env_normals

                num_contacts = env_contact_points.size(0)
                if self.run_once:
                    self.run_once = False
                    print(f"num contacts all: {num_contacts}")
                    print(f"num contacts per env: {int(num_contacts / self.num_instances)}")

                # world point convert to local point

                pos_w, quat_w = self._prim_view.get_world_poses()

                pos_w = pos_w[in_contact_env_ids].clone()
                quat_w = quat_w[in_contact_env_ids].clone()

                quat_w_inv = quat_inv(quat_w)
                pos_w_inv = -1 * quat_apply(quat_w_inv, pos_w)

                local_contact_points = transform_contact_points(env_contact_points, (pos_w_inv, quat_w_inv))

                local_contact_points_with_offset = local_contact_points - self.grid_offset

                cell_index = get_cell_index(
                    local_contact_points_with_offset,
                    self.cell_translations,
                    self.grid.id,
                    self.grid_radius * 2,
                    device="cuda:0",
                )

                cell_index_absolute = cell_index.clone()

                increments = torch.arange(len(starts), device="cuda:0").view(-1, 1) * (self.num_cells)
                mask = torch.arange(cell_index_absolute.size(0), device="cuda:0").view(1, -1) >= starts
                mask &= torch.arange(cell_index_absolute.size(0), device="cuda:0").view(1, -1) < (starts + counts)

                cell_index_absolute += (mask * increments).sum(dim=0)

                cell_forces_flattern_vector = torch.zeros(
                    (len(in_contact_env_ids) * self.num_cells, 3), device="cuda:0"
                )

                cell_forces_flattern_vector.index_add_(0, cell_index_absolute, env_forces_vector)

                cell_forces_vector = cell_forces_flattern_vector.view(len(in_contact_env_ids), self.num_cells, 3)

                self._data.net_forces_w[in_contact_env_ids] = cell_forces_vector

                self._data.net_forces_w[no_contact_env_ids] = torch.zeros(
                    (len(no_contact_env_ids), self.num_cells, 3),
                    dtype=self._data.net_forces_w.dtype,
                    device=self._device,
                )

            else:

                self._data.net_forces_w[env_ids] = torch.zeros(
                    (len(env_ids), self.num_cells, 3), dtype=self._data.net_forces_w.dtype, device=self._device
                )

    def _set_debug_vis_impl(self, debug_vis: bool):
        # set visibility of markers
        # note: parent only deals with callbacks. not their visibility
        if debug_vis:
            if not hasattr(self, "ray_visualizer"):
                self.ray_visualizer = VisualizationMarkers(self.cfg.ray_visualizer_cfg)
            # set their visibility to true
            self.ray_visualizer.set_visibility(True)

            if not hasattr(self, "contact_visualizer"):
                self.contact_visualizer = VisualizationMarkers(self.cfg.contact_visualizer_cfg)
            # set their visibility to true
            self.contact_visualizer.set_visibility(True)

        else:
            if hasattr(self, "ray_visualizer"):
                self.ray_visualizer.set_visibility(False)

            if hasattr(self, "contact_visualizer"):
                self.contact_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # show ray hit positions
        env_ids = torch.tensor([0], device=self._device)

        pos_w, quat_w = self._prim_view.get_world_poses(env_ids)

        ray_starts_w = transform_points(self.ray_starts[env_ids], pos_w, quat_w)

        # note: we clone here because we are read-only operations
        # pos_w = pos_w.clone()
        # quat_w = quat_w.clone()
        # ray_starts_w = quat_apply(quat_w.repeat(1, self.num_cells), self.ray_starts[env_ids])
        # ray_starts_w += pos_w.unsqueeze(1)

        cell_pos_w, cell_orient_w = self._cell_view.get_world_poses()

        ray_beams_pos_w, ray_beams_quat_w = combine_frame_transforms(
            cell_pos_w,  # type: ignore
            cell_orient_w,  # type: ignore
            torch.tensor([0.0, 0.0, self.cfg.max_distance / 2], device=self._device).repeat(self.num_cells, 1),
            torch.tensor([1.0, 0.0, 0.0, 0.0], device=self._device).repeat(self.num_cells, 1),
        )

        # ray_marker_indices = torch.isfinite(self.data.proximity).int().view(-1)

        self.ray_visualizer.visualize(ray_beams_pos_w.view(-1, 3), ray_beams_quat_w.view(-1, 4))

        cell_pos_w += torch.tensor([0.0, 0.0, 0.001], device=self._device)

        # [ -0.4480736, 0.8939967, 0, 0, ]

        # flip_quat = quat_from_euler_xyz(
        #     torch.tensor([torch.deg2rad(torch.tensor(180))]), torch.tensor([0]), torch.tensor([0])
        # )

        # flip_quat = flip_quat.repeat(self.num_cells * self.num_instances, 1).to(self._device)

        # cell_orient_w = quat_mul(q1=cell_orient_w, q2=flip_quat)

        # self.contact_visualizer.visualize(self.points)

    def _invalidate_initialize_callback(self, event):
        # call parent
        super()._invalidate_initialize_callback(event)
        # set all existing views to None to invalidate them
        self._physics_sim_view = None
        self._view = None
