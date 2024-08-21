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

        regex_prim_path = self.cfg.prim_path.format(ENV_REGEX_NS="/World/envs/env_.*")

        root_path, asset_path = regex_prim_path.rsplit("/", 1)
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

        prim_paths = [f"{source_prim_path}/{asset_path}" for source_prim_path in source_prim_paths]

        prototype_path = prim_paths[0]

        if not prim_utils.is_prim_path_valid(prototype_path):
            prim_utils.create_prim(
                prototype_path,
                prim_type="Xform",
                translation=[0, 0, 0],
                orientation=[1, 0, 0, 0],
            )
        else:
            raise ValueError(f"A prim already exists at path: '{prototype_path}'.")

        if len(prim_paths) > 1:
            cloner = Cloner()
            # clone the prim
            cloner.clone(prim_paths[0], prim_paths[1:], replicate_physics=False, copy_from_source=True)

        # read_config_file
        base_link_prim_path, root_pos, root_quat, cells = load_skin_xml(self.cfg.config_file_path)

        base_link_name = base_link_prim_path.split("/")[-1]

        self.attached_mesh_prim_path = (
            self.cfg.attached_robot_path.format(ENV_REGEX_NS="/World/envs/env_.*") + "/" + base_link_name
        )

        root_tf = tf_matrices_from_poses(root_pos, root_quat.reshape(1, -1))

        for prim_path in prim_paths:
            cell_base_path = prim_path + "/cell"
            robot_path, _ = prim_path.rsplit("/", 1)
            attached_link_path = robot_path + "/" + base_link_name
            # spawn the asset
            for cell in cells:
                cell_id = cell["id"]

                cell_path = cell_base_path + f"_{cell_id}"

                cell_tf = tf_matrices_from_poses(cell["pos"], cell["quat"].reshape(1, -1))

                cell_real_tf = root_tf @ cell_tf

                cell_translation = cell_real_tf[0, 0:3, 3].cpu().numpy()

                self.ray_starts_list.append(cell_translation.tolist())

                t = tuple(cell_translation)

                cell_rotation_matrix = cell_real_tf[0, 0:3, 0:3]

                self.ray_directions_list.append(
                    (cell_rotation_matrix @ torch.tensor([0, 0, 1], dtype=cell_rotation_matrix.dtype, device="cuda:0"))
                    .cpu()
                    .numpy()
                    .tolist()
                )

                q = tuple(quat_from_matrix(cell_rotation_matrix).cpu().numpy())

                sim_utils.spawn_cylinder(
                    prim_path=cell_path,
                    cfg=sim_utils.CylinderCfg(
                        radius=0.01,
                        height=0.001,
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=False),
                        mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
                        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                        physics_material=sim_utils.RigidBodyMaterialCfg(),
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 1.0, 0.1)),
                    ),
                    translation=(0, 0, 0),
                    orientation=(1, 0, 0, 0),
                )

                # add joint
                articulatedJointName = cell_path + "/fixedJoint"
                component = UsdPhysics.FixedJoint.Define(get_current_stage(), articulatedJointName)

                component.CreateBody0Rel().SetTargets([Sdf.Path(attached_link_path)])
                component.CreateLocalPos0Attr().Set(Gf.Vec3f(float(t[0]), float(t[1]), float(t[2])))
                component.CreateLocalRot0Attr().Set(Gf.Quatf(float(q[0]), float(q[1]), float(q[2]), float(q[3])))

                component.CreateBody1Rel().SetTargets([Sdf.Path(cell_path)])
                component.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
                component.CreateLocalRot1Attr().Set(Gf.Quatf(1.0))

                # component.CreateBreakForceAttr().Set(sys.float_info.max)
                # component.CreateBreakTorqueAttr().Set(sys.float_info.max)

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
        prim = sim_utils.find_first_matching_prim(self.attached_mesh_prim_path)
        if prim is None:
            raise RuntimeError(f"Failed to find a prim at path expression: {self.attached_mesh_prim_path}")
        # create view based on the type of prim
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            self._view = self._physics_sim_view.create_articulation_view(
                self.attached_mesh_prim_path.replace(".*", "*")
            )
            found_supported_prim_class = True
        elif prim.HasAPI(UsdPhysics.RigidBodyAPI):
            self._view = self._physics_sim_view.create_rigid_body_view(self.attached_mesh_prim_path.replace(".*", "*"))
            found_supported_prim_class = True
        else:
            self._view = XFormPrimView(self.attached_mesh_prim_path, reset_xform_properties=False)
            found_supported_prim_class = True
            carb.log_warn(f"The prim at path {prim.GetPath().pathString} is not a physics prim! Using XFormPrimView.")
        # check if prim view class is found
        if not found_supported_prim_class:
            raise RuntimeError(
                f"Failed to find a valid prim view class for the prim paths: {self.attached_mesh_prim_path}"
            )

        # load the meshes by parsing the stage
        self._initialize_warp_meshes()
        # initialize the ray start and directions
        self._initialize_rays_impl()

    def _initialize_rays_impl(self):

        self.ray_starts = torch.tensor(self.ray_starts_list, device=self._device)
        self.ray_directions = torch.tensor(self.ray_directions_list, device=self._device)
        # compute ray stars and directions
        self.num_rays = len(self.ray_directions)
        # repeat the rays for each sensor
        self.ray_starts = self.ray_starts.repeat(self._view.count, 1, 1)
        self.ray_directions = self.ray_directions.repeat(self._view.count, 1, 1)
        # prepare drift
        self.drift = torch.zeros(self._view.count, 3, device=self.device)
        # fill the data buffer
        self._data.pos_w = torch.zeros(self._view.count, 3, device=self._device)
        self._data.quat_w = torch.zeros(self._view.count, 4, device=self._device)
        self._data.ray_hits_w = torch.zeros(self._view.count, self.num_rays, 3, device=self._device)
        self._data.proximity = torch.zeros(self.num_rays, 1, device=self._device)
        self._data.net_forces_w = torch.zeros(self.num_rays, 3, device=self._device)

    def _initialize_warp_meshes(self):
        # check number of mesh prims provided

        if len(self.cfg.target_mesh_prim_paths) != 1:
            raise NotImplementedError(
                f"SkinRayCaster currently only supports one mesh prim in each environment. Received: {len(self.cfg.target_mesh_prim_paths)}"
            )

        mesh_regex = self.cfg.target_mesh_prim_paths[0].format(ENV_REGEX_NS="/World/envs/env_.*")
        self.cfg.target_mesh_prim_paths[0] = self.cfg.target_mesh_prim_paths[0].format(
            ENV_REGEX_NS="/World/envs/env_{ENV_ID}"
        )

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

    def _update_buffers_impl(self, env_ids: Sequence[int]):
        """Fills the buffers of the sensor data."""
        # obtain the poses of the sensors
        if isinstance(self._view, XFormPrimView):
            pos_w, quat_w = self._view.get_world_poses(env_ids)
        elif isinstance(self._view, physx.ArticulationView):
            pos_w, quat_w = self._view.get_root_transforms()[env_ids].split([3, 4], dim=-1)
            quat_w = convert_quat(quat_w, to="wxyz")
        elif isinstance(self._view, physx.RigidBodyView):
            pos_w, quat_w = self._view.get_transforms()[env_ids].split([3, 4], dim=-1)
            quat_w = convert_quat(quat_w, to="wxyz")
        else:
            raise RuntimeError(f"Unsupported view type: {type(self._view)}")
        # note: we clone here because we are read-only operations
        pos_w = pos_w.clone()
        quat_w = quat_w.clone()
        # apply drift
        pos_w += self.drift[env_ids]
        # store the poses
        self._data.pos_w[env_ids] = pos_w
        self._data.quat_w[env_ids] = quat_w

        # ray cast based on the sensor poses

        # full orientation is considered
        ray_starts_w = quat_apply(quat_w.repeat(1, self.num_rays), self.ray_starts[env_ids])
        ray_starts_w += pos_w.unsqueeze(1)
        ray_directions_w = quat_apply(quat_w.repeat(1, self.num_rays), self.ray_directions[env_ids])
        # ray cast and store the hits
        # TODO: Make this work for multiple meshes?

        mesh_ids = []

        for env_id in env_ids:
            mesh_path = self.cfg.target_mesh_prim_paths[0].format(ENV_ID=env_id)
            mesh = Skin.meshes[mesh_path]

            x_form = self._meshview.get_world_poses([env_id.item()])
            new_mesh = transform_mesh(mesh, x_form)

            Skin.transformed_meshes[mesh_path] = new_mesh
            mesh_ids.append(new_mesh.id)
            # print(new_mesh.points)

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

    def _set_debug_vis_impl(self, debug_vis: bool):
        # set visibility of markers
        # note: parent only deals with callbacks. not their visibility
        if debug_vis:
            if not hasattr(self, "ray_visualizer"):
                self.ray_visualizer = VisualizationMarkers(self.cfg.visualizer_cfg)
            # set their visibility to true
            self.ray_visualizer.set_visibility(True)
        else:
            if hasattr(self, "ray_visualizer"):
                self.ray_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # show ray hit positions
        env_ids = torch.tensor([0], device=self._device)
        if isinstance(self._view, XFormPrimView):
            pos_w, quat_w = self._view.get_world_poses(env_ids)
        elif isinstance(self._view, physx.ArticulationView):
            pos_w, quat_w = self._view.get_root_transforms()[env_ids].split([3, 4], dim=-1)
            quat_w = convert_quat(quat_w, to="wxyz")
        elif isinstance(self._view, physx.RigidBodyView):
            pos_w, quat_w = self._view.get_transforms()[env_ids].split([3, 4], dim=-1)
            quat_w = convert_quat(quat_w, to="wxyz")
        else:
            raise RuntimeError(f"Unsupported view type: {type(self._view)}")

        # note: we clone here because we are read-only operations
        pos_w = pos_w.clone()
        quat_w = quat_w.clone()
        pos_w += self.drift[env_ids]
        ray_starts_w = quat_apply(
            quat_w.repeat(1, self.num_rays),
            self.ray_starts[env_ids] + self.ray_directions[env_ids] * self.cfg.max_distance,
        )
        ray_starts_w += pos_w.unsqueeze(1)
        visualizer_pos = ray_starts_w.view(-1, 3)

        self.ray_visualizer.visualize(visualizer_pos)
        # self.ray_visualizer.visualize(self._data.ray_hits_w.view(-1, 3))

    def _invalidate_initialize_callback(self, event):
        # call parent
        super()._invalidate_initialize_callback(event)
        # set all existing views to None to invalidate them
        self._physics_sim_view = None
        self._view = None
