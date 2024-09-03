# Copyright (c) 2022-2023, NVIDIA CORPORATION. All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto. Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
#

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

import argparse
import sys

import trimesh
import trimesh.transformations

import carb
import numpy as np
import torch
from omni.isaac.cloner import Cloner, GridCloner
from omni.isaac.core.utils.stage import get_current_stage
from omni.isaac.core import World
from omni.isaac.core.utils.viewports import set_camera_view
from omni.isaac.core.prims import XFormPrim, GeometryPrimView, RigidPrimView
import omni.isaac.core.utils.stage as stage_utils
import omni.isaac.core.utils.prims as prim_utils
from omni.isaac.lab.utils.math import convert_quat, quat_apply, quat_inv
from omni.isaac.core.utils.prims import get_prim_at_path
from pxr import UsdGeom, UsdPhysics, UsdLux, Sdf, PhysxSchema, PhysicsSchemaTools, Gf

from omni.isaac.lab.sim.utils import safe_set_attribute_on_usd_schema

from isaac_skin.sim.spawners.meshes import create_trimesh_hexagonal_prism

import omni

import warp as wp


def get_cell_index(
    contact_positions: torch.Tensor,
    cell_centroids: torch.Tensor,
    grid_id: wp.int32,
    search_radius: float,
    device: str,
):

    num_contacts = contact_positions.size(dim=0)
    num_centroids = cell_centroids.size(dim=0)

    contact_positions_wp = wp.from_torch(contact_positions, dtype=wp.vec3)
    cell_centroids_wp = wp.from_torch(cell_centroids, dtype=wp.vec3)

    cell_index = torch.ones((num_contacts,), dtype=torch.int32, device=device).contiguous() * (-1)
    cell_index_wp = wp.from_torch(cell_index, dtype=wp.int32)

    distance = torch.ones((num_contacts * num_centroids), dtype=torch.float32, device=device).contiguous() * torch.inf
    distance_wp = wp.from_torch(distance, dtype=wp.float32)

    wp.launch(
        kernel=find_minimum_distance_index,
        dim=num_contacts,
        inputs=[contact_positions_wp, cell_centroids_wp, num_centroids, grid_id, search_radius, distance_wp],
        device=device,
    )

    distance_matrix = distance.contiguous().view(num_contacts, num_centroids)

    _, cell_indexs = distance_matrix.min(dim=1)

    return cell_indexs


@wp.kernel
def find_minimum_distance_index(
    contact_points: wp.array(dtype=wp.vec3),
    cell_centroids: wp.array(dtype=wp.vec3),
    num_centroids: wp.int32,
    grid: wp.uint64,
    radius: wp.float32,
    dist_wp: wp.array(dtype=wp.float32),
):
    tid = wp.tid()

    contact_point = contact_points[tid]

    current_distance = dist_wp[tid]

    # Query neighbors within the given radius
    neighbors = wp.hash_grid_query(grid, contact_point, radius)

    for index in neighbors:
        cell_centroid = cell_centroids[index]

        dist_wp[index + tid * num_centroids] = wp.length(contact_point - cell_centroid)


def create_world():
    my_world = World(stage_units_in_meters=1.0, backend="torch", device="cuda:0")
    my_world.scene.add_default_ground_plane(z_position=-0.05)

    sphereLight = UsdLux.SphereLight.Define(get_current_stage(), Sdf.Path("/World/SphereLight"))
    sphereLight.CreateRadiusAttr(2)
    sphereLight.CreateIntensityAttr(100000)
    XFormPrim(str(sphereLight.GetPath().pathString)).set_world_pose([6.5, 0, 12])

    return my_world


def create_mesh_geom_prim(base_env_path, num_cell: int, num_row: int, num_col: int):

    prim = prim_utils.create_prim(
        base_env_path + "/Geom", prim_type="Xform", translation=[0.0, 0.0, 0.0], orientation=[1.0, 0.0, 0.0, 0.0]
    )

    UsdPhysics.RigidBodyAPI.Apply(prim)
    physx_rigid_body_api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)

    # joint = UsdPhysics.FixedJoint.Define(get_current_stage(), base_env_path + "/fixedJoint")
    # joint.CreateBody0Rel().SetTargets([Sdf.Path(base_env_path + "/Geom")])
    # joint.CreateBody1Rel().SetTargets([Sdf.Path("/World/defaultGroundPlane/GroundPlane")])

    mesh = create_trimesh_hexagonal_prism(radius=0.015, height=0.001)

    for i in range(num_cell):
        prim_utils.create_prim(
            base_env_path + f"/Geom/geometry/cell_{i}",
            prim_type="Mesh",
            translation=[0.0, 0.0, 0.0],
            orientation=[1.0, 0.0, 0.0, 0.0],
            attributes={
                "points": mesh.vertices,
                "faceVertexIndices": mesh.faces.flatten(),
                "faceVertexCounts": np.asarray([3] * len(mesh.faces)),
                "subdivisionScheme": "bilinear",
            },
        )

    translations = []
    radius = 0.016

    for row in range(num_row):
        for col in range(num_col):
            x = col * radius * 1.5 * 1.1
            if col % 2 == 0:
                y = row * radius * np.sqrt(3) * 1.1
            else:
                y = (row + 0.5) * radius * np.sqrt(3) * 1.1
            translations.append([x, y, 0.0])

    GeometryPrimView(
        prim_paths_expr=base_env_path + "/Geom/geometry/cell.*",
        translations=torch.tensor(translations, device="cuda:0"),
        collisions=torch.tensor([True] * num_cell, device="cuda:0"),
    )

    return translations


def create_target_object(base_env_path):
    prim = prim_utils.create_prim(
        base_env_path + "/Block",
        prim_type="Cube",
        translation=[0.04, 0.015, 0.05],
        orientation=[1.0, 0.0, 0.0, 0.0],
        scale=[0.02, 0.02, 0.02],
    )

    UsdPhysics.RigidBodyAPI.Apply(prim)
    PhysxSchema.PhysxRigidBodyAPI.Apply(prim)

    UsdPhysics.MeshCollisionAPI.Apply(prim)
    UsdPhysics.CollisionAPI.Apply(prim)
    PhysxSchema.PhysxCollisionAPI.Apply(prim)


if __name__ == "__main__":

    cell_rows = 2

    cell_cols = 5

    cell_radius = 0.016

    my_world = create_world()

    set_camera_view(np.array([0.3, 0.3, 0.5]), np.array([0, 0, 0]))

    num_envs = 4
    env_zero_path = "/World/envs/env_0"
    cloner = GridCloner(spacing=0.2)
    cloner.define_base_env("/World/envs")

    prim_utils.create_prim(env_zero_path, "Xform")

    env_zero_pattern = create_mesh_geom_prim(env_zero_path, cell_rows * cell_cols, cell_rows, cell_cols)

    create_target_object(env_zero_path)

    env_paths = cloner.generate_paths("/World/envs/env", num_envs)

    env_pos = cloner.clone(
        source_prim_path=env_zero_path,
        prim_paths=env_paths,
        copy_from_source=True,
        replicate_physics=True,
    )

    translations, orientations = cloner.get_clone_transforms(num_envs)

    # block_view = RigidPrimView(
    #     prim_paths_expr="/World/envs/env.*/Block",
    #     name="block_view",
    #     masses=torch.tensor([0.01] * num_envs, device="cuda:0"),
    # )

    cell_view = GeometryPrimView(
        prim_paths_expr="/World/envs/env.*/Geom/geometry/cell.*",
    )

    contact_view = RigidPrimView(
        prim_paths_expr="/World/envs/env.*/Geom",
        name="contact_view",
        track_contact_forces=True,
        prepare_contact_sensors=True,
        disable_stablization=False,
        contact_filter_prim_paths_expr=[
            "/World/envs/env.*/Block"
        ],  # [[env_path + "/Block" for env_path in env_paths]],
        max_contact_count=num_envs * 100,
    )

    # my_world.scene.add(block_view)
    my_world.scene.add(cell_view)
    my_world.scene.add(contact_view)
    my_world.reset()

    for env_path, translation in zip(env_paths, translations):
        joint = UsdPhysics.FixedJoint.Define(get_current_stage(), env_path + "/fixedJoint")
        joint.CreateBody0Rel().SetTargets([Sdf.Path(env_path + "/Geom")])
        joint.CreateBody1Rel().SetTargets([Sdf.Path("/World/defaultGroundPlane/GroundPlane")])
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(translation[0], translation[1], 0.05))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

    wp.init()

    pattern = torch.tensor(env_zero_pattern, dtype=torch.float32, device="cuda:0")

    grid_radius = cell_radius * (1 + np.sqrt(3)) / 2

    grid = wp.HashGrid(dim_x=cell_rows * 2, dim_y=cell_cols * 2, dim_z=2, device="cuda:0")
    grid.build(wp.from_torch(pattern, dtype=wp.vec3), radius=grid_radius)

    while True:
        (forces, points, normals, distances, pair_contacts_count, pair_contacts_start_indices) = (
            contact_view.get_contact_force_data()
        )

        print(f"points: \n{points}\n\n")
        print(f"pair_contacts_count: \n{pair_contacts_count}")
        print(f"pair_contacts_start_indices: \n{pair_contacts_start_indices}")

        if pair_contacts_count[0, 0] > 0:

            # Update env 0 and 2
            env_ids = [0]

            # centroids_all, _ = cell_view.get_local_poses()

            # centroids = centroids_all[env_ids[0] * 10 : (env_ids[-1] + 1) * 10]

            starts = pair_contacts_start_indices[env_ids]

            counts = pair_contacts_count[env_ids]

            # get contact points of env 1 and 2
            indices = torch.arange(points.size(0)).unsqueeze(1).to("cuda:0")
            mask = (indices >= starts.unsqueeze(1)) & (indices < (starts + counts).unsqueeze(1))
            selected_indices = mask.nonzero(as_tuple=True)[1]

            env_contact_points = points[selected_indices]

            env_forces = forces[selected_indices]

            env_normals = normals[selected_indices]

            env_forces_vector = env_forces * env_normals

            num_contacts = env_contact_points.size(0)

            # world point convert to local point

            pos_w, quat_w = contact_view.get_world_poses()

            pos_w = pos_w[env_ids].clone()
            quat_w = quat_w[env_ids].clone()

            quat_w_inv = quat_inv(quat_w)

            quat_w_inv_repeat = quat_w_inv.repeat_interleave(counts.flatten(), dim=0)
            pos_w_repeat = pos_w.repeat_interleave(counts.flatten(), dim=0)

            local_contact_points = quat_apply(quat_w_inv_repeat, env_contact_points)
            local_contact_points -= pos_w_repeat

            cell_indexs = get_cell_index(local_contact_points, pattern, grid.id, grid_radius / 2, device="cuda:0")

            cell_forces_vector = torch.zeros((10, 3), device="cuda:0")
            net_forces = torch.norm(
                cell_forces_vector.scatter_add_(0, cell_indexs.unsqueeze(1).expand(-1, 3), env_forces_vector), dim=1
            )

        my_world.step(render=True)
