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

from omni.isaac.lab.sim.utils import (
    safe_set_attribute_on_usd_schema,
    safe_set_attribute_on_usd_prim,
    bind_visual_material,
)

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

    torch.set_printoptions(sci_mode=False, precision=4)

    contact_positions_wp = wp.from_torch(contact_positions, dtype=wp.vec3)
    cell_centroids_wp = wp.from_torch(cell_centroids, dtype=wp.vec3)

    distance = torch.ones((num_contacts * num_centroids), dtype=torch.float32, device=device).contiguous() * torch.inf
    distance_wp = wp.from_torch(distance, dtype=wp.float32)

    wp.launch(
        kernel=find_minimum_distance_index,
        dim=num_contacts,
        inputs=[contact_positions_wp, cell_centroids_wp, num_centroids, grid_id, search_radius, distance_wp],
        device=device,
    )

    distance_matrix = distance.contiguous().view(num_contacts, num_centroids)

    cell_index = torch.argmin(distance_matrix, dim=1)

    return cell_index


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
    physx_rigid_body_api.GetEnableCCDAttr().Set(True)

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

    cell_view = GeometryPrimView(
        prim_paths_expr=base_env_path + "/Geom/geometry/cell.*",
        translations=torch.tensor(translations, device="cuda:0"),
    )

    for prim in cell_view.prims:
        mesh_collision_api = UsdPhysics.MeshCollisionAPI.Apply(prim)

        mesh_collision_api.GetApproximationAttr().Set("convexHull")

        UsdPhysics.CollisionAPI.Apply(prim)
        PhysxSchema.PhysxCollisionAPI.Apply(prim)

        bind_visual_material(prim.GetPath(), "/World/materials/default_material")

    return translations


def create_target_object(base_env_path):
    prim = prim_utils.create_prim(
        base_env_path + "/Block",
        prim_type="Xform",
        translation=[0.07, 0.065, 0.10],
        orientation=[1.0, 0.0, 0.0, 0.0],
    )

    UsdPhysics.RigidBodyAPI.Apply(prim)
    physx_rigid_body_api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    physx_rigid_body_api.GetEnableCCDAttr().Set(True)

    usd_physics_mass_api = UsdPhysics.MassAPI.Apply(prim)

    safe_set_attribute_on_usd_schema(usd_physics_mass_api, "mass", 0.05, camel_case=True)

    box_mesh = trimesh.creation.box((0.05, 0.05, 0.05))

    mesh_prim = prim_utils.create_prim(
        base_env_path + "/Block/collider",
        prim_type="Mesh",
        attributes={
            "points": box_mesh.vertices,
            "faceVertexIndices": box_mesh.faces.flatten(),
            "faceVertexCounts": np.asarray([3] * len(box_mesh.faces)),
            "subdivisionScheme": "bilinear",
        },
    )

    mesh_collision_api = UsdPhysics.MeshCollisionAPI.Apply(mesh_prim)

    mesh_collision_api.GetApproximationAttr().Set("convexHull")

    UsdPhysics.CollisionAPI.Apply(mesh_prim)
    PhysxSchema.PhysxCollisionAPI.Apply(mesh_prim)


def create_visual_materials():
    omni.kit.commands.execute(
        "CreatePreviewSurfaceMaterialPrim", mtl_path="/World/materials/default_material", select_new_prim=False
    )
    prim = prim_utils.get_prim_at_path("/World/materials/default_material/Shader")

    safe_set_attribute_on_usd_prim(prim, "inputs:diffuse_color", (0.18, 0.18, 0.18), camel_case=True)
    safe_set_attribute_on_usd_prim(prim, "inputs:emissive_color", (0.0, 0.0, 0.5), camel_case=True)

    omni.kit.commands.execute(
        "CreatePreviewSurfaceMaterialPrim", mtl_path="/World/materials/contact_material", select_new_prim=False
    )
    prim = prim_utils.get_prim_at_path("/World/materials/contact_material/Shader")

    safe_set_attribute_on_usd_prim(prim, "inputs:diffuse_color", (0.18, 0.18, 0.18), camel_case=True)
    safe_set_attribute_on_usd_prim(prim, "inputs:emissive_color", (0.0, 0.6, 0.0), camel_case=True)


if __name__ == "__main__":

    cell_rows = 5

    cell_cols = 5

    cell_radius = 0.016

    my_world = create_world()

    set_camera_view(np.array([0.00, 1.85, 0.8]), np.array([0, 0, 0]))

    num_envs = 20
    env_zero_path = "/World/envs/env_0"
    cloner = GridCloner(spacing=0.3)
    cloner.define_base_env("/World/envs")

    create_visual_materials()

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

    # random init
    # [0.07, 0.065, 0.10]

    center = torch.tensor([0.065, 0.08, 0.20], device="cuda:0")
    x_deviation = 0.05
    y_deviation = 0.08

    x_noise = (torch.rand(20, 1, device="cuda:0") - 0.5) * 2 * x_deviation
    y_noise = (torch.rand(20, 1, device="cuda:0") - 0.5) * 2 * y_deviation
    z_values = torch.full((20, 1), 0.10, device="cuda:0")  # z component fixed at 0.10
    result_tensor = torch.cat([center[0] + x_noise, center[1] + y_noise, z_values], dim=1)

    block_view = RigidPrimView(
        prim_paths_expr="/World/envs/env.*/Block",
        name="block_view",
        translations=result_tensor,
    )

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

    my_world.scene.add(block_view)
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

    my_world._timeline.pause()

    while True:

        net_forces_buffer = torch.zeros((num_envs, cell_rows * cell_cols), dtype=torch.float32, device="cuda:0")

        if simulation_app.is_running():
            (forces, points, normals, distances, pair_contacts_count, pair_contacts_start_indices) = (
                contact_view.get_contact_force_data()
            )

            # print(f"points: \n{points}\n\n")
            # print(f"pair_contacts_count: \n{pair_contacts_count}")
            # print(f"pair_contacts_start_indices: \n{pair_contacts_start_indices}")

            if pair_contacts_count[0, 0] > 0:

                # Update env 0 and 2
                env_ids = [i for i in range(num_envs)]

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

                cell_index = get_cell_index(local_contact_points, pattern, grid.id, grid_radius * 2, device="cuda:0")

                cell_index_absolute = cell_index.clone()

                increments = torch.arange(len(starts), device="cuda:0").view(-1, 1) * (cell_rows * cell_cols)
                mask = torch.arange(cell_index_absolute.size(0), device="cuda:0").view(1, -1) >= starts
                mask &= torch.arange(cell_index_absolute.size(0), device="cuda:0").view(1, -1) < (starts + counts)

                cell_index_absolute += (mask * increments).sum(dim=0)

                cell_forces_flattern_vector = torch.zeros((len(env_ids) * cell_rows * cell_cols, 3), device="cuda:0")

                cell_forces_flattern_vector.index_add_(0, cell_index_absolute, env_forces_vector)

                cell_forces_vector = cell_forces_flattern_vector.view(len(env_ids), cell_rows * cell_cols, 3)

                net_forces_buffer[env_ids] = torch.norm(cell_forces_vector, dim=2)

            contact_index_list = torch.nonzero(net_forces_buffer.flatten() > 0).flatten().tolist()

            for index in contact_index_list:
                prim_path = cell_view.prims[index].GetPath()
                bind_visual_material(prim_path, "/World/materials/contact_material")
                # if index % (cell_rows * cell_cols) == 0:

                #     env_id = int(index / (cell_rows * cell_cols))
                #     print(prim_path)
                #     print(net_forces_buffer[env_id])
                #     print(local_contact_points[starts[env_id] : starts[env_id] + counts[env_id]])
                #     print(cell_index[starts[env_id] : starts[env_id] + counts[env_id]])

                #     # [ 1.2062e-01,  1.2190e-01, -4.8496e-03]

            my_world.step(render=True)
