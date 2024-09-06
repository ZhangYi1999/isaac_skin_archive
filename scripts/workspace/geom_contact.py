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
from omni.isaac.cloner import GridCloner
from omni.isaac.core.utils.stage import get_current_stage
from omni.isaac.core import World
from omni.isaac.core.prims import XFormPrim, GeometryPrimView, RigidPrimView
import omni.isaac.core.utils.stage as stage_utils
from omni.isaac.core.utils.prims import get_prim_at_path
from pxr import UsdGeom, UsdPhysics, UsdLux, Sdf, PhysxSchema, PhysicsSchemaTools

import omni


# def on_contact_report_event(self, contact_headers, contact_data):
#     for contact_header in contact_headers:
#         print("Got contact header type: " + str(contact_header.type))
#         print("Actor0: " + str(PhysicsSchemaTools.intToSdfPath(contact_header.actor0)))
#         print("Actor1: " + str(PhysicsSchemaTools.intToSdfPath(contact_header.actor1)))
#         print("Collider0: " + str(PhysicsSchemaTools.intToSdfPath(contact_header.collider0)))
#         print("Collider1: " + str(PhysicsSchemaTools.intToSdfPath(contact_header.collider1)))
#         print("StageId: " + str(contact_header.stage_id))
#         print("Number of contacts: " + str(contact_header.num_contact_data))

#         contact_data_offset = contact_header.contact_data_offset
#         num_contact_data = contact_header.num_contact_data

#         for index in range(contact_data_offset, contact_data_offset + num_contact_data, 1):
#             print("Contact:")
#             print("Contact position: " + str(contact_data[index].position))
#             print("Contact normal: " + str(contact_data[index].normal))
#             print("Contact impulse: " + str(contact_data[index].impulse))
#             print("Contact separation: " + str(contact_data[index].separation))
#             print("Contact faceIndex0: " + str(contact_data[index].face_index0))
#             print("Contact faceIndex1: " + str(contact_data[index].face_index1))
#             print("Contact material0: " + str(PhysicsSchemaTools.intToSdfPath(contact_data[index].material0)))
#             print("Contact material1: " + str(PhysicsSchemaTools.intToSdfPath(contact_data[index].material1)))


radius = 1.5
height = 0.1

angle = np.linspace(0, 2 * np.pi, 7)[:-1]
points = np.column_stack((np.cos(angle), np.sin(angle))) * radius

vertices = np.vstack(
    [
        np.column_stack((points, np.zeros(6))),  # Bottom hexagon (z=0)
        np.column_stack((points, np.ones(6) * height)),  # Top hexagon (z=height)
    ]
)

# Define the faces of the hexagonal prism
faces = [
    # Side faces
    [0, 1, 7],
    [0, 7, 6],
    [1, 2, 8],
    [1, 8, 7],
    [2, 3, 9],
    [2, 9, 8],
    [3, 4, 10],
    [3, 10, 9],
    [4, 5, 11],
    [4, 11, 10],
    [5, 0, 6],
    [5, 6, 11],
    # Top faces
    [6, 7, 8],
    [6, 8, 9],
    [6, 9, 10],
    [6, 10, 11],
    # Bottom faces (reversing vertex order for correct orientation)
    [0, 2, 1],
    [0, 3, 2],
    [0, 4, 3],
    [0, 5, 4],
]

mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

my_world = World(stage_units_in_meters=1.0, backend="torch", device="cuda:0")
# my_world.scene.add_default_ground_plane(z_position=-5.0)

sphereLight = UsdLux.SphereLight.Define(get_current_stage(), Sdf.Path("/World/SphereLight"))
sphereLight.CreateRadiusAttr(2)
sphereLight.CreateIntensityAttr(100000)
XFormPrim(str(sphereLight.GetPath().pathString)).set_world_pose([6.5, 0, 12])

num_envs = 4
cloner = GridCloner(spacing=1.5)
geom_paths = cloner.generate_paths("/World/Geom/geometry/Cube", num_envs)
rigid_path = "/World/Rigid"

UsdGeom.Xform.Define(stage_utils.get_current_stage(), "/World/Geom")
# UsdPhysics.RigidBodyAPI.Apply(get_prim_at_path("/World/Geom"))
stage_utils.get_current_stage().DefinePrim("/World/Geom", "Xform")
stage_utils.get_current_stage().DefinePrim("/World/Geom/geometry", "Xform")

# component = UsdPhysics.FixedJoint.Define(get_current_stage(), "/World/Geom" + "/fixedJoint")

# component.CreateBody0Rel().SetTargets([Sdf.Path("/World/Geom")])

attributes = {
    "points": mesh.vertices,
    "faceVertexIndices": mesh.faces.flatten(),
    "faceVertexCounts": np.asarray([3] * len(mesh.faces)),
    "subdivisionScheme": "bilinear",
}


for geom_path in geom_paths:
    prim = stage_utils.get_current_stage().DefinePrim(geom_path, "Mesh")
    for k, v in attributes.items():
        prim.GetAttribute(k).Set(v)


# cloner.define_base_env(geom_paths[0])
# env_pos = cloner.clone(
#     source_prim_path=geom_paths[0], prim_paths=geom_paths, replicate_physics=True, copy_from_source=True
# )

UsdGeom.Xform.Define(stage_utils.get_current_stage(), rigid_path)
prim = stage_utils.get_current_stage().DefinePrim(f"{rigid_path}/Xform", "Xform")
stage_utils.get_current_stage().DefinePrim(f"{rigid_path}/Xform/Cube", "Cube")


geom_prims = GeometryPrimView(
    prim_paths_expr="/World/Geom/geometry/Cube.*",
    name="geometry_prim_view",
    translations=torch.tensor([[1.5, 0.0, -5.0], [-1.5, 0.0, -5.0], [0.0, 1.5, -5.0], [0.0, -1.5, -5.0]]),
    collisions=[True] * num_envs,
    track_contact_forces=True,
    prepare_contact_sensors=True,
    contact_filter_prim_paths_expr=[f"{rigid_path}/Xform"],
    max_contact_count=30,
)

rigid_prims = RigidPrimView(
    prim_paths_expr=f"{rigid_path}/Xform",
    name="rigid_prim_view",
    positions=torch.tensor([[0.0, 0.0, 5.0]], device="cuda:0"),
    scales=torch.tensor([[2.0, 2.0, 2.0]], device="cuda:0"),
    track_contact_forces=True,
    prepare_contact_sensors=True,
    disable_stablization=False,
    contact_filter_prim_paths_expr=geom_paths,
    max_contact_count=30,
)

rigid_prims.set_masses(torch.tensor([500.0]), torch.tensor([0]))

UsdPhysics.MeshCollisionAPI.Apply(rigid_prims.prims[0])
UsdPhysics.CollisionAPI.Apply(rigid_prims.prims[0])
PhysxSchema.PhysxCollisionAPI.Apply(rigid_prims.prims[0])

my_world.scene.add(geom_prims)
my_world.scene.add(rigid_prims)
my_world.reset()

# mesh_collision_api = UsdPhysics.MeshCollisionAPI(geom_prims.prims[0])
# print(mesh_collision_api.GetApproximationAttr().Get())


while True:
    geom_data = geom_prims.get_net_contact_forces()
    forces, points, normals, distances, pair_contacts_count, pair_contacts_start_indices = (
        geom_prims.get_contact_force_data()
    )

    rigid_data = rigid_prims.get_net_contact_forces()
    print(f"forces: \n{forces}")
    print(f"points: \n{points}")
    print(f"normals: \n{normals}")
    print(f"distances: \n{distances}")
    print(f"pair_contacts_count: \n{pair_contacts_count}")
    print(f"pair_contacts_start_indices: \n{pair_contacts_start_indices}")

    for i in range(4):
        start = pair_contacts_start_indices[i, 0]
        offset = pair_contacts_count[i, 0]

        force = torch.sum(forces[start : start + offset, 0])

        print(f"force of cube {i}: {force * normals[0]}")

    print(
        f"geom_data: {geom_data} \ntotal_data: {torch.sum(geom_data, dim=0)} Magnitude:{torch.norm(torch.sum(geom_data, dim=0), p=2)}\nrigid_data: {rigid_data} Magnitude:{torch.norm(rigid_data, p=2)}"
    )

    my_world.step(render=True)
