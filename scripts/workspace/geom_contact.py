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

import carb
import numpy as np
import torch
from omni.isaac.cloner import GridCloner
from omni.isaac.core.utils.stage import get_current_stage
from omni.isaac.core import World
from omni.isaac.core.prims import XFormPrim, GeometryPrimView, RigidPrimView
import omni.isaac.core.utils.stage as stage_utils

from pxr import UsdGeom, UsdPhysics, UsdLux, Sdf


num_envs = 4
cloner = GridCloner(spacing=1.5)
geom_paths = cloner.generate_paths("/World/Geom", num_envs)
rigid_path = "/World/Rigid"

UsdGeom.Xform.Define(stage_utils.get_current_stage(), geom_paths[0])
stage_utils.get_current_stage().DefinePrim(f"{geom_paths[0]}/Xform", "Xform")
stage_utils.get_current_stage().DefinePrim(f"{geom_paths[0]}/Xform/Cube", "Cube")

cloner.define_base_env(geom_paths[0])
env_pos = cloner.clone(
    source_prim_path=geom_paths[0], prim_paths=geom_paths, replicate_physics=True, copy_from_source=True
)

UsdGeom.Xform.Define(stage_utils.get_current_stage(), rigid_path)
prim = stage_utils.get_current_stage().DefinePrim(f"{rigid_path}/Xform", "Xform")
stage_utils.get_current_stage().DefinePrim(f"{rigid_path}/Xform/Cube", "Cube")

my_world = World(stage_units_in_meters=1.0, backend="torch")
# my_world.scene.add_default_ground_plane(z_position=-5.0)

sphereLight = UsdLux.SphereLight.Define(get_current_stage(), Sdf.Path("/World/SphereLight"))
sphereLight.CreateRadiusAttr(2)
sphereLight.CreateIntensityAttr(100000)
XFormPrim(str(sphereLight.GetPath().pathString)).set_world_pose([6.5, 0, 12])

geom_prims = GeometryPrimView(
    prim_paths_expr="/World/Geom.*/Xform",
    name="geometry_prim_view",
    collisions=[True] * num_envs,
    track_contact_forces=True,
    prepare_contact_sensors=True,
    contact_filter_prim_paths_expr=[f"{rigid_path}/Xform"],
)

rigid_prims = RigidPrimView(
    prim_paths_expr=f"{rigid_path}/Xform",
    name="rigid_prim_view",
    positions=torch.tensor([[0.0, 0.0, 5.0]], device="cuda:0"),
    scales=torch.tensor([[2.0, 2.0, 2.0]], device="cuda:0"),
    track_contact_forces=True,
    prepare_contact_sensors=True,
    disable_stablization=False,
    contact_filter_prim_paths_expr=[f"{rigid_path}/Xform"],
)

rigid_prims.set_masses(torch.tensor([20.0]), torch.tensor([0]))

UsdPhysics.CollisionAPI.Apply(rigid_prims.prims[0])


my_world.scene.add(geom_prims)
my_world.scene.add(rigid_prims)
my_world.reset()


while True:
    geom_data = geom_prims.get_net_contact_forces()
    rigid_data = rigid_prims.get_net_contact_forces()
    print(
        f"geom_data: {geom_data} \ntotal_data: {torch.sum(geom_data, dim=0)} Magnitude:{torch.norm(torch.sum(geom_data, dim=0), p=2)}\nrigid_data: {rigid_data} Magnitude:{torch.norm(rigid_data, p=2)}"
    )
    my_world.step(render=True)
