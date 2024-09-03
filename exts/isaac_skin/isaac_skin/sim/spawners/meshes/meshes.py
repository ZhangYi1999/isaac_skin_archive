from __future__ import annotations

import numpy as np
import trimesh
import trimesh.transformations
from typing import TYPE_CHECKING

from omni.isaac.core.utils.stage import get_current_stage
import omni.isaac.core.utils.prims as prim_utils
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, Usd, PhysxSchema

from omni.isaac.lab.sim import schemas
from omni.isaac.lab.sim.utils import (
    bind_physics_material,
    bind_visual_material,
    clone,
    find_matching_prim_paths,
    find_first_matching_prim,
)
from omni.isaac.lab.sim.spawners.meshes.meshes import _spawn_mesh_geom_from_mesh
from omni.isaac.lab.sim.spawners.materials import DeformableBodyMaterialCfg, RigidBodyMaterialCfg

from isaac_skin.sim.utils import skin_clone

if TYPE_CHECKING:
    from . import meshes_cfg


def create_trimesh_hexagonal_prism(radius: float, height: float) -> trimesh.Trimesh:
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

    # Extrude the hexagon to create a prism
    return trimesh.Trimesh(vertices=vertices, faces=faces)


@clone
def spawn_mesh_hexagonal_prism(
    prim_path: str,
    cfg: meshes_cfg.MeshHexagonalPrismCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
) -> Usd.Prim:

    prism = create_trimesh_hexagonal_prism(radius=cfg.radius, height=cfg.height)

    # spawn the hexagon prism as a mesh
    _spawn_mesh_geom_from_mesh(prim_path, cfg, prism, translation, orientation)

    # Return the created hexagonal prism
    return prim_utils.get_prim_at_path(prim_path)


@skin_clone
def spawn_mesh_hexagonal_prism_group(prim_path: str, cfg: meshes_cfg.MeshHexagonalPrismGroupCfg) -> Usd.Prim:
    prism = create_trimesh_hexagonal_prism(radius=cfg.radius, height=cfg.height)

    # spawn the hexagon prism as a mesh
    _spawn_group_mesh_geom_from_mesh(prim_path, cfg, prism)

    # Return the created hexagonal prism
    return prim_utils.get_prim_at_path(prim_path)


def _spawn_group_mesh_geom_from_mesh(
    prim_path: str,
    cfg: meshes_cfg.MeshHexagonalPrismGroupCfg,
    mesh: trimesh.Trimesh,
    scale: tuple[float, float, float] | None = None,
) -> Usd.Prim:

    root_translation, root_orientation, cells = cfg.pattern.func(cfg.pattern)

    # spawn geometry if it doesn't exist.
    if not prim_utils.is_prim_path_valid(prim_path):
        prim = prim_utils.create_prim(
            prim_path, prim_type="Xform", translation=root_translation, orientation=root_orientation
        )
    else:
        raise ValueError(f"A prim already exists at path: '{prim_path}'.")

    # create visual material
    if cfg.visual_material is not None:
        if not cfg.visual_material_path.startswith("/"):
            material_path = f"{prim_path}/{cfg.visual_material_path}"
        else:
            material_path = cfg.visual_material_path
        # create material
        cfg.visual_material.func(material_path, cfg.visual_material)

    # create physics material
    if cfg.physics_material is not None:
        if not cfg.physics_material_path.startswith("/"):
            material_path = f"{prim_path}/{cfg.physics_material_path}"
        else:
            material_path = cfg.physics_material_path
        # create material
        cfg.physics_material.func(material_path, cfg.physics_material)

    # create all the paths we need for clarity
    geom_prim_path = prim_path + "/geometry"

    for id, translation, orientation in zip(cells["ids"], cells["translations"], cells["orientations"]):
        mesh_prim_path = geom_prim_path + f"/cell_{id}"

        # create the mesh prim

        mesh_prim = prim_utils.create_prim(
            mesh_prim_path,
            prim_type="Mesh",
            translation=translation,
            orientation=orientation,
            scale=scale,
            attributes={
                "points": mesh.vertices,
                "faceVertexIndices": mesh.faces.flatten(),
                "faceVertexCounts": np.asarray([3] * len(mesh.faces)),
                "subdivisionScheme": "bilinear",
            },
        )

        # note: in case of deformable objects, we need to apply the deformable properties to the mesh prim.
        #   this is different from rigid objects where we apply the properties to the parent prim.
        if cfg.deformable_props is not None:
            # apply mass properties
            if cfg.mass_props is not None:
                schemas.define_mass_properties(mesh_prim_path, cfg.mass_props)
            # apply deformable body properties
            schemas.define_deformable_body_properties(mesh_prim_path, cfg.deformable_props)
        elif cfg.collision_props is not None:
            # decide on type of collision approximation based on the mesh
            if cfg.__class__.__name__ == "MeshSphereCfg":
                collision_approximation = "boundingSphere"
            elif cfg.__class__.__name__ == "MeshCuboidCfg":
                collision_approximation = "boundingCube"
            else:
                # for: MeshCylinderCfg, MeshCapsuleCfg, MeshConeCfg
                collision_approximation = "convexHull"
            # apply collision approximation to mesh
            # note: for primitives, we use the convex hull approximation -- this should be sufficient for most cases.
            mesh_collision_api = UsdPhysics.MeshCollisionAPI.Apply(mesh_prim)
            mesh_collision_api.GetApproximationAttr().Set(collision_approximation)
            # apply collision properties
            schemas.define_collision_properties(mesh_prim_path, cfg.collision_props)

            if not mesh_prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI.Apply(mesh_prim)

            if not mesh_prim.HasAPI(PhysxSchema.PhysxCollisionAPI):
                PhysxSchema.PhysxCollisionAPI.Apply(mesh_prim)

        if mesh_prim.HasAPI(PhysxSchema.PhysxContactReportAPI):
            cr_api = PhysxSchema.PhysxContactReportAPI(mesh_prim)
        else:
            cr_api = PhysxSchema.PhysxContactReportAPI.Apply(mesh_prim)

        cr_api.CreateThresholdAttr().Set(0)

        # apply visual material
        if cfg.visual_material is not None:
            # apply material
            bind_visual_material(mesh_prim_path, material_path)

        # apply physics material
        if cfg.physics_material is not None:
            # apply material
            bind_physics_material(mesh_prim_path, material_path)

        # note: we apply the rigid properties to the parent prim in case of rigid objects.
        if cfg.rigid_props is not None:
            # apply mass properties
            if cfg.mass_props is not None:
                schemas.define_mass_properties(mesh_prim_path, cfg.mass_props)
            # apply rigid properties
            schemas.define_rigid_body_properties(mesh_prim_path, cfg.rigid_props)

        # component = UsdPhysics.FixedJoint.Define(get_current_stage(), prim_path + "/fixedJoint")

        # component.CreateBody0Rel().SetTargets([Sdf.Path(prim_path)])
        # component.CreateBody1Rel().SetTargets([Sdf.Path(cfg.attached_mesh)])
        # component.CreateLocalPos1Attr().Set(Gf.Vec3f(root_translation[0], root_translation[1], root_translation[2]))
        # component.CreateLocalRot1Attr().Set(
        #     Gf.Quatf(root_orientation[0], root_orientation[1], root_orientation[2], root_orientation[3])
        # )

    # if cfg.attached_mesh is not None:
    #     component = UsdPhysics.FixedJoint.Define(get_current_stage(), prim_path + "/fixedJoint")

    #     component.CreateBody0Rel().SetTargets([Sdf.Path(prim_path)])
    #     component.CreateBody1Rel().SetTargets([Sdf.Path(cfg.attached_mesh)])
    #     component.CreateLocalPos1Attr().Set(Gf.Vec3f(root_translation[0], root_translation[1], root_translation[2]))
    #     component.CreateLocalRot1Attr().Set(
    #         Gf.Quatf(root_orientation[0], root_orientation[1], root_orientation[2], root_orientation[3])
    #     )

    #     attached_prim = prim_utils.get_prim_at_path(cfg.attached_mesh)

    #     attached_prim_translation = attached_prim.GetAttribute("xformOp:translate").Get()

    #     new_root_prim_translation = attached_prim_translation + root_translation

    #     root_prim.GetAttribute("xformOp:translate").Set(
    #         Gf.Vec3f(new_root_prim_translation[0], new_root_prim_translation[1], new_root_prim_translation[2])
    #     )

    return prim
