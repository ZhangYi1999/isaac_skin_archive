import omni.isaac.core.utils.stage as stage_utils
from omni.isaac.cloner import GridCloner
from omni.isaac.core.prims import GeometryPrimView, RigidPrimView
from pxr import UsdGeom
import numpy as np

geom_path = "/World/Geom"
rigid_path = "/World/Rigid"

UsdGeom.Xform.Define(stage_utils.get_current_stage(), geom_path)
stage_utils.get_current_stage().DefinePrim(f"{geom_path}/Xform", "Xform")
stage_utils.get_current_stage().DefinePrim(f"{geom_path}/Xform/Cube", "Cube")

geom_prim = GeometryPrimView(
    prim_paths_expr=f"{geom_path}/Xform",
    name="geometry_prim_view",
    collisions=[True],
    track_contact_forces=True,
    prepare_contact_sensors=True,
    contact_filter_prim_paths_expr=[f"{rigid_path}/Xform"],
    max_contact_count=10,
)

UsdGeom.Xform.Define(stage_utils.get_current_stage(), rigid_path)
stage_utils.get_current_stage().DefinePrim(f"{rigid_path}/Xform", "Xform")
stage_utils.get_current_stage().DefinePrim(f"{rigid_path}/Xform/Cube", "Cube")

rigid_prim = RigidPrimView(
    prim_paths_expr=f"{rigid_path}/Xform",
    name="rigid_prim_view",
    positions=np.array([[0.0, 0.0, 3.0]]),
    track_contact_forces=True,
    prepare_contact_sensors=True,
    contact_filter_prim_paths_expr=[f"{geom_path}/Xform"],
    max_contact_count=10,
)

UsdPhysics.CollisionAPI(rigid_prim.prims[0])

# while True:
#     print(geom_prim.get_net_contact_forces())
