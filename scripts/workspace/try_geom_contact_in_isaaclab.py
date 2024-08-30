import argparse

from omni.isaac.lab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Tutorial on using the differential IK controller.")
parser.add_argument("--robot", type=str, default="ur10", help="Name of the robot.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import omni.isaac.core.utils.prims as prim_utils
from omni.isaac.core.utils.stage import get_current_stage
import omni.isaac.lab.sim as sim_utils
from omni.isaac.lab.markers import VisualizationMarkers
from omni.isaac.lab.markers.config import FRAME_MARKER_CFG
from omni.isaac.lab.scene import InteractiveScene
from omni.isaac.lab.utils.math import subtract_frame_transforms
from omni.isaac.lab.utils.timer import Timer
from omni.isaac.core.utils.prims import get_prim_at_path

from test_scene import TestContactPointsSceneCfg as MySceneCfg

# from tomm_scene import TommManipulationSceneCfg
# from skin_scene import TestSkinSceneCfg as MySceneCfg

from pxr import Gf, Sdf, UsdGeom, UsdPhysics, PhysxSchema


import matplotlib.pyplot as plt


record_data = {"t": [], "force_01": []}


def create_joints(scene):

    cell_paths = sim_utils.find_matching_prim_paths("/World/Sensors/cell_.*")

    for cell_path in cell_paths:

        _, cell_name = cell_path.rsplit("/", 1)

        transform = scene[cell_name].root_physx_view.get_transforms()[0].tolist()

        component = UsdPhysics.FixedJoint.Define(get_current_stage(), cell_path + "/fixedJoint")

        component.CreateBody0Rel().SetTargets([Sdf.Path(cell_path)])
        component.CreateLocalPos1Attr().Set(Gf.Vec3f(transform[0], transform[1], transform[2]))
        component.CreateLocalRot1Attr().Set(Gf.Quatf(transform[6], transform[3], transform[4], transform[5]))


def create_collision_api():

    cell_paths = sim_utils.find_matching_prim_paths("/World/Sensors/cell_.*")

    for cell_path in cell_paths:
        prim = get_prim_at_path(cell_path)
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI.Apply(prim)
        if not prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            UsdPhysics.MeshCollisionAPI.Apply(prim)
        if not prim.HasAPI(PhysxSchema.PhysxCollisionAPI):
            PhysxSchema.PhysxCollisionAPI.Apply(prim)


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    sim_dt = sim.get_physics_dt()
    count = 0
    while simulation_app.is_running() and sim.current_time < 0.6:

        data_dict = scene["contact_forces"].data.all_forces_data.copy()

        record_data["t"].append(sim.current_time)

        record_data["force_01"].append(data_dict["force_buffer"].tolist()[0][0])

        # for key in data_dict:
        #     value = data_dict[key]
        #     print(f"{key} ({value.shape}):\n{value.tolist()}\n")

        # perform step
        sim.step()
        # update sim-time
        count += 1
        # update buffers
        scene.update(sim_dt)


def main():
    """Main function."""
    # Load kit helper
    sim_cfg = sim_utils.SimulationCfg(dt=0.01)
    sim = sim_utils.SimulationContext(sim_cfg)
    # Set main camera
    sim.set_camera_view([2.5, 2.5, 2.5], [0.0, 0.0, 0.0])  # type: ignore
    # Design scene
    scene_cfg = MySceneCfg(num_envs=args_cli.num_envs, env_spacing=3.0)
    scene = InteractiveScene(scene_cfg)

    create_collision_api()

    # Play the simulator
    # ground_prim = prim_utils.get_prim_at_path("/World/defaultGroundPlane")
    # ground_prim.GetAttribute("xformOp:translate").Set((0.0, 0.0, 0.0))
    sim.reset()

    # create_joints(scene)
    # Now we are ready!
    print("[INFO]: Setup complete...")
    # Run the simulator
    run_simulator(sim, scene)  # type: ignore


def draw_plot():
    plt.figure()
    plt.plot(record_data["t"], record_data["force_01"], "o")
    plt.savefig("./doc/force.png")


if __name__ == "__main__":
    # run the main function
    main()
    # draw plot
    draw_plot()
    # close sim app
    simulation_app.close()
