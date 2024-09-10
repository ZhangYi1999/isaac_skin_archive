import argparse

from omni.isaac.lab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Demo on how the isaac skin works.")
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
from omni.isaac.lab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from skin_scene import EvaluationSceneCfg
from omni.isaac.lab.managers import SceneEntityCfg
import time
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, PhysxSchema
from omni.isaac.core.prims import XFormPrimView, RigidPrimView


def create_joint():

    paths = sim_utils.find_matching_prim_paths("/World/envs/env.*/Base")

    prim_view = XFormPrimView(prim_paths_expr="/World/envs/env.*/Base", reset_xform_properties=False)

    translations, orientations = prim_view.get_world_poses()

    for path, translation, orientation in zip(paths, translations, orientations):
        component = UsdPhysics.FixedJoint.Define(get_current_stage(), path + "/fixedJoint")

        component.CreateBody0Rel().SetTargets([Sdf.Path(path)])
        component.CreateBody1Rel().SetTargets([Sdf.Path("/World/GroundPlane")])
        component.CreateLocalPos1Attr().Set(Gf.Vec3f(translation[0].item(), translation[1].item(), 0.02))
        component.CreateLocalRot1Attr().Set(Gf.Quatf(1.0))


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    sim_dt = sim.get_physics_dt()

    scene.update(sim_dt)

    create_joint()

    # sim._timeline.pause()

    print("start running")

    start_time = time.time()
    while simulation_app.is_running() and sim._number_of_steps <= 100:  #

        # perform step
        sim.step()

        # update buffers
        scene.update(sim_dt)

    end_time = time.time()

    mean_ops = sim._number_of_steps / (end_time - start_time) * args_cli.num_envs
    print(f"Mean OPS: {mean_ops}")
    mean_fps = sim._number_of_steps / (end_time - start_time)
    print(f"Mean FPS: {mean_fps}")


def main():
    """Main function."""
    # Load kit helper
    sim_cfg = sim_utils.SimulationCfg(dt=0.01)
    sim = sim_utils.SimulationContext(sim_cfg)
    # Set main camera
    sim.set_camera_view([0.2, 0.2, 0.5], [0.0, 0.0, 0.0])  # type: ignore
    # Design scene
    scene_cfg = EvaluationSceneCfg(num_envs=args_cli.num_envs, env_spacing=3.0)
    scene = InteractiveScene(scene_cfg)

    # Play the simulator
    sim.reset()
    # Now we are ready!
    print("[INFO]: Setup complete...")

    # Run the simulator
    run_simulator(sim, scene)  # type: ignore


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
