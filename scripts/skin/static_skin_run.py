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
from skin_scene import StaticSkinCfg as MySceneCfg
from omni.isaac.lab.managers import SceneEntityCfg
import time


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    sim_dt = sim.get_physics_dt()

    sim._timeline.pause()

    while simulation_app.is_running():
        start_time = time.time()

        # perform step
        sim.step()

        # update buffers
        scene.update(sim_dt)

        end_time = time.time()
        fps = 1 / (end_time - start_time)


def main():
    """Main function."""
    # Load kit helper
    sim_cfg = sim_utils.SimulationCfg(dt=0.01)
    sim = sim_utils.SimulationContext(sim_cfg)
    # Set main camera
    sim.set_camera_view([2.0, 0.0, 1.0], [0.0, 0.0, 0.0])  # type: ignore
    # Design scene
    scene_cfg = MySceneCfg(num_envs=args_cli.num_envs, env_spacing=2.0)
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
