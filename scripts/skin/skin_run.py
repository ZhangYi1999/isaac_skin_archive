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
from skin_scene import TestSkinFromFileCfg as MySceneCfg
from omni.isaac.lab.managers import SceneEntityCfg
import time


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    sim_dt = sim.get_physics_dt()

    diff_ik_cfg = DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls")
    diff_ik_controller = DifferentialIKController(diff_ik_cfg, num_envs=scene.num_envs, device=sim.device)

    diff_ik_controller.reset()

    r_ee_goal = torch.tensor([0.3, -0.25, 0.15, 1, 0, 0, 0], device=sim.device)

    robot_entity_cfg = SceneEntityCfg("robot", joint_names=[".*"], body_names=["r_hand_base_link"])
    robot_entity_cfg.resolve(scene)

    # init robot joint
    robot = scene.articulations["robot"]

    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = robot.data.default_joint_vel.clone()
    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    robot.set_joint_position_target(joint_pos)
    robot.set_joint_velocity_target(joint_vel)
    robot.reset()

    run_once = True

    sim._timeline.pause()

    while simulation_app.is_running():

        start_time = time.time()

        if sim.current_time > 2.0:

            jacobian = robot.root_physx_view.get_jacobians()[
                :, robot_entity_cfg.body_ids[0] - 1, :, robot_entity_cfg.joint_ids
            ]
            ee_pose_w = robot.data.body_state_w[:, robot_entity_cfg.body_ids[0], 0:7]  # type: ignore
            root_pose_w = robot.data.root_state_w[:, 0:7]
            joint_pos = robot.data.joint_pos[:, robot_entity_cfg.joint_ids]
            # compute frame in root frame
            ee_pos_b, ee_quat_b = subtract_frame_transforms(
                root_pose_w[:, 0:3], root_pose_w[:, 3:7], ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
            )

            if run_once:
                run_once = False
                r_ee_goal = ee_pose_w[0]
                r_ee_goal[1] = -0.05
                # r_ee_goal[2] -= 0.3
                diff_ik_controller.set_command(r_ee_goal)
            joint_pos_des = diff_ik_controller.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)

            robot.set_joint_position_target(joint_pos_des, joint_ids=robot_entity_cfg.joint_ids)
        scene.write_data_to_sim()

        # perform step
        sim.step()

        # update buffers
        scene.update(sim_dt)

        # left_block_forces = scene["left_block_skin"].data.net_forces_w

        # left_max_force = torch.max(left_block_forces).item()

        # if left_max_force > 0.0:
        #     print(f"max force: {left_max_force}")

        end_time = time.time()
        fps = 1 / (end_time - start_time)

        # print(f"fps: {fps:.2f}")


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
