import numpy as np

import omni.isaac.lab.sim as sim_utils
from omni.isaac.lab.actuators import ImplicitActuatorCfg
from omni.isaac.lab.assets.articulation import ArticulationCfg
from omni.isaac.lab.utils.assets import ISAACLAB_NUCLEUS_DIR

##
# Configuration
##

TOMM_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path="./resources/usd/from_urdf/tomm_old.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=0
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        activate_contact_sensors=True,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0, 0, 0.1),
        joint_pos={
            "l_shoulder_pan_joint": np.deg2rad(0, dtype=np.float32),
            "r_shoulder_pan_joint": np.deg2rad(-100, dtype=np.float32),
            "l_shoulder_lift_joint": np.deg2rad(-80, dtype=np.float32),
            "r_shoulder_lift_joint": np.deg2rad(-90, dtype=np.float32),
            "l_elbow_joint": np.deg2rad(-90, dtype=np.float32),
            "r_elbow_joint": np.deg2rad(120, dtype=np.float32),
            "l_wrist_1_joint": np.deg2rad(-50, dtype=np.float32),
            "r_wrist_1_joint": np.deg2rad(-75, dtype=np.float32),
            "l_wrist_2_joint": np.deg2rad(90, dtype=np.float32),
            "r_wrist_2_joint": np.deg2rad(100, dtype=np.float32),
            "l_wrist_3_joint": np.deg2rad(90, dtype=np.float32),
            "r_wrist_3_joint": np.deg2rad(30, dtype=np.float32),
        },
    ),
    actuators={
        "tomm_shoulder": ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_.*_joint"],
            effort_limit=1e5,
            stiffness=1e7,
            damping=1e5,
        ),
        "tomm_forearm": ImplicitActuatorCfg(
            joint_names_expr=[".*_elbow_joint"],
            effort_limit=1e5,
            stiffness=1e7,
            damping=1e5,
        ),
        "tomm_hand": ImplicitActuatorCfg(
            joint_names_expr=[".*_wrist_.*_joint"],
            effort_limit=1e5,
            stiffness=1e7,
            damping=1e5,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of Tomm robot."""


TOMM_HIGH_PD_CFG = TOMM_CFG.copy()
TOMM_HIGH_PD_CFG.spawn.rigid_props.disable_gravity = True
TOMM_HIGH_PD_CFG.actuators["tomm_shoulder"].stiffness = 400.0
TOMM_HIGH_PD_CFG.actuators["tomm_shoulder"].damping = 80.0
TOMM_HIGH_PD_CFG.actuators["tomm_forearm"].stiffness = 400.0
TOMM_HIGH_PD_CFG.actuators["tomm_forearm"].damping = 80.0
"""Configuration of Tomm robot with stiffer PD control.

This configuration is useful for task-space control using differential IK.
"""
