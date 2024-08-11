# Mimic from Franka tomm config


import omni.isaac.lab.sim as sim_utils
from omni.isaac.lab.actuators import ImplicitActuatorCfg
from omni.isaac.lab.assets.articulation import ArticulationCfg
from omni.isaac.lab.utils.assets import ISAACLAB_NUCLEUS_DIR

##
# Configuration
##

TOMM_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path="./resources/usd/from_urdf/tomm.usd",
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=0
        ),
        # collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0, 0, 0.5),
        joint_pos={
            "l_shoulder_pan_joint": 1.97,
            "r_shoulder_pan_joint": -1.97,
            ".*_shoulder_lift_joint": -1.50,
            "l_elbow_joint": -1.57,
            "r_elbow_joint": 1.57,
            ".*_wrist_1_joint": -1.57,
            ".*_wrist_[2-3]_joint": 0.0,
        },
    ),
    actuators={
        "tomm_shoulder": ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_.*_joint"],
            effort_limit=87.0,
            velocity_limit=2.175,
            stiffness=1e6,
            damping=0.0,
        ),
        "tomm_forearm": ImplicitActuatorCfg(
            joint_names_expr=[".*_elbow_joint"],
            effort_limit=12.0,
            velocity_limit=2.61,
            stiffness=1e6,
            damping=0.0,
        ),
        "tomm_hand": ImplicitActuatorCfg(
            joint_names_expr=[".*_wrist_.*_joint"],
            effort_limit=200.0,
            velocity_limit=0.2,
            stiffness=1e6,
            damping=0.0,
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
