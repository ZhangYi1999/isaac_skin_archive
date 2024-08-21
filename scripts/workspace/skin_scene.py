import omni.isaac.lab.sim as sim_utils
from omni.isaac.lab.assets import AssetBaseCfg, RigidObjectCfg
from omni.isaac.lab.scene import InteractiveSceneCfg
from omni.isaac.lab.sensors.ray_caster import RayCasterCfg, patterns
from omni.isaac.lab.sensors import ContactSensorCfg
from omni.isaac.lab.utils import configclass
from omni.isaac.lab_assets import UR10_CFG  # isort:skip
from omni.isaac.lab.utils.assets import ISAAC_NUCLEUS_DIR
from omni.isaac.lab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg
from isaac_skin.sensors import SkinCfg
from isaac_skin_assets import TOMM_CFG


@configclass
class TestSkinSceneCfg(InteractiveSceneCfg):
    """Configuration for a cart-pole scene."""

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )

    # plane
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0, 0, 0]),
        spawn=GroundPlaneCfg(),
    )

    block = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Block",
        spawn=sim_utils.MeshCuboidCfg(
            size=(
                0.3,
                0.3,
                0.3,
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0, kinematic_enabled=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            physics_material=sim_utils.RigidBodyMaterialCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2, 0.2)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.3, 0.0, 0.15), rot=(1, 0, 0, 0)),
    )

    # articulation
    robot = TOMM_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot", init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.1), rot=(1, 0, 0, 0))
    )  # type: ignore

    # create a skin sensor
    # lower_left_skin = SkinCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/skin_lower_left",
    #     attached_robot_path="{ENV_REGEX_NS}/Robot",
    #     config_file_path="./resources/usd/skin/left_arm/lower_left.xml",
    #     target_mesh_prim_paths=["{ENV_REGEX_NS}/Block/geometry/mesh"],
    #     max_distance=0.1,
    #     debug_vis=False,
    # )

    # upper_left_skin = SkinCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/skin_upper_left",
    #     attached_robot_path="{ENV_REGEX_NS}/Robot",
    #     config_file_path="./resources/usd/skin/left_arm/upper_left.xml",
    #     target_mesh_prim_paths=["{ENV_REGEX_NS}/Block/geometry/mesh"],
    #     max_distance=0.1,
    #     debug_vis=False,
    # )

    # hand_left_skin = SkinCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/skin_hand_left",
    #     attached_robot_path="{ENV_REGEX_NS}/Robot",
    #     config_file_path="./resources/usd/skin/left_block/left_block.xml",
    #     target_mesh_prim_paths=["{ENV_REGEX_NS}/Block/geometry/mesh"],
    #     max_distance=0.1,
    #     debug_vis=False,
    # )

    # lower_right_skin = SkinCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/skin_lower_right",
    #     attached_robot_path="{ENV_REGEX_NS}/Robot",
    #     config_file_path="./resources/usd/skin/right_arm/lower_right.xml",
    #     target_mesh_prim_paths=["{ENV_REGEX_NS}/Block/geometry/mesh"],
    #     max_distance=0.1,
    #     debug_vis=False,
    # )

    # upper_right_skin = SkinCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/skin_upper_right",
    #     attached_robot_path="{ENV_REGEX_NS}/Robot",
    #     config_file_path="./resources/usd/skin/right_arm/upper_right.xml",
    #     target_mesh_prim_paths=["{ENV_REGEX_NS}/Block/geometry/mesh"],
    #     max_distance=0.1,
    #     debug_vis=False,
    # )

    hand_right_skin = SkinCfg(
        prim_path="{ENV_REGEX_NS}/Robot/skin_hand_right",
        attached_robot_path="{ENV_REGEX_NS}/Robot",
        config_file_path="./resources/usd/skin/right_block/right_block.xml",
        target_mesh_prim_paths=["{ENV_REGEX_NS}/Block/geometry/mesh"],
        max_distance=0.1,
        debug_vis=False,
    )
