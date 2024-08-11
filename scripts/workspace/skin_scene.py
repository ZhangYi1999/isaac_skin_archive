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

    # articulation
    robot = TOMM_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")  # type: ignore

    # create a skin sensor
    # lower_left_skin = SkinCfg(
    #     prim_path="/World/Skin_lower_left",
    #     attached_mesh_prim_path="{ENV_REGEX_NS}/Robot",
    #     config_file_path="./resources/tomm/skin/left_arm/lower_left.xml",
    # )

    upper_left_skin = SkinCfg(
        prim_path="/World/Skin_upper_left",
        attached_mesh_prim_path="{ENV_REGEX_NS}/Robot",
        config_file_path="./resources/tomm/skin/left_arm/upper_left.xml",
    )

    # left_block_skin = SkinCfg(
    #     prim_path="/World/Skin_left_block",
    #     attached_mesh_prim_path="{ENV_REGEX_NS}/Robot",
    #     config_file_path="./resources/tomm/skin/left_block/left_block.xml",
    # )

    # lower_right_skin = SkinCfg(
    #     prim_path="/World/Skin_lower_right",
    #     attached_mesh_prim_path="{ENV_REGEX_NS}/Robot",
    #     config_file_path="./resources/tomm/skin/right_arm/lower_right.xml",
    # )

    # upper_right_skin = SkinCfg(
    #     prim_path="/World/Skin_upper_right",
    #     attached_mesh_prim_path="{ENV_REGEX_NS}/Robot",
    #     config_file_path="./resources/tomm/skin/right_arm/upper_right.xml",
    # )

    # right_block_skin = SkinCfg(
    #     prim_path="/World/Skin_right_block",
    #     attached_mesh_prim_path="{ENV_REGEX_NS}/Robot",
    #     config_file_path="./resources/tomm/skin/right_block/right_block.xml",
    # )
