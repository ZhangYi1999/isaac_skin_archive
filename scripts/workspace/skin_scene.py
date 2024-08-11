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
    skin = SkinCfg(
        prim_path="/World/Skin",
        attached_mesh_prim_path="{ENV_REGEX_NS}/Robot",
        config_file_path="/home/yi/Isaac_Sim_Simulation/isaac_skin_simulation/resources/tomm/skin/left_arm/lower_left.xml",
    )
