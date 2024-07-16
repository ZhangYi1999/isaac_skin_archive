import omni.isaac.lab.sim as sim_utils
from omni.isaac.lab.assets import AssetBaseCfg, RigidObjectCfg
from omni.isaac.lab.scene import InteractiveSceneCfg
from omni.isaac.lab.sensors.ray_caster import RayCasterCfg, patterns
from omni.isaac.lab.sensors import ContactSensorCfg
from omni.isaac.lab.utils import configclass
from omni.isaac.lab_assets import UR10_CFG  # isort:skip
from omni.isaac.lab.utils.assets import ISAAC_NUCLEUS_DIR


from omni.isaac.lab_assets import UR10_CFG  # isort:skip


@configclass
class TommManipulationScene(InteractiveSceneCfg):
    """Configuration for a Tomm scene."""

    robot = UR10_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")  # type: ignore
