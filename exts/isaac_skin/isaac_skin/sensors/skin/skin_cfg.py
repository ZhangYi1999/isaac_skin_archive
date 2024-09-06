"""Configuration for the skin sensor."""

from dataclasses import MISSING

from omni.isaac.lab.markers import VisualizationMarkersCfg
from omni.isaac.lab.utils import configclass

from omni.isaac.lab.sensors.sensor_base_cfg import SensorBaseCfg
from omni.isaac.lab.sensors.ray_caster.patterns import PatternBaseCfg
from .skin import Skin

from isaac_skin.markers import RAY_CASTER_MARKER_CFG, CONTACT_MARKER_CFG
from isaac_skin.sim import MeshHexagonalPrismGroupCfg


@configclass
class SkinCfg(SensorBaseCfg):
    """Configuration for the ray-cast sensor."""

    @configclass
    class OffsetCfg:
        """The offset pose of the sensor's frame from the sensor's parent frame."""

        pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
        """Translation w.r.t. the parent frame. Defaults to (0.0, 0.0, 0.0)."""
        rot: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
        """Quaternion rotation (w, x, y, z) w.r.t. the parent frame. Defaults to (1.0, 0.0, 0.0, 0.0)."""

    class_type: type = Skin
    """Type of class, set as Skin."""

    max_distance: float = 1e6
    """Maximum distance (in meters) from the sensor to ray cast to. Defaults to 1e6."""

    mesh_prim_paths: list[str] = MISSING
    """The list of mesh primitive paths to ray cast against.

    Note:
        Currently, only a single static mesh is supported. We are working on supporting multiple
        static meshes and dynamic meshes.
    """

    history_length: int = 5

    spawn: MeshHexagonalPrismGroupCfg | None = None
    """Spawn configuration for the skin. Defaults to None."""

    ray_visualizer_cfg: VisualizationMarkersCfg = RAY_CASTER_MARKER_CFG.replace(prim_path="/Visuals/RayCaster")
    """The configuration object for the visualization markers. Defaults to RAY_CASTER_MARKER_CFG.

    Note:
        This attribute is only used when debug visualization is enabled.
    """

    contact_visualizer_cfg: VisualizationMarkersCfg = CONTACT_MARKER_CFG.replace(prim_path="/Visuals/Contact")

    debug_vis: bool = True
