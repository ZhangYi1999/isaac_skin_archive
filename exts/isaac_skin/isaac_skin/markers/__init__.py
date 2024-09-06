import omni.isaac.lab.sim as sim_utils
from omni.isaac.lab.markers.visualization_markers import VisualizationMarkersCfg
from omni.isaac.lab.utils.assets import ISAAC_NUCLEUS_DIR

from isaac_skin.sim import MeshHexagonalPrismCfg

##
# Sensors.
##

RAY_CASTER_MARKER_CFG = VisualizationMarkersCfg(
    markers={
        "hit": sim_utils.CylinderCfg(
            radius=0.005,
            height=0.01,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 1.0, 0.0)),
        ),
    },
)
"""Configuration for the ray-caster marker."""

CONTACT_MARKER_CFG = VisualizationMarkersCfg(
    markers={
        "in_contact": MeshHexagonalPrismCfg(
            radius=0.008,
            height=0.002,
            visual_material=sim_utils.PreviewSurfaceCfg(emissive_color=(0.0, 1.0, 0.0)),
        ),
        "no_contact": MeshHexagonalPrismCfg(
            radius=0.008,
            height=0.002,
            visual_material=sim_utils.PreviewSurfaceCfg(emissive_color=(0.0, 0.0, 1.0)),
        ),
    },
)
"""Configuration for the ray-caster marker."""
