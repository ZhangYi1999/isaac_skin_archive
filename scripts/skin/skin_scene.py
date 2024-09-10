import omni.isaac.lab.sim as sim_utils
from omni.isaac.lab.assets import AssetBaseCfg, RigidObjectCfg, ArticulationCfg
from omni.isaac.lab.scene import InteractiveSceneCfg
from omni.isaac.lab.utils import configclass
from omni.isaac.lab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg

from isaac_skin.sensors import SkinCfg
from isaac_skin.sim.spawners.meshes import MeshHexagonalPrismGroupCfg
from isaac_skin.sim.spawners.patterns import HivePatternCfg, FilePatternCfg
from isaac_skin_assets import TOMM_CFG
from isaac_skin.markers import RAY_CASTER_MARKER_CFG, CONTACT_MARKER_CFG


num_row = 8
num_col = 8


@configclass
class EvaluationSceneCfg(InteractiveSceneCfg):
    """Configuration for a cart-pole scene."""

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )

    # plane
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(1, 0, 0, 0)),
        spawn=GroundPlaneCfg(),
    )

    block = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Block",
        spawn=sim_utils.MeshCuboidCfg(
            size=(
                0.016,  # 0.016 * 2 * num_col,
                0.016,  # 0.016 * 2.5 * num_row,
                0.02,
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(density=10),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.2, 0.2)),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.08), rot=(1, 0, 0, 0)),
    )

    base = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Base",
        spawn=sim_utils.MeshCuboidCfg(
            size=(
                0.016 * num_row,
                0.016 * num_col,
                0.02,
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2, 0.2)),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.02), rot=(1, 0, 0, 0)),
    )

    # create a skin sensor
    skin = SkinCfg(
        prim_path="{ENV_REGEX_NS}/Base/CellularSkin",
        max_distance=0.1,
        mesh_prim_paths=["{ENV_REGEX_NS}/Block"],
        debug_vis=False,
        spawn=MeshHexagonalPrismGroupCfg(
            radius=0.016,
            height=0.001,
            pattern=HivePatternCfg(row=num_row, col=num_col, height=0.03, hexagon_radius=0.016),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
    )


@configclass
class TestSkinGenerationCfg(InteractiveSceneCfg):
    """Configuration for a cart-pole scene."""

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )

    # plane
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(1, 0, 0, 0)),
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
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.2, 0.2)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.6), rot=(1, 0, 0, 0)),
    )

    # create a skin sensor
    skin = SkinCfg(
        prim_path="{ENV_REGEX_NS}/HiveSkin",
        max_distance=0.1,
        mesh_prim_paths=["{ENV_REGEX_NS}/Block"],
        debug_vis=False,
        spawn=MeshHexagonalPrismGroupCfg(
            radius=0.1,
            height=0.01,
            pattern=HivePatternCfg(row=2, col=5, height=0.3, hexagon_radius=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
    )


@configclass
class TestSkinFromFileCfg(InteractiveSceneCfg):

    lazy_sensor_update = False
    """Configuration for a cart-pole scene."""

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )

    # plane
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(1, 0, 0, 0)),
        spawn=GroundPlaneCfg(),
    )

    block = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Block",
        spawn=sim_utils.MeshCuboidCfg(
            size=(
                0.3,
                0.3,
                0.5,
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.2, 0.2)),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.3, 0.15, 0.25), rot=(1, 0, 0, 0)),
    )

    # articulation
    robot = TOMM_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")  # type: ignore

    # create skin sensor
    # lower_left_skin = SkinCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/l_upper_arm_link/skin",
    #     max_distance=0.1,
    #     mesh_prim_paths=["{ENV_REGEX_NS}/Block"],
    #     debug_vis=False,
    #     spawn=MeshHexagonalPrismGroupCfg(
    #         radius=0.015,
    #         height=0.001,
    #         pattern=FilePatternCfg(config_file_path="./resources/usd/skin/left_arm/lower_left.xml"),
    #         rigid_props=sim_utils.RigidBodyPropertiesCfg(),
    #         collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
    #         physics_material=sim_utils.RigidBodyMaterialCfg(),
    #         visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.6, 0.3)),
    #     ),
    # )

    # upper_left_skin = SkinCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/l_forearm_link/skin",
    #     max_distance=0.1,
    #     mesh_prim_paths=["{ENV_REGEX_NS}/Block"],
    #     debug_vis=False,
    #     spawn=MeshHexagonalPrismGroupCfg(
    #         radius=0.015,
    #         height=0.001,
    #         pattern=FilePatternCfg(config_file_path="./resources/usd/skin/left_arm/upper_left.xml"),
    #         collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
    #         physics_material=sim_utils.RigidBodyMaterialCfg(),
    #         visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.6, 0.3)),
    #     ),
    # )

    # left_block_skin = SkinCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/l_ee_link/skin",
    #     max_distance=0.1,
    #     mesh_prim_paths=["{ENV_REGEX_NS}/Block"],
    #     spawn=MeshHexagonalPrismGroupCfg(
    #         radius=0.015,
    #         height=0.001,
    #         pattern=FilePatternCfg(config_file_path="./resources/usd/skin/left_block/left_block.xml"),
    #         collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
    #         physics_material=sim_utils.RigidBodyMaterialCfg(),
    #         visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.6, 0.3)),
    #     ),
    #     debug_vis=True,
    #     ray_visualizer_cfg=RAY_CASTER_MARKER_CFG.replace(prim_path="/Visuals/raycaster_l_ee_link"),
    # )

    # lower_right_skin = SkinCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/r_upper_arm_link/skin",
    #     max_distance=0.1,
    #     mesh_prim_paths=["{ENV_REGEX_NS}/Block"],
    #     debug_vis=False,
    #     spawn=MeshHexagonalPrismGroupCfg(
    #         radius=0.015,
    #         height=0.0005,
    #         pattern=FilePatternCfg(config_file_path="./resources/usd/skin/right_arm/lower_right.xml"),
    #         collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
    #         physics_material=sim_utils.RigidBodyMaterialCfg(),
    #         visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.6, 0.3)),
    #     ),
    # )

    # upper_right_skin = SkinCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/r_forearm_link/skin",
    #     max_distance=0.1,
    #     mesh_prim_paths=["{ENV_REGEX_NS}/Block"],
    #     debug_vis=False,
    #     spawn=MeshHexagonalPrismGroupCfg(
    #         radius=0.015,
    #         height=0.001,
    #         pattern=FilePatternCfg(config_file_path="./resources/usd/skin/right_arm/upper_right.xml"),
    #         collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
    #         physics_material=sim_utils.RigidBodyMaterialCfg(),
    #         visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.6, 0.3)),
    #     ),
    # )

    right_block_skin = SkinCfg(
        prim_path="{ENV_REGEX_NS}/Robot/r_ee_link/skin",
        max_distance=0.1,
        mesh_prim_paths=["{ENV_REGEX_NS}/Block"],
        spawn=MeshHexagonalPrismGroupCfg(
            radius=0.015,
            height=0.001,
            pattern=FilePatternCfg(config_file_path="./resources/usd/skin/right_block/right_block.xml"),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            physics_material=sim_utils.RigidBodyMaterialCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.6, 0.3)),
        ),
        debug_vis=True,
        ray_visualizer_cfg=RAY_CASTER_MARKER_CFG.replace(prim_path="/Visuals/raycaster_r_ee_link"),
    )


@configclass
class StaticSkinCfg(InteractiveSceneCfg):

    lazy_sensor_update = False
    """Configuration for a cart-pole scene."""

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )

    # plane
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(1, 0, 0, 0)),
        spawn=GroundPlaneCfg(),
    )

    block = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Block",
        spawn=sim_utils.MeshCuboidCfg(
            size=(
                0.3,
                0.3,
                0.3,
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.2, 0.2)),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.3, 0.0, 0.15), rot=(1, 0, 0, 0)),
    )

    # articulation
    robot = TOMM_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")  # type: ignore

    # create skin sensor
    lower_left_skin = SkinCfg(
        prim_path="{ENV_REGEX_NS}/Robot/l_upper_arm_link/skin",
        max_distance=0.1,
        mesh_prim_paths=["{ENV_REGEX_NS}/Block"],
        debug_vis=False,
        spawn=MeshHexagonalPrismGroupCfg(
            radius=0.015,
            height=0.001,
            pattern=FilePatternCfg(config_file_path="./resources/usd/skin/left_arm/lower_left.xml"),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            physics_material=sim_utils.RigidBodyMaterialCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.6, 0.3)),
        ),
    )

    upper_left_skin = SkinCfg(
        prim_path="{ENV_REGEX_NS}/Robot/l_forearm_link/skin",
        max_distance=0.1,
        mesh_prim_paths=["{ENV_REGEX_NS}/Block"],
        debug_vis=False,
        spawn=MeshHexagonalPrismGroupCfg(
            radius=0.015,
            height=0.001,
            pattern=FilePatternCfg(config_file_path="./resources/usd/skin/left_arm/upper_left.xml"),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            physics_material=sim_utils.RigidBodyMaterialCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.6, 0.3)),
        ),
    )

    left_block_skin = SkinCfg(
        prim_path="{ENV_REGEX_NS}/Robot/l_ee_link/skin",
        max_distance=0.1,
        mesh_prim_paths=["{ENV_REGEX_NS}/Block"],
        spawn=MeshHexagonalPrismGroupCfg(
            radius=0.015,
            height=0.001,
            pattern=FilePatternCfg(config_file_path="./resources/usd/skin/left_block/left_block.xml"),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            physics_material=sim_utils.RigidBodyMaterialCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.6, 0.3)),
        ),
        debug_vis=False,
        ray_visualizer_cfg=RAY_CASTER_MARKER_CFG.replace(prim_path="/Visuals/raycaster_l_ee_link"),
    )

    lower_right_skin = SkinCfg(
        prim_path="{ENV_REGEX_NS}/Robot/r_upper_arm_link/skin",
        max_distance=0.1,
        mesh_prim_paths=["{ENV_REGEX_NS}/Block"],
        debug_vis=False,
        spawn=MeshHexagonalPrismGroupCfg(
            radius=0.015,
            height=0.0005,
            pattern=FilePatternCfg(config_file_path="./resources/usd/skin/right_arm/lower_right.xml"),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            physics_material=sim_utils.RigidBodyMaterialCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.6, 0.3)),
        ),
    )

    upper_right_skin = SkinCfg(
        prim_path="{ENV_REGEX_NS}/Robot/r_forearm_link/skin",
        max_distance=0.1,
        mesh_prim_paths=["{ENV_REGEX_NS}/Block"],
        debug_vis=False,
        spawn=MeshHexagonalPrismGroupCfg(
            radius=0.015,
            height=0.001,
            pattern=FilePatternCfg(config_file_path="./resources/usd/skin/right_arm/upper_right.xml"),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            physics_material=sim_utils.RigidBodyMaterialCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.6, 0.3)),
        ),
    )

    right_block_skin = SkinCfg(
        prim_path="{ENV_REGEX_NS}/Robot/r_ee_link/skin",
        max_distance=0.1,
        mesh_prim_paths=["{ENV_REGEX_NS}/Block"],
        spawn=MeshHexagonalPrismGroupCfg(
            radius=0.015,
            height=0.001,
            pattern=FilePatternCfg(config_file_path="./resources/usd/skin/right_block/right_block.xml"),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            physics_material=sim_utils.RigidBodyMaterialCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.6, 0.3)),
        ),
        debug_vis=False,
        ray_visualizer_cfg=RAY_CASTER_MARKER_CFG.replace(prim_path="/Visuals/raycaster_r_ee_link"),
    )
