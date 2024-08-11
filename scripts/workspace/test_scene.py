import omni.isaac.lab.sim as sim_utils
from omni.isaac.lab.assets import AssetBaseCfg, RigidObjectCfg
from omni.isaac.lab.scene import InteractiveSceneCfg
from omni.isaac.lab.sensors.ray_caster import RayCasterCfg, patterns
from omni.isaac.lab.sensors import ContactSensorCfg
from omni.isaac.lab.utils import configclass
from omni.isaac.lab_assets import UR10_CFG  # isort:skip
from omni.isaac.lab.utils.assets import ISAAC_NUCLEUS_DIR
from isaac_skin.sensors import CirclePatternCfg
from isaac_skin.sensors import SkinRayCasterCfg


@configclass
class TestRobotRaycastSceneCfg(InteractiveSceneCfg):
    """Configuration for a cart-pole scene."""

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )

    floor = AssetBaseCfg(
        prim_path="/World/floor",
        spawn=sim_utils.UsdFileCfg(usd_path="/home/yi/Isaac_Sim_Simulation/isaacsim_workspace/floor.usd"),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0, 0.0), rot=(1, 0, 0, 0)),
    )

    # articulation
    robot = UR10_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")  # type: ignore

    # Create a ray-caster sensor
    ray_caster = SkinRayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/forearm_link/cylinder_0",
        update_period=0.02,
        pattern_cfg=CirclePatternCfg(radius=0.1, num_rays=10),
        attach_yaw_only=False,
        debug_vis=True,
        max_distance=5.0,
        mesh_prim_paths=["/World/floor"],
    )


@configclass
class TestContactSceneCfg(InteractiveSceneCfg):
    # ground plane
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
    )
    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )

    table = AssetBaseCfg(
        prim_path="/World/Table",
        spawn=sim_utils.CuboidCfg(
            size=(3.0, 3.0, 0.2),
            # rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0,kinematic_enabled=False),
            # mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            physics_material=sim_utils.RigidBodyMaterialCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.5)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, 0.25), rot=(1, 0, 0, 0)),
    )

    ball = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/ball",
        spawn=sim_utils.CuboidCfg(
            size=(0.3, 0.3, 0.3),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            physics_material=sim_utils.RigidBodyMaterialCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.5)),
            activate_contact_sensors=True,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, 2.5), rot=(1, 0, 0, 0)),
    )

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/ball",
        update_period=0.0,
        history_length=6,
        debug_vis=True,
        filter_prim_paths_expr=["/World/Table"],
    )


@configclass
class TestStaticRaycastSceneCfg(InteractiveSceneCfg):
    """Configuration for a cart-pole scene."""

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )

    # block = AssetBaseCfg(
    #     prim_path="{ENV_REGEX_NS}/Block",
    #     spawn=sim_utils.UsdFileCfg(usd_path="/home/yi/Isaac_Sim_Simulation/isaacsim_workspace/cube.usd"),
    #     init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0, 0.0), rot=(1, 0, 0, 0)),
    # )

    # ground plane
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
    )

    # articulation
    cone = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cone",
        spawn=sim_utils.ConeCfg(
            radius=0.1,
            height=0.2,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0), metallic=0.2),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0, 0, 2.0)),
    )

    # Create a ray-caster sensor
    ray_caster = SkinRayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Cone",
        update_period=0.02,
        pattern_cfg=CirclePatternCfg(radius=0.1, num_rays=10),
        attach_yaw_only=False,
        debug_vis=True,
        max_distance=5.0,
        mesh_prim_paths=["/World/defaultGroundPlane"],
    )
