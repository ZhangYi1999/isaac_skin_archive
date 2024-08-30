from __future__ import annotations

import functools
import inspect
import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import carb
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, Usd
import omni.isaac.core.utils.stage as stage_utils
import omni.isaac.core.utils.prims as prim_utils
import omni.kit.commands
from omni.isaac.cloner import Cloner
from pxr import PhysxSchema, Sdf, Semantics, Usd, UsdGeom, UsdPhysics, UsdShade
from omni.isaac.core.utils.stage import get_current_stage
from omni.isaac.lab.sim.utils import find_matching_prim_paths

if TYPE_CHECKING:
    from .spawners.spawner_cfg import SpawnerCfg


def skin_clone(func: Callable) -> Callable:
    """Decorator for cloning a skin prim based on matching prim paths of the prim's parent.

    Mimic the function clone in IsaacLab
    """

    @functools.wraps(func)
    def wrapper(prim_path: str | Sdf.Path, cfg: SpawnerCfg, *args, **kwargs):
        # cast prim_path to str type in case its an Sdf.Path
        prim_path = str(prim_path)
        # check prim path is global
        if not prim_path.startswith("/"):
            raise ValueError(f"Prim path '{prim_path}' is not global. It must start with '/'.")
        # resolve: {SPAWN_NS}/AssetName
        # note: this assumes that the spawn namespace already exists in the stage
        root_path, asset_path = prim_path.rsplit("/", 1)
        # check if input is a regex expression
        # note: a valid prim path can only contain alphanumeric characters, underscores, and forward slashes
        is_regex_expression = re.match(r"^[a-zA-Z0-9/_]+$", root_path) is None

        # resolve matching prims for source prim path expression
        if is_regex_expression and root_path != "":
            source_prim_paths = find_matching_prim_paths(root_path)
            # if no matching prims are found, raise an error
            if len(source_prim_paths) == 0:
                raise RuntimeError(
                    f"Unable to find source prim path: '{root_path}'. Please create the prim before spawning."
                )
        else:
            source_prim_paths = [root_path]

        # resolve prim paths for spawning and cloning
        prim_paths = [f"{source_prim_path}/{asset_path}" for source_prim_path in source_prim_paths]
        # spawn single instance
        prim = func(prim_paths[0], cfg, *args, **kwargs)
        # set the prim visibility
        if hasattr(cfg, "visible"):
            imageable = UsdGeom.Imageable(prim)
            if cfg.visible:
                imageable.MakeVisible()
            else:
                imageable.MakeInvisible()
        # set the semantic annotations
        if hasattr(cfg, "semantic_tags") and cfg.semantic_tags is not None:
            # note: taken from replicator scripts.utils.utils.py
            for semantic_type, semantic_value in cfg.semantic_tags:
                # deal with spaces by replacing them with underscores
                semantic_type_sanitized = semantic_type.replace(" ", "_")
                semantic_value_sanitized = semantic_value.replace(" ", "_")
                # set the semantic API for the instance
                instance_name = f"{semantic_type_sanitized}_{semantic_value_sanitized}"
                sem = Semantics.SemanticsAPI.Apply(prim, instance_name)
                # create semantic type and data attributes
                sem.CreateSemanticTypeAttr()
                sem.CreateSemanticDataAttr()
                sem.GetSemanticTypeAttr().Set(semantic_type)
                sem.GetSemanticDataAttr().Set(semantic_value)
        # clone asset using cloner API
        if len(prim_paths) > 1:
            cloner = Cloner()
            # clone the prim
            cloner.clone(prim_paths[0], prim_paths[1:], replicate_physics=False, copy_from_source=cfg.copy_from_source)

        # if cfg.attached_mesh is not None:

        #     attached_mesh_path_template = cfg.attached_mesh.format(ENV_REGEX_NS="/World/envs/env_.*")

        #     attached_mesh_paths = find_matching_prim_paths(attached_mesh_path_template)

        #     root_translation, root_orientation, _ = cfg.pattern.func(cfg.pattern)

        #     for prim_path, attached_mesh_path in zip(prim_paths, attached_mesh_paths):

        #         attached_prim = prim_utils.get_prim_at_path(attached_mesh_path)

        #         attached_prim_translation = attached_prim.GetAttribute("xformOp:translate").Get()

        #         new_root_prim_translation = attached_prim_translation + root_translation

        #         root_prim = prim_utils.get_prim_at_path(prim_path)

        #         root_prim.GetAttribute("xformOp:translate").Set(
        #             Gf.Vec3f(new_root_prim_translation[0], new_root_prim_translation[1], new_root_prim_translation[2])
        #         )

        # return the source prim
        return prim

    return wrapper
