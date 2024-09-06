import torch
from dataclasses import dataclass


@dataclass
class SkinData:
    """Data container for the ray-cast sensor."""

    pos_w: torch.Tensor = None
    """Position of the skin cell origin in world frame.

    Shape is (N, 3), where N is the number of cells.
    """

    quat_w: torch.Tensor = None
    """Orientation of the skin cell origin in quaternion (w, x, y, z) in world frame.

    Shape is (N, 4), where N is the number of cells.
    """

    ray_hits_w: torch.Tensor = None
    """The ray hit positions in the world frame.

    Shape is (N, B, 3), where N is the number of sensors, B is the number of cells
    in the scan pattern per sensor.
    """

    proximity: torch.Tensor = None
    """The proximity sensor data in distance from skin cell origin along the normal.

    Shape is (N, B, 1), where N is the number of sensors, B is the number of cells.
    """

    net_forces_w: torch.Tensor = None
    """The net contact forces of each skin cell in world frame.

    Shape is (N, B, 3),  where N is the number of sensors, B is the number of cells.
    """
