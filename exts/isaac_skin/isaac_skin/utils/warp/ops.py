import warp as wp
import numpy as np
import torch

from . import kernels

from omni.isaac.lab.utils.math import euler_xyz_from_quat, convert_quat


def transform_mesh(mesh: wp.Mesh, xform):
    translation = xform[0][0]
    quaternion = xform[1][0]

    rotation = euler_xyz_from_quat(xform[1])
    # print(f"x: {rotation[0][0]:.2f} y: {rotation[1][0]:.2f} z: {rotation[2][0]:.2f}")

    quaternion_xyzw = convert_quat(quaternion)

    p = wp.vec3(translation[0], translation[1], translation[2])
    q = wp.quat(quaternion_xyzw[0], quaternion_xyzw[1], quaternion_xyzw[2], quaternion_xyzw[3])

    transform = wp.transform(p, q)

    points = mesh.points
    indices = mesh.indices

    new_points = wp.empty_like(points)

    num_points = len(points)

    wp.launch(
        kernel=kernels.transform_mesh_kernel,
        dim=num_points,
        inputs=[transform, points, new_points],
        device=mesh.device,
    )

    return wp.Mesh(points=new_points, indices=indices)


def transform_meshes(points, translations, orientations, new_meshes):

    translations_repeat = translations.repeat_interleave(8, dim=0)

    translations_wp = wp.from_torch(translations_repeat, dtype=wp.vec3)

    orientations_repeat = orientations.repeat_interleave(8, dim=0)

    orientations_wp = wp.from_torch(orientations_repeat, dtype=wp.vec4)

    points_wp = wp.from_torch(points, dtype=wp.vec3)
    new_points = points.clone()
    new_points_wp = wp.from_torch(new_points, dtype=wp.vec3)
    num_points = points.size(dim=0)

    wp.launch(
        kernel=kernels.transform_meshes_kernel,
        dim=num_points,
        inputs=[translations_wp, orientations_wp, points_wp, new_points_wp],
        device="cuda:0",
    )

    new_points_per_mesh = new_points.view(-1, 8, 3)

    mesh_ids = []

    for i, new_mesh in enumerate(new_meshes):
        new_mesh.points = wp.from_torch(new_points_per_mesh[i], dtype=wp.vec3)
        mesh_ids.append(new_mesh.id)

    return mesh_ids


def raycast_mesh(
    ray_starts: torch.Tensor,
    ray_directions: torch.Tensor,
    mesh_ids: list[int],
    mesh_device,
    max_dist: float = 1e6,
    return_distance: bool = False,
    return_normal: bool = False,
    return_face_id: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Performs ray-casting against a mesh.

    Note that the `ray_starts` and `ray_directions`, and `ray_hits` should have compatible shapes
    and data types to ensure proper execution. Additionally, they all must be in the same frame.

    Args:
        ray_starts: The starting position of the rays. Shape (N, 3).
        ray_directions: The ray directions for each ray. Shape (N, 3).
        mesh: The warp mesh to ray-cast against.
        max_dist: The maximum distance to ray-cast. Defaults to 1e6.
        return_distance: Whether to return the distance of the ray until it hits the mesh. Defaults to False.
        return_normal: Whether to return the normal of the mesh face the ray hits. Defaults to False.
        return_face_id: Whether to return the face id of the mesh face the ray hits. Defaults to False.

    Returns:
        The ray hit position. Shape (N, 3).
            The returned tensor contains :obj:`float('inf')` for missed hits.
        The ray hit distance. Shape (N,).
            Will only return if :attr:`return_distance` is True, else returns None.
            The returned tensor contains :obj:`float('inf')` for missed hits.
        The ray hit normal. Shape (N, 3).
            Will only return if :attr:`return_normal` is True else returns None.
            The returned tensor contains :obj:`float('inf')` for missed hits.
        The ray hit face id. Shape (N,).
            Will only return if :attr:`return_face_id` is True else returns None.
            The returned tensor contains :obj:`int(-1)` for missed hits.
    """
    # extract device and shape information
    shape = ray_starts.shape
    device = ray_starts.device
    # device of the mesh
    torch_device = wp.device_to_torch(mesh_device)
    # reshape the tensors
    ray_starts = ray_starts.to(torch_device).view(-1, 3).contiguous()
    ray_directions = ray_directions.to(torch_device).view(-1, 3).contiguous()
    num_rays = ray_starts.shape[0]
    # create output tensor for the ray hits
    ray_hits = torch.full((num_rays, 3), float("inf"), device=torch_device).contiguous()

    # map the memory to warp arrays
    ray_starts_wp = wp.from_torch(ray_starts, dtype=wp.vec3)
    ray_directions_wp = wp.from_torch(ray_directions, dtype=wp.vec3)
    ray_hits_wp = wp.from_torch(ray_hits, dtype=wp.vec3)

    if return_distance:
        ray_distance = torch.full((num_rays,), float("inf"), device=torch_device).contiguous()
        ray_distance_wp = wp.from_torch(ray_distance, dtype=wp.float32)
    else:
        ray_distance = None
        ray_distance_wp = wp.empty((1,), dtype=wp.float32, device=torch_device)

    if return_normal:
        ray_normal = torch.full((num_rays, 3), float("inf"), device=torch_device).contiguous()
        ray_normal_wp = wp.from_torch(ray_normal, dtype=wp.vec3)
    else:
        ray_normal = None
        ray_normal_wp = wp.empty((1,), dtype=wp.vec3, device=torch_device)

    if return_face_id:
        ray_face_id = torch.ones((num_rays,), dtype=torch.int32, device=torch_device).contiguous() * (-1)
        ray_face_id_wp = wp.from_torch(ray_face_id, dtype=wp.int32)
    else:
        ray_face_id = None
        ray_face_id_wp = wp.empty((1,), dtype=wp.int32, device=torch_device)

    num_mesh = len(mesh_ids)

    num_ray_per_mesh = int(num_rays / num_mesh)
    mesh_id_array = wp.array(mesh_ids, dtype=wp.uint64)

    # launch the warp kernel
    wp.launch(
        kernel=kernels.raycast_mesh_kernel,
        dim=num_rays,
        inputs=[
            num_ray_per_mesh,
            mesh_id_array,
            ray_starts_wp,
            ray_directions_wp,
            ray_hits_wp,
            ray_distance_wp,
            ray_normal_wp,
            ray_face_id_wp,
            float(max_dist),
            int(return_distance),
            int(return_normal),
            int(return_face_id),
        ],
        device=mesh_device,
    )
    # NOTE: Synchronize is not needed anymore, but we keep it for now. Check with @dhoeller.
    wp.synchronize()

    if return_distance:
        ray_distance = ray_distance.to(device).view(shape[0], shape[1])
    if return_normal:
        ray_normal = ray_normal.to(device).view(shape)
    if return_face_id:
        ray_face_id = ray_face_id.to(device).view(shape[0], shape[1])

    return ray_hits.to(device).view(shape), ray_distance, ray_normal, ray_face_id


def get_cell_index(
    contact_positions: torch.Tensor,
    cell_centroids: torch.Tensor,
    grid_id: wp.int32,
    search_radius: float,
    device: str,
):

    num_contacts = contact_positions.size(dim=0)
    num_centroids = cell_centroids.size(dim=0)

    torch.set_printoptions(sci_mode=False, precision=4)

    contact_positions_wp = wp.from_torch(contact_positions, dtype=wp.vec3)
    cell_centroids_wp = wp.from_torch(cell_centroids, dtype=wp.vec3)

    distance = torch.ones((num_contacts * num_centroids), dtype=torch.float32, device=device).contiguous() * torch.inf
    distance_wp = wp.from_torch(distance, dtype=wp.float32)

    wp.launch(
        kernel=kernels.find_minimum_distance_index,
        dim=num_contacts,
        inputs=[contact_positions_wp, cell_centroids_wp, num_centroids, grid_id, search_radius, distance_wp],
        device=device,
    )

    distance_matrix = distance.contiguous().view(num_contacts, num_centroids)

    cell_index = torch.argmin(distance_matrix, dim=1)

    return cell_index


def transform_contact_points(points: torch.tensor, xform):

    translation = xform[0][0]
    quaternion = xform[1][0]

    # rotation = euler_xyz_from_quat(xform[1])

    quaternion_xyzw = convert_quat(quaternion)

    p = wp.vec3(translation[0], translation[1], translation[2])
    q = wp.quat(quaternion_xyzw[0], quaternion_xyzw[1], quaternion_xyzw[2], quaternion_xyzw[3])

    transform = wp.transform(p, q)

    num_points = points.size(dim=0)

    points_wp = wp.from_torch(points, dtype=wp.vec3)

    new_points = torch.zeros_like(points)

    new_points_wp = wp.from_torch(new_points, dtype=wp.vec3)

    wp.launch(
        kernel=kernels.transform_mesh_kernel,
        dim=num_points,
        inputs=[transform, points_wp, new_points_wp],
        device="cuda:0",
    )

    return new_points
