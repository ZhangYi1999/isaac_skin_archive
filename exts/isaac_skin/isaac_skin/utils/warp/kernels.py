import warp as wp


@wp.kernel
def transform_mesh_kernel(
    transform: wp.transform,
    points: wp.array(dtype=wp.vec3),
    new_points: wp.array(dtype=wp.vec3),
):
    tid = wp.tid()

    new_points[tid] = wp.transform_point(transform, points[tid])


@wp.kernel
def transform_meshes_kernel(
    translations: wp.array(dtype=wp.vec3),
    orientations: wp.array(dtype=wp.vec4),
    points: wp.array(dtype=wp.vec3),
    new_points: wp.array(dtype=wp.vec3),
):
    tid = wp.tid()

    t = translations[tid]
    o = orientations[tid]

    p = wp.vec3(t[0], t[1], t[2])
    q = wp.quat(o[0], o[1], o[2], o[3])

    transform = wp.transform(p, q)

    new_points[tid] = wp.transform_point(transform, points[tid])


@wp.kernel
def raycast_mesh_kernel(
    num_ray_per_mesh: int,
    mesh_ids: wp.array(dtype=wp.uint64),
    ray_starts: wp.array(dtype=wp.vec3),
    ray_directions: wp.array(dtype=wp.vec3),
    ray_hits: wp.array(dtype=wp.vec3),
    ray_distance: wp.array(dtype=wp.float32),
    ray_normal: wp.array(dtype=wp.vec3),
    ray_face_id: wp.array(dtype=wp.int32),
    max_dist: float = 1e6,
    return_distance: int = False,
    return_normal: int = False,
    return_face_id: int = False,
):
    """Performs ray-casting against a mesh.

    This function performs ray-casting against the given mesh using the provided ray start positions
    and directions. The resulting ray hit positions are stored in the :obj:`ray_hits` array.

    Note that the `ray_starts`, `ray_directions`, and `ray_hits` arrays should have compatible shapes
    and data types to ensure proper execution. Additionally, they all must be in the same frame.

    The function utilizes the `mesh_query_ray` method from the `wp` module to perform the actual ray-casting
    operation. The maximum ray-cast distance is set to `1e6` units.

    Args:
        mesh: The input mesh. The ray-casting is performed against this mesh on the device specified by the
            `mesh`'s `device` attribute.
        ray_starts: The input ray start positions. Shape is (N, 3).
        ray_directions: The input ray directions. Shape is (N, 3).
        ray_hits: The output ray hit positions. Shape is (N, 3).
        ray_distance: The output ray hit distances. Shape is (N,), if `return_distance` is True. Otherwise,
            this array is not used.
        ray_normal: The output ray hit normals. Shape is (N, 3), if `return_normal` is True. Otherwise,
            this array is not used.
        ray_face_id: The output ray hit face ids. Shape is (N,), if `return_face_id` is True. Otherwise,
            this array is not used.
        max_dist: The maximum ray-cast distance. Defaults to 1e6.
        return_distance: Whether to return the ray hit distances. Defaults to False.
        return_normal: Whether to return the ray hit normals. Defaults to False`.
        return_face_id: Whether to return the ray hit face ids. Defaults to False.
    """
    # get the thread id
    tid = wp.tid()

    t = float(0.0)  # hit distance along ray
    u = float(0.0)  # hit face barycentric u
    v = float(0.0)  # hit face barycentric v
    sign = float(0.0)  # hit face sign
    n = wp.vec3()  # hit face normal
    f = int(0)  # hit face index

    current_id = int(tid / num_ray_per_mesh)

    # ray cast against the mesh and store the hit position
    hit_success = wp.mesh_query_ray(
        mesh_ids[current_id], ray_starts[tid], ray_directions[tid], max_dist, t, u, v, sign, n, f
    )
    # if the ray hit, store the hit data
    if hit_success:
        ray_hits[tid] = ray_starts[tid] + t * ray_directions[tid]
        if return_distance == 1:
            ray_distance[tid] = t
        if return_normal == 1:
            ray_normal[tid] = n
        if return_face_id == 1:
            ray_face_id[tid] = f


@wp.kernel
def find_minimum_distance_index(
    contact_points: wp.array(dtype=wp.vec3),
    cell_centroids: wp.array(dtype=wp.vec3),
    num_centroids: wp.int32,
    grid: wp.uint64,
    radius: wp.float32,
    dist_wp: wp.array(dtype=wp.float32),
):
    tid = wp.tid()

    contact_point = contact_points[tid]

    # Query neighbors within the given radius
    neighbors = wp.hash_grid_query(grid, contact_point, radius)

    for index in neighbors:

        cell_centroid = cell_centroids[index]

        dist_wp[index + tid * num_centroids] = wp.length(contact_point - cell_centroid)
