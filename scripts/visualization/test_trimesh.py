import trimesh
import numpy as np

radius = 1.6
height = 0.5

angle = np.linspace(0, 2 * np.pi, 7)[:-1]
points = np.column_stack((np.cos(angle), np.sin(angle))) * radius

vertices = np.vstack(
    [
        np.column_stack((points, np.zeros(6))),  # Bottom hexagon (z=0)
        np.column_stack((points, np.ones(6) * height)),  # Top hexagon (z=height)
    ]
)

# Define the faces of the hexagonal prism
faces = [
    # Side faces
    [0, 1, 7],
    [0, 7, 6],
    [1, 2, 8],
    [1, 8, 7],
    [2, 3, 9],
    [2, 9, 8],
    [3, 4, 10],
    [3, 10, 9],
    [4, 5, 11],
    [4, 11, 10],
    [5, 0, 6],
    [5, 6, 11],
    # Top faces
    [6, 7, 8],
    [6, 8, 9],
    [6, 9, 10],
    [6, 10, 11],
    # Bottom faces (reversing vertex order for correct orientation)
    [0, 2, 1],
    [0, 3, 2],
    [0, 4, 3],
    [0, 5, 4],
]

# Extrude the hexagon to create a prism
prism = trimesh.Trimesh(vertices=vertices, faces=faces)
# prism.show()
# prism.export("./doc/hexagon_prism.stl")
scene = prism.scene()
scene.show(flags={"wireframe": True})
