import xml.etree.ElementTree as ET
import torch

config_file_path = "/home/yi/Isaac_Sim_Simulation/isaac_skin_simulation/resources/tomm/skin/left_arm/lower_left.xml"

root = ET.parse(config_file_path)


# Function to extract matrix elements
def extract_matrix(matrix_element):
    rows = int(matrix_element.get("rows"))
    cols = int(matrix_element.get("cols"))
    matrix = torch.zeros((rows, cols))

    for element in matrix_element.findall("element"):
        row = int(element.get("row"))
        col = int(element.get("col"))
        value = float(element.text)
        matrix[row, col] = value

    return matrix


# Get baseFrame of patchExtrinsics
patch_extrinsics = root.find(".//patchExtrinsics")
base_frame = patch_extrinsics.get("baseFrame")

print(base_frame)

# Get tf_rootCell_base position and rotation as np.ndarray
tf_rootCell_base = root.find(".//tf_rootCell_base")
root_pos_matrix = extract_matrix(tf_rootCell_base.find(".//pos/matrix"))
root_rot_matrix = extract_matrix(tf_rootCell_base.find(".//rot/matrix"))

# Print tf_rootCell_base position and rotation matrices
print("tf_rootCell_base position matrix:")
print(root_pos_matrix)

print("\ntf_rootCell_base rotation matrix:")
print(root_rot_matrix)

# Extract each cell's id, position, and rotation
cells = []
for cell in root.findall(".//cell"):
    cell_id = cell.get("id")
    pos_matrix = extract_matrix(cell.find(".//pos/matrix"))
    rot_matrix = extract_matrix(cell.find(".//rot/matrix"))
    cells.append({"id": cell_id, "pos": pos_matrix, "rot": rot_matrix})

# # Print each cell's data
# for cell in cells:
#     print(f"\nCell ID: {cell['id']}")
#     print("Position matrix:")
#     print(cell["pos"])
#     print("Rotation matrix:")
#     print(cell["rot"])
