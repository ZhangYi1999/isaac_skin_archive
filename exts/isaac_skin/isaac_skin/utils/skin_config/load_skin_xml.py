import xml.etree.ElementTree as ET
import numpy as np


# Function to extract matrix elements
def extract_matrix(matrix_element):
    rows = int(matrix_element.get("rows"))
    cols = int(matrix_element.get("cols"))
    matrix = np.zeros((rows, cols))

    for element in matrix_element.findall("element"):
        row = int(element.get("row"))
        col = int(element.get("col"))
        value = float(element.text)
        matrix[row, col] = value

    return matrix


def load_skin_xml(config_file_path: str):
    root = ET.parse(config_file_path)

    # Get baseFrame of patchExtrinsics
    patch_extrinsics = root.find(".//patchExtrinsics")
    base_frame = patch_extrinsics.get("baseFrame")

    # Get tf_rootCell_base position and rotation as np.ndarray
    tf_rootCell_base = root.find(".//tf_rootCell_base")
    root_pos_matrix = extract_matrix(tf_rootCell_base.find(".//pos/matrix"))
    root_rot_matrix = extract_matrix(tf_rootCell_base.find(".//rot/matrix"))

    # Extract each cell's id, position, and rotation
    cells = []
    for cell in root.findall(".//cell"):
        cell_id = cell.get("id")
        pos_matrix = extract_matrix(cell.find(".//pos/matrix"))
        rot_matrix = extract_matrix(cell.find(".//rot/matrix"))
        cells.append({"id": cell_id, "pos": pos_matrix, "rot": rot_matrix})

    return base_frame, root_pos_matrix, root_rot_matrix, cells
