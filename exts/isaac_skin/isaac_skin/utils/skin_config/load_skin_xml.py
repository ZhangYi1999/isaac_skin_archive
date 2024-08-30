import xml.etree.ElementTree as ET
import torch

import numpy as np

from omni.isaac.core.utils.torch import rot_matrices_to_quats

import omni.isaac.core.utils.numpy as numpy_util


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


def load_skin_xml(config_file_path: str):
    root = ET.parse(config_file_path)

    # Get baseFrame of patchExtrinsics
    patch_extrinsics = root.find(".//patchExtrinsics")
    base_frame = patch_extrinsics.get("baseFrame")

    # Get tf_rootCell_base position and rotation as np.ndarray
    tf_rootCell_base = root.find(".//tf_rootCell_base")
    root_pos_matrix = extract_matrix(tf_rootCell_base.find(".//pos/matrix")).view(1, -1)
    root_rot_matrix = extract_matrix(tf_rootCell_base.find(".//rot/matrix"))

    root_quat = rot_matrices_to_quats(root_rot_matrix)

    # Extract each cell's id, position, and rotation
    cells = []
    for cell in root.findall(".//cell"):
        cell_id = cell.get("id")
        pos_matrix = extract_matrix(cell.find(".//pos/matrix"))
        rot_matrix = extract_matrix(cell.find(".//rot/matrix"))
        cells.append({"id": cell_id, "pos": pos_matrix.view(1, -1), "quat": rot_matrices_to_quats(rot_matrix)})

    return base_frame, root_pos_matrix, root_quat, cells


def get_tranlation_tuple_from_xml(translation_matrix):
    translation_templist = [0.0, 0.0, 0.0]

    for element in translation_matrix.findall("element"):
        row = int(element.get("row"))
        value = float(element.text)
        translation_templist[row] = value

    return tuple(translation_templist)


def get_orientation_tuple_from_xml(orientation_matrix):
    rows = int(orientation_matrix.get("rows"))
    cols = int(orientation_matrix.get("cols"))

    orientation_matrix_tensor = np.zeros((rows, cols))

    for element in orientation_matrix.findall("element"):
        row = int(element.get("row"))
        col = int(element.get("col"))
        value = float(element.text)
        orientation_matrix_tensor[row, col] = value

    orientation_tensor = numpy_util.rot_matrices_to_quats(orientation_matrix_tensor)

    return tuple(orientation_tensor.tolist())


# def load_skin_xml_tuple(config_file_path: str):
#     root = ET.parse(config_file_path)

#     # Get baseFrame of patchExtrinsics
#     # patch_extrinsics = root.find(".//patchExtrinsics")
#     # link_name = patch_extrinsics.get("baseFrame")

#     # Get tf_rootCell_base position and rotation as np.ndarray
#     tf_rootCell_base = root.find(".//tf_rootCell_base")

#     root_translation = get_tranlation_tuple_from_xml(tf_rootCell_base.find(".//pos/matrix"))

#     root_orientation = get_orientation_tuple_from_xml(tf_rootCell_base.find(".//rot/matrix"))

#     # Extract each cell's id, position, and rotation
#     cells = {"ids": [], "translations": [], "orientations": []}
#     for cell in root.findall(".//cell"):
#         cells["ids"].append(cell.get("id"))
#         cells["translations"].append(get_tranlation_tuple_from_xml(cell.find(".//pos/matrix")))
#         cells["orientations"].append(get_orientation_tuple_from_xml(cell.find(".//rot/matrix")))

#     return root_translation, root_orientation, cells
