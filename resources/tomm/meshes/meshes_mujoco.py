import os
import pymeshlab

def convert_dae_to_stl(input_file, output_file):
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(input_file)
    ms.save_current_mesh(output_file)
    
def convert_description_package(directory, destination=None):
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.lower().endswith('.dae') or file.lower().endswith('.stl'):
                dae_file = os.path.join(root, file)
                if destination is None:
                    stl_file = os.path.splitext(dae_file)[0] + '.stl'
                else:
                    stl_file = os.path.join(destination, os.path.splitext(file)[0] + '.stl') 
                convert_dae_to_stl(dae_file, stl_file)

cur_dir = os.getcwd()
convert_description_package(cur_dir)