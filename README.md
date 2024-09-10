# issac_skin_simulation

### Robot
    File to load tomm.xml

### Skin

    Root cell transformation: 
    
        tf_rootCell_base

    All other cell transformation

        cell  

    Overall transformation of the cell wrt to the robot joint

        tf_cell_base = tf_rootCell_base * cell

token: UL7QnpdyYK9UkXSeuz7H
  
### Install

To setup the IDE, please follow these instructions:

- Run VSCode Tasks, by pressing `Ctrl+Shift+P`, selecting `Tasks: Run Task` and running the `setup_python_env` in the drop down menu. When running this task, you will be prompted to add the absolute path to your Isaac Sim installation and Isaac Lab installation.

If everything executes correctly, it should create a file .python.env in the .vscode directory. The file contains the python paths to all the extensions provided by Isaac Sim and Omniverse. This helps in indexing all the python modules for intelligent suggestions while writing code.


./_isaac_lab/isaaclab.sh -p -m pip install -e ./exts/isaac_skin
./_isaac_lab/isaaclab.sh -p -m pip install -e ./exts/isaac_skin_assets
./_isaac_lab/isaaclab.sh -p -m pip install -e ./exts/isaac_skin_task


### TOMM Hand config

    hand_link_left:
      parent: l_ee_link
      pose: [0.103, -0.0247, 0.0247, -0.92389, 0, 0, 0.38268] # x y z x y z w
      [0.103,−0.0247,0.0247,0.92389,0,0,−0.38268]
    hand_link_right:
      parent: r_ee_link
      pose: [0.103, 0.0247, 0.0247, 0.92389, 0, 0, 0.38268] # x y z x y z w
