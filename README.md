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
./_isaac_lab/isaaclab.sh -p -m pip install -e ./exts/isaac_skin
./_isaac_lab/isaaclab.sh -p -m pip install -e ./exts/isaac_skin_assets
./_isaac_lab/isaaclab.sh -p -m pip install -e ./exts/isaac_skin_task