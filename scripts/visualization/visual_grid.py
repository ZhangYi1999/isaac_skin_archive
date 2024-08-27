import numpy as np

import matplotlib.pyplot as plt

import matplotlib as mpl
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.path as mpath

# Prepare the data for the PathPatch below.
Path = mpath.Path
codes, verts = zip(
    *[
        (Path.MOVETO, [0.018, -0.11]),
        (Path.CURVE4, [-0.031, -0.051]),
        (Path.CURVE4, [-0.115, 0.073]),
        (Path.CURVE4, [-0.03, 0.073]),
        (Path.LINETO, [-0.011, 0.039]),
        (Path.CURVE4, [0.043, 0.121]),
        (Path.CURVE4, [0.075, -0.005]),
        (Path.CURVE4, [0.035, -0.027]),
        (Path.CLOSEPOLY, [0.018, -0.11]),
    ]
)

artists = [
    mpatches.Circle((0, 0), 0.1, ec="none"),
    mpatches.Rectangle((-0.025, -0.05), 0.05, 0.1, ec="none"),
    mpatches.Wedge((0, 0), 0.1, 30, 270, ec="none"),
    mpatches.RegularPolygon((0, 0), 6, radius=0.1),
    mpatches.Ellipse((0, 0), 0.2, 0.1),
    mpatches.Arrow(-0.05, -0.05, 0.1, 0.1, width=0.1),
    mpatches.PathPatch(mpath.Path(verts, codes), ec="none"),
    mpatches.FancyBboxPatch((-0.025, -0.05), 0.05, 0.1, ec="none", boxstyle=mpatches.BoxStyle("Round", pad=0.02)),
    mlines.Line2D([-0.06, 0.0, 0.1], [0.05, -0.05, 0.05], lw=5),
]

fig = plt.figure(figsize=(6, 6), layout="constrained")
# for i, (ax, artist) in enumerate(zip(axs.flat, artists)):
#     artist.set(color=mpl.colormaps["hsv"](i / len(artists)))
#     ax.add_artist(artist)
#     ax.set(title=type(artist).__name__, aspect=1, xlim=(-0.2, 0.2), ylim=(-0.2, 0.2))
#     ax.set_axis_off()
# ax = plt.gca()
ax = fig.add_subplot()
ax.add_patch(mpatches.RegularPolygon((-1.5, 0), 6, radius=1, orientation=np.pi / 6, fill=False))
ax.add_artist(mpatches.RegularPolygon((1.5, 0), 6, radius=1, orientation=np.pi / 6, fill=False))
ax.add_artist(mpatches.RegularPolygon((0, np.cos(np.pi / 6) * -1), 6, radius=1, orientation=np.pi / 6, fill=False))
ax.plot([1], [1], [1], "*")
ax.set_xlim([-2, 2])
ax.set_ylim([-2, 2])

plt.savefig("./doc/shape.png")
