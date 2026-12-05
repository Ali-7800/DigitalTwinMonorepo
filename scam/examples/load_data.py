"""
Load simulation data from a file.

This example demonstrates how to load simulation data from a file using
the SimulationData class.
"""

import os
import numpy as np
from tqdm import tqdm
from rodscam import SimulationData

# %%
# Configuration
# -------------

#DATA_PATH = "data/data_wrap.dat"
DATA_PATH = "data/data.dat"
RENDERING_PATH = "render/frame_{}.png"
OUTPUT_VIDEO_PATH = "video.mp4"

# %%
# Load data from file
# -------------------
# Specify the path to your data file and load it using SimulationData.from_file()

data = SimulationData.from_file(DATA_PATH)
data.rotate(-np.pi/2, np.array([1, 0, 0]))
num_timesteps, num_elements = data.shape

# %%
# Visualize rod simulation data
# -----------------------------
# Below is the code example for visualizing rod simulation data in Open3D.

import open3d as o3d
import rodscam.visualization.open3d as rodvis

FPS = 20
BACKGROUND_COLOR = np.array([0.1, 0.1, 0.1])

# Initialize visualizer
vis = o3d.visualization.Visualizer()
vis.create_window(window_name="Rod Visualization")
render_option = vis.get_render_option()
render_option.background_color = BACKGROUND_COLOR
view_ctl = vis.get_view_control()
# view_ctl.set_constant_z_far(10000.0)  # for more depth



# Coordinate frame
coor_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.001)
vis.add_geometry(coor_frame)

# Add rod objects
rod_objects, update_fn = rodvis.create_lineset.from_simulation_data(data, colors="index")
for rod_object in rod_objects:
    vis.add_geometry(rod_object)

# Add contact points
contact_points, update_contacts = rodvis.create_contact_pointcloud.from_simulation_data(
    data, colors="labels", cache_frames=5
)
for contact_point in contact_points:
    vis.add_geometry(contact_point)

def update_geometry(frame_idx: int):
    update_fn(frame_idx)
    update_contacts(frame_idx)

    # Update visualizer
    for rod_object in rod_objects + contact_points:
        vis.update_geometry(rod_object)



# %%
# Render each frame

os.makedirs(RENDERING_PATH, exist_ok=True)
for frame_idx in tqdm(range(num_timesteps)):
    update_geometry(frame_idx)

    frame_path = RENDERING_PATH.format(f"{frame_idx:05d}")
    vis.capture_screen_image(frame_path, do_render=True)

# Clear up
vis.clear_geometries()
vis.destroy_window()

# %%
# Create video from rendered frames
# ---------------------------------

import imageio.v2 as imageio

with imageio.get_writer(OUTPUT_VIDEO_PATH, fps=FPS) as writer:
    for frame_idx in range(num_timesteps):
        frame_path = RENDERING_PATH.format(f"{frame_idx:05d}")
        image = imageio.imread(frame_path)
        writer.append_data(image)

# %%