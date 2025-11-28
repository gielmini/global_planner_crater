import numpy as np
import matplotlib.pyplot as plt
from planner_utils import dilate_obstacles, build_total_path

# --------------------------------------------------------------
# LOAD GRID + METADATA
# --------------------------------------------------------------
grid = np.load("grid.npy")
min_x, min_y, resolution = np.load("metadata.npy")

# --------------------------------------------------------------
# DEFINE BASE S4 (start & end)
# --------------------------------------------------------------
base_s4 = np.array([18.6625, 10.8159])
base_s4[1] *= -1   # flip

# --------------------------------------------------------------
# ALL 9 WAYPOINTS
# --------------------------------------------------------------
all_waypoints = np.array([
    [15.1159, -3.0854],
    [6.8073, 10.3746],
    [12.3282, 6.7797],
    [19.7272, 5.2386],
    [25.2349, 2.0235],
    [10.0126, 0.0000],
    [20.1270, 0.0000],
    [24.4818, 7.9578],
    [17.9612, 2.8924]
])

all_waypoints[:, 1] *= -1  # flip Y

# --------------------------------------------------------------
# SHOW ALL 9 WAYPOINTS ON MAP
# --------------------------------------------------------------
# convert ALL to grid coords for plotting
all_wp_grid = np.zeros_like(all_waypoints)
all_wp_grid[:, 0] = (all_waypoints[:, 0] - min_x) / resolution
all_wp_grid[:, 1] = (all_waypoints[:, 1] - min_y) / resolution

# convert base to grid coords
base_grid = np.array([
    (base_s4[0] - min_x) / resolution,
    (base_s4[1] - min_y) / resolution
])

# --------------------------------------------------------------
# SELECT 6 WAYPOINTS TO VISIT
# (INDEXES OF all_waypoints)
# --------------------------------------------------------------
selected_idx = [0, 1, 4, 5]   # <-- CHANGE HERE
selected_wps = all_waypoints[selected_idx]

# --------------------------------------------------------------
# FINAL LIST: base → selected 6 → base
# --------------------------------------------------------------
route = np.vstack([base_s4, selected_wps, base_s4])

# convert to grid coords
wp_grid = np.zeros_like(route)
wp_grid[:, 0] = (route[:, 0] - min_x) / resolution
wp_grid[:, 1] = (route[:, 1] - min_y) / resolution

# --------------------------------------------------------------
# DILATE OBSTACLES (path width = 3 cells)
# --------------------------------------------------------------
safe_grid = dilate_obstacles(grid, radius=1)
# safe_grid = grid  # <-- NO DILATION ATM

# --------------------------------------------------------------
# BUILD OPTIMAL CLOSED TOUR
# --------------------------------------------------------------
path, order = build_total_path(safe_grid, wp_grid)

print("Optimal order:", order)
print("Path length:", len(path))

# --------------------------------------------------------------
# PLOT EVERYTHING
# --------------------------------------------------------------
plt.figure(figsize=(12,10))
plt.imshow(safe_grid, cmap="gray", origin="lower")

# base
plt.scatter(base_grid[0], base_grid[1], c='cyan', s=120, label="BASE S4")

# all 9 waypoints
plt.scatter(all_wp_grid[:,0], all_wp_grid[:,1], c="orange", s=40, label="All 9 WPs")

# selected
plt.scatter(wp_grid[1:-1,0], wp_grid[1:-1,1], c="red", s=60, label="Selected 4")

# labels for all 9 waypoints
for i,(x,y) in enumerate(all_wp_grid):
    plt.text(x+1, y+1, f"W{i}", color="orange")

# path
py = [p[0] for p in path]
px = [p[1] for p in path]
plt.plot(px, py, "lime", linewidth=2, label="Optimal Path")

plt.legend()
plt.title("Global A* Optimal Path (Base → 4 selected → Base)")
plt.show()
