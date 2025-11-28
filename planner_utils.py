import numpy as np
import heapq
import itertools
from scipy.ndimage import maximum_filter

# --------------------------------------------------------------
# 1. DILATION (path width = 3 -> radius=1)
# --------------------------------------------------------------
def dilate_obstacles(grid, radius=1):
    inv = 1 - grid
    dilated = maximum_filter(inv, size=2*radius+1)
    return 1 - dilated


# --------------------------------------------------------------
# 2. A* IMPLEMENTATION
# --------------------------------------------------------------
def astar(grid, start, goal):
    ny, nx = grid.shape

    neighbors = [
        (-1,0),(1,0),(0,-1),(0,1),
        (-1,-1),(-1,1),(1,-1),(1,1)
    ]

    def h(a, b):
        return np.linalg.norm(np.array(a) - np.array(b))

    open_set = []
    heapq.heappush(open_set, (0, start))

    g = {start: 0}
    came = {}
    visited = set()

    while open_set:
        _, current = heapq.heappop(open_set)
        if current in visited:
            continue
        visited.add(current)

        if current == goal:
            path = []
            while current in came:
                path.append(current)
                current = came[current]
            path.append(start)
            return path[::-1]

        cy, cx = current
        for dy, dx in neighbors:
            nyy, nxx = cy + dy, cx + dx

            if not (0 <= nyy < ny and 0 <= nxx < nx):
                continue
            if grid[nyy, nxx] == 0:
                continue

            tentative = g[current] + np.linalg.norm([dy, dx])
            neigh = (nyy, nxx)

            if tentative < g.get(neigh, 1e18):
                g[neigh] = tentative
                f = tentative + h(neigh, goal)
                came[neigh] = current
                heapq.heappush(open_set, (f, neigh))

    return None


# --------------------------------------------------------------
# 3. DISTANCE MATRIX USING A*
# --------------------------------------------------------------
def compute_distance_matrix(grid, waypoints):
    n = len(waypoints)
    dist = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            p = astar(grid, waypoints[i], waypoints[j])
            dist[i, j] = len(p) if p is not None else 1e9

    return dist


# --------------------------------------------------------------
# 4. TSP CLOSED: BASE → w1..wk → BASE
# --------------------------------------------------------------
def best_waypoint_order_closed(dist):
    """
    Waypoints:
    index 0 = base start
    index N-1 = base end (same coordinate of start)
    middle = waypoints to permute
    """
    n = dist.shape[0]
    mid = list(range(1, n-1))  # waypoints to visit

    best_cost = 1e18
    best_perm = None

    for perm in itertools.permutations(mid):
        order = [0] + list(perm) + [n-1]
        cost = sum(dist[order[i], order[i+1]] for i in range(len(order)-1))
        if cost < best_cost:
            best_cost = cost
            best_perm = order

    return best_perm


# --------------------------------------------------------------
# 5. BUILD COMPLETE PATH
# --------------------------------------------------------------
def build_total_path(grid, wp_grid):
    """
    wp_grid MUST contain:
    [base_start, wp1, wp2, ..., wpK, base_end]
    """
    waypoints = [(int(w[1]), int(w[0])) for w in wp_grid]

    D = compute_distance_matrix(grid, waypoints)
    order = best_waypoint_order_closed(D)

    final_path = []
    for i in range(len(order)-1):
        s = waypoints[order[i]]
        g = waypoints[order[i+1]]
        p = astar(grid, s, g)

        if p is None:
            print(f"No path between {s} and {g}")
            return None, order

        if i > 0:
            final_path.extend(p[1:])
        else:
            final_path.extend(p)

    return final_path, order
