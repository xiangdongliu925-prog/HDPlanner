import os
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import skimage.io as io
from skimage.measure import block_reduce

from utils import *
from parameter import *


class Env:
    def __init__(self, episode_index, plot=False):
        self.plot = plot
        self.episode_index = episode_index

        self.ground_truth, self.robot_cell, self.target_cell = \
            self.import_ground_truth_pp_640_480(episode_index)

        self.ground_truth_size = np.shape(self.ground_truth)
        self.cell_size = CELL_SIZE

        self.robot_location = np.array([0.0, 0.0])

        self.belief_origin_x = 0.0
        self.belief_origin_y = 0.0

        self.sensor_range = SENSOR_RANGE
        self.travel_dist = 0
        self.explored_rate = 0
        self.done = False

        self.frame_files = []
        self.trajectory_x = []
        self.trajectory_y = []

        self.init_env()

    def init_env(self):
        self.robot_location = get_coords_from_cell_position(
            self.robot_cell, Map_info(self.ground_truth, 0, 0, CELL_SIZE)
        )
        self.target_location = get_coords_from_cell_position(
            self.target_cell, Map_info(self.ground_truth, 0, 0, CELL_SIZE)
        )

        self.robot_belief = np.ones_like(self.ground_truth) * 127
        self.update_robot_belief(self.robot_cell)

        self.old_belief = deepcopy(self.robot_belief)

        self.belief_info = Map_info(self.robot_belief, 0, 0, CELL_SIZE)
        self.ground_truth_info = Map_info(self.ground_truth, 0, 0, CELL_SIZE)

        self.global_frontiers = get_frontier_in_map(self.belief_info)

        self.trajectory_x = [self.robot_location[0]]
        self.trajectory_y = [self.robot_location[1]]

    def import_ground_truth_pp_640_480(self, episode_index):
        map_dir = "train_640_480"
        map_list = os.listdir(map_dir)

        if len(map_list) == 0:
            raise ValueError("train_640_480 文件夹为空，请放入地图")

        map_index = episode_index % len(map_list)
        map_path = os.path.join(map_dir, map_list[map_index])

        ground_truth = io.imread(map_path, as_gray=True)

        if ground_truth.dtype != np.uint8:
            ground_truth = (ground_truth * 255).astype(np.uint8)

        robot_cell = np.where(ground_truth == 209)
        if len(robot_cell[0]) == 0:
            raise ValueError(f"地图 {map_path} 没有找到 robot marker (209)")
        robot_cell = np.array([robot_cell[1][0], robot_cell[0][0]])

        target_cell = np.where(ground_truth == 68)
        if len(target_cell[0]) == 0:
            raise ValueError(f"地图 {map_path} 没有找到 target marker (68)")
        target_cell = np.array([target_cell[1][0], target_cell[0][0]])

        ground_truth = block_reduce(ground_truth, 2, np.min)

        robot_cell = (robot_cell // 2).astype(int)
        target_cell = (target_cell // 2).astype(int)

        ground_truth = ((ground_truth > 150) | ((ground_truth <= 80) & (ground_truth >= 60)))
        ground_truth = ground_truth * 254 + 1

        return ground_truth, robot_cell, target_cell

    def update_robot_location(self, robot_location):
        self.robot_location = robot_location
        self.robot_cell = np.array([
            round((robot_location[0] - self.belief_origin_x) / self.cell_size),
            round((robot_location[1] - self.belief_origin_y) / self.cell_size)
        ])

        if self.plot:
            self.trajectory_x.append(self.robot_location[0])
            self.trajectory_y.append(self.robot_location[1])

    def update_robot_belief(self, robot_cell):
        robot_x = robot_cell[0]
        robot_y = robot_cell[1]

        for dx in range(-self.sensor_range, self.sensor_range):
            for dy in range(-self.sensor_range, self.sensor_range):
                x = robot_x + dx
                y = robot_y + dy

                if x >= 0 and x < self.ground_truth.shape[1] and y >= 0 and y < self.ground_truth.shape[0]:
                    self.robot_belief[y, x] = self.ground_truth[y, x]

    def calculate_reward(self, astar_dist_cur, astar_dist_next):
        reward = 0
        global_frontiers = get_frontier_in_map(self.belief_info)

        if isinstance(global_frontiers, list) or global_frontiers is None or len(global_frontiers) == 0:
            delta_num = len(self.global_frontiers) if isinstance(self.global_frontiers, np.ndarray) else 0
        else:
            global_frontiers = global_frontiers.reshape(-1, 2)
            delta_num = 0

        self.global_frontiers = global_frontiers
        self.old_belief = deepcopy(self.robot_belief)

        reward -= 1.0
        reward += (astar_dist_cur - astar_dist_next) / 32
        return reward

    def evaluate_exploration_rate(self):
        total_free = np.sum(self.ground_truth == 255)
        if total_free == 0:
            self.explored_rate = 0
        else:
            self.explored_rate = np.sum(self.robot_belief == 255) / total_free

    def step(self, next_waypoint, astar_dist_cur, astar_dist_next):
        dist = np.linalg.norm(self.robot_location - next_waypoint)
        dist_to_target = np.linalg.norm(next_waypoint - self.target_location)

        self.travel_dist += dist
        self.evaluate_exploration_rate()

        self.update_robot_location(next_waypoint)
        self.update_robot_belief(self.robot_cell)

        self.belief_info = Map_info(self.robot_belief, 0, 0, CELL_SIZE)

        reward = self.calculate_reward(astar_dist_cur, astar_dist_next)

        return reward, dist_to_target

    def plot_env(self, step, optimal_center, centers):
        plt.switch_backend("agg")
        plt.figure(figsize=(10, 5))

        plt.subplot(1, 2, 1)
        plt.imshow(self.robot_belief, cmap="gray")
        plt.axis("off")

        plt.plot(
            (self.robot_location[0] - self.belief_origin_x) / self.cell_size,
            (self.robot_location[1] - self.belief_origin_y) / self.cell_size,
            "ro",
            markersize=8,
            zorder=5,
        )

        plt.plot(
            (self.target_location[0] - self.belief_origin_x) / self.cell_size,
            (self.target_location[1] - self.belief_origin_y) / self.cell_size,
            "rs",
            markersize=8,
            zorder=5,
        )

        if centers is not None and len(centers) > 0:
            for center in centers:
                plt.plot(
                    (center[0] - self.belief_origin_x) / self.cell_size,
                    (center[1] - self.belief_origin_y) / self.cell_size,
                    "b^",
                    markersize=5,
                    zorder=6,
                )

        plt.plot(
            (np.array(self.trajectory_x) - self.belief_origin_x) / self.cell_size,
            (np.array(self.trajectory_y) - self.belief_origin_y) / self.cell_size,
            "b",
            linewidth=2,
            zorder=1,
        )

        plt.suptitle(
            "Explored ratio: {:.4g}  Travel distance: {:.4g}".format(
                self.explored_rate, self.travel_dist
            )
        )
        plt.tight_layout()

        frame = os.path.join(gifs_path, f"{self.episode_index}_{step}_samples.png")
        plt.savefig(frame, dpi=150)
        plt.close()

        self.frame_files.append(frame)