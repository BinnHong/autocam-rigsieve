"""Read the official nuScenes Mini cameras and rear-axle trajectories."""

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np


# The four physical camera slots used by the released DrivoR nav123d agent.
CAMERAS = ("CAM_FRONT", "CAM_BACK", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")
INTERVAL_S = 0.5
FUTURE_STEPS = 8
OFFSETS_US = np.arange(-2, FUTURE_STEPS + 1, dtype=np.int64) * int(INTERVAL_S * 1_000_000)


def pose_matrix(record):
    """Transform from the frame of a nuScenes record to its parent (wxyz quaternion)."""
    quaternion = np.asarray(record["rotation"], dtype=np.float64)
    w, x, y, z = quaternion / np.linalg.norm(quaternion)
    transform = np.eye(4)
    transform[:3, :3] = (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )
    transform[:3, 3] = record["translation"]
    return transform


def yaw_rotation(degrees):
    yaw = np.deg2rad(degrees)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))


@dataclass(frozen=True)
class Frame:
    scene: str
    sample_token: str
    timestamp_us: int
    ego_to_global: np.ndarray
    local_xy: np.ndarray
    image_records: dict

    @property
    def velocity(self):
        return (self.local_xy[2] - self.local_xy[1]) / INTERVAL_S

    @property
    def acceleration(self):
        previous_velocity = (self.local_xy[1] - self.local_xy[0]) / INTERVAL_S
        return (self.velocity - previous_velocity) / INTERVAL_S

    @property
    def ground_truth_xy(self):
        return self.local_xy[3:]


class NuScenesMini:
    def __init__(self, root: Path):
        self.root = root
        metadata = root / "v1.0-mini"

        def table(name):
            with (metadata / f"{name}.json").open() as source:
                return {record["token"]: record for record in json.load(source)}

        self.scenes = table("scene")
        self.samples = table("sample")
        self.ego = table("ego_pose")
        self.calibration = table("calibrated_sensor")
        sensors = table("sensor")
        channels = {key: sensors[value["sensor_token"]]["channel"] for key, value in self.calibration.items()}

        self.keyframes = defaultdict(dict)
        poses_by_scene = defaultdict(dict)
        for record in table("sample_data").values():
            channel = channels[record["calibrated_sensor_token"]]
            token = record["sample_token"]
            if record["is_key_frame"]:
                self.keyframes[token][channel] = record
            if channel == "LIDAR_TOP":
                scene = self.samples[token]["scene_token"]
                poses_by_scene[scene][record["timestamp"]] = self.ego[record["ego_pose_token"]]["translation"][:2]

        self.frames_by_scene = defaultdict(list)
        for token, sample in sorted(self.samples.items(), key=lambda pair: pair[1]["timestamp"]):
            scene = sample["scene_token"]
            records = self.keyframes[token]
            if "LIDAR_TOP" in records and all(camera in records for camera in CAMERAS):
                self.frames_by_scene[scene].append((token, records))
        self.timelines = {}
        for scene, poses in poses_by_scene.items():
            timestamps = sorted(poses)
            self.timelines[scene] = np.asarray(timestamps), np.asarray([poses[t] for t in timestamps])

    def select_frames(self, limit: int) -> list[Frame]:
        """Balance clips across scenes, with samples spread across each eligible interval."""
        by_scene = []
        for scene, records_by_sample in sorted(self.frames_by_scene.items(), key=lambda pair: self.scenes[pair[0]]["name"]):
            timeline, xy = self.timelines[scene]
            eligible = []
            for token, records in records_by_sample:
                lidar = records["LIDAR_TOP"]
                timestamp = lidar["timestamp"]
                query = timestamp + OFFSETS_US
                if query[0] < timeline[0] or query[-1] > timeline[-1]:
                    continue
                ego_to_global = pose_matrix(self.ego[lidar["ego_pose_token"]])
                yaw = np.arctan2(ego_to_global[1, 0], ego_to_global[0, 0])
                future_and_past = np.column_stack([np.interp(query, timeline, coord) for coord in xy.T])
                local_xy = (future_and_past - ego_to_global[:2, 3]) @ yaw_rotation(np.rad2deg(yaw))[:2, :2]
                eligible.append(Frame(self.scenes[scene]["name"], token, timestamp, ego_to_global, local_xy, records))
            if eligible:
                by_scene.append(eligible)

        counts = [0] * len(by_scene)
        for index in range(max(map(len, by_scene), default=0)):
            for scene_index, frames in enumerate(by_scene):
                if index < len(frames) and sum(counts) < limit:
                    counts[scene_index] += 1
            if sum(counts) == limit:
                break
        selected = [
            [frames[index] for index in ((np.arange(count) + 0.5) * len(frames) / count).astype(int)] if count else []
            for frames, count in zip(by_scene, counts)
        ]
        # Emit early samples from every scene so a partial run spans the dataset.
        return [scene[index] for index in range(max(counts, default=0)) for scene in selected if index < len(scene)]

    @staticmethod
    def _global_to_ray(frame: Frame, ray_height: float):
        global_to_ray = np.linalg.inv(frame.ego_to_global)
        global_to_ray[2, 3] -= ray_height
        return global_to_ray

    def load_cameras(self, frame: Frame, ray_height: float):
        cameras = {}
        global_to_ray = self._global_to_ray(frame, ray_height)
        for camera in CAMERAS:
            record = frame.image_records[camera]
            calibration = self.calibration[record["calibrated_sensor_token"]]
            image_path = self.root / record["filename"]
            bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Missing or unreadable nuScenes camera image: {image_path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            intrinsics = np.asarray(calibration["camera_intrinsic"], dtype=np.float64)
            camera_to_ego = pose_matrix(calibration)
            camera_ego_to_global = pose_matrix(self.ego[record["ego_pose_token"]])
            ego_to_ray = global_to_ray @ camera_ego_to_global
            cameras[camera] = (rgb, intrinsics, ego_to_ray @ camera_to_ego)
        return cameras

    def yaw_perturbation(self, frame: Frame, camera: str, clean_camera, yaw_degrees: float, ray_height: float):
        image, intrinsics, _ = clean_camera
        record = frame.image_records[camera]
        camera_to_ego = pose_matrix(self.calibration[record["calibrated_sensor_token"]])
        ego_to_ray = self._global_to_ray(frame, ray_height) @ pose_matrix(self.ego[record["ego_pose_token"]])
        camera_to_ego[:3, :3] = yaw_rotation(yaw_degrees) @ camera_to_ego[:3, :3]
        return image, intrinsics, ego_to_ray @ camera_to_ego

    def load_rig(self, frame: Frame, camera_with_error: str, yaw_degrees: float, ray_height: float):
        cameras = self.load_cameras(frame, ray_height)
        corrupted = self.yaw_perturbation(frame, camera_with_error, cameras[camera_with_error], yaw_degrees, ray_height)
        return cameras, corrupted
