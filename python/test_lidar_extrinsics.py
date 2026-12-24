"""Run with uv run python/test_lidar_extrinsics.py."""

# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["open3d==0.19.0", "mcap", "numpy", "scipy", "zstandard"]
# ///

import base64
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from mcap.writer import Writer
from scipy.spatial.transform import Rotation

from lidar_extrinsics import estimate, solve_motion


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.recorded = Rotation.from_euler("xyz", [4, -2, 37], degrees=True)
        self.offset = np.array([0.4, -0.2, 0.5])

    def fit(self, ceiling=False, height=None):
        xyz = self.rng.uniform(-3, 3, (3000, 3))
        xyz[:, 2] = self.rng.normal(2.6 if ceiling else 0, 0.005, len(xyz))
        # Include a wall with more returns than the target plane.
        wall = self.rng.uniform([-3, 3, 0], [3, 3, 2.6], (4000, 3))
        robot = np.vstack([xyz, wall])
        true = Rotation.from_euler("xyz", [-7, 6, 53], degrees=True)
        sensor = true.inv().apply(robot - [0.3, -0.1, 0.72])
        logged = self.recorded.apply(sensor) + self.offset
        result, *_ = estimate(logged, self.recorded, self.offset, self.rng, ceiling, height)
        self.assertAlmostEqual(result["rotation_x"], -7, delta=0.05)
        self.assertAlmostEqual(result["rotation_y"], 6, delta=0.05)
        return result

    def test_floor(self):
        self.assertAlmostEqual(self.fit()["translation_z"], 0.72, delta=0.002)

    def test_ceiling(self):
        self.assertEqual(set(self.fit(True)), {"rotation_x", "rotation_y"})
        self.assertAlmostEqual(self.fit(True, 2.6)["translation_z"], 0.72, delta=0.002)

    def test_insufficient_motion(self):
        still = np.zeros((10, 3))
        forward = still.copy()
        forward[:, 0] = np.linspace(0, 1, 10)
        with self.assertRaisesRegex(ValueError, "straight forward"):
            solve_motion(still, still)
        with self.assertRaisesRegex(ValueError, "in-place"):
            solve_motion(forward, still)

    def test_motion_log(self):
        # Three room surfaces, an almost sideways sensor and a configured pose.
        room = self.rng.uniform([-3, -2, 0], [4, 3, 3], (4500, 3))
        room[:1500, 2] = 0
        room[1500:3000, 0] = 4
        room[3000:, 1] = 3
        angles = [108, -25, 53]
        mount = Rotation.from_euler("xyz", angles, degrees=True)
        offset = [0.32, -0.18, 0.7]
        acc = dict(zip("xyz", mount.inv().apply([0, 0, 9.81])))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.mcap"
            config = path.with_suffix(".json")
            config.write_text(json.dumps({"extrinsics": {
                **dict(zip(["rotation_x", "rotation_y", "rotation_z"], [4, -2, 37])),
                **dict(zip(["translation_x", "translation_y", "translation_z"], self.offset)),
            }}))
            with path.open("wb") as stream:
                writer = Writer(stream)
                writer.start()
                cloud = writer.register_channel("lidar_deskewed", "json",
                    writer.register_schema("foxglove.PointCloud", "jsonschema", b"{}"))
                imu = writer.register_channel("lidar_imu", "json",
                    writer.register_schema("unitree.L2Imu", "jsonschema", b"{}"))
                for i in range(51):
                    stamp = 100000000 * (100 + i)
                    yaw = max(i - 20, 0) * 3
                    travel = np.clip((i - 5) / 14, 0, 1)
                    robot = Rotation.from_euler("z", -yaw, degrees=True).apply(room - [travel, 0, 0])
                    xyz = self.recorded.apply(mount.inv().apply(robot - offset)) + self.offset
                    xyz += self.rng.normal(0, 0.002, xyz.shape)
                    payload = {
                        "point_stride": 12,
                        "fields": [{"name": k, "offset": 4*j, "type": 7} for j,k in enumerate("xyz")],
                        "data": base64.b64encode(xyz.astype("<f4").tobytes()).decode(),
                    }
                    writer.add_message(cloud, stamp, json.dumps(payload).encode(), stamp)
                    writer.add_message(imu, stamp, json.dumps({"linear_acceleration": acc}).encode(), stamp)
                writer.finish()
            process = subprocess.run([
                sys.executable, str(Path(__file__).with_name("lidar_extrinsics.py")), str(path),
                "--config", str(config), "--forward", "0.5", "2", "--spin", "2", "5.1",
            ], capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            result = json.loads(process.stdout)
            for axis, angle, position in zip("xyz", angles, offset):
                self.assertAlmostEqual(result[f"rotation_{axis}"], angle, delta=0.3)
                self.assertAlmostEqual(result[f"translation_{axis}"], position, delta=0.01)

    def test_reject_wall(self):
        wall = self.rng.uniform([-3, 3, 0], [3, 3, 2.6], (4000, 3))
        with self.assertRaises(ValueError):
            estimate(wall, self.recorded, self.offset, self.rng)


if __name__ == "__main__":
    unittest.main()
