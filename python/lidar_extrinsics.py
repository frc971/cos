"""Estimate LiDAR mount from a level plane, forward drive and in-place spin."""

# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["open3d==0.19.0", "mcap", "numpy", "scipy", "zstandard"]
# ///

import argparse
import json
import math
import os
import sys
from itertools import islice
from pathlib import Path

import numpy as np
from mcap.exceptions import McapError
from mcap.reader import make_reader
from scipy.spatial.transform import Rotation

from lidar_mcap import read_scans


def recording_pose(config):
    mount = json.loads(config.read_text()).get("extrinsics") if config else None
    if mount is None:
        return Rotation.identity(), np.zeros(3)
    angles = [mount[f"rotation_{axis}"] for axis in "xyz"]
    offset = [mount[f"translation_{axis}"] for axis in "xyz"]
    if not np.isfinite(angles + offset).all():
        raise ValueError("nonfinite recording extrinsics")
    return Rotation.from_euler("xyz", angles, degrees=True), np.array(offset)


def fit_plane(points, rng, ceiling, up):
    # Use gravity to distinguish the floor from walls. Few points should lie
    # beyond the floor or ceiling.
    if len(points) < 100:
        raise ValueError("too few points to fit a floor")
    sample = points[rng.choice(len(points), min(len(points), 5000), replace=False)]
    tolerance = 0.03
    side = -1 if ceiling else 1
    best = None
    best_count = 0
    for _ in range(1500):
        a, b, c = sample[rng.integers(len(sample), size=3)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-6 or abs(normal @ up) < length * math.cos(math.radians(35)):
            continue
        normal /= math.copysign(length, normal @ up)
        height = -a @ normal
        residuals = sample @ normal + height
        count = np.count_nonzero(abs(residuals) < tolerance)
        if count > best_count and np.mean(side * residuals < -2 * tolerance) < 0.05:
            best = normal, height
            best_count = count
    if best is None:
        raise ValueError("no near-horizontal boundary plane found")

    normal, height = best
    for _ in range(3):
        inliers = points[abs(points @ normal + height) < tolerance]
        if len(inliers) < max(100, 0.15 * len(points)):
            raise ValueError("insufficient plane support")
        center = inliers.mean(axis=0)
        values, vectors = np.linalg.eigh(np.cov(inliers.T))
        if values[1] < 0.25**2:
            raise ValueError("plane returns are too narrowly distributed")
        normal = vectors[:, 0]
        if normal @ up < 0:
            normal = -normal
        height = -center @ normal
    return normal, height, len(inliers), math.sqrt(max(0, values[0]))


def estimate(points, rotation, offset, rng, ceiling=False, ceiling_height=None,
             up=(0, 0, 1)):
    normal, distance, count, rms = fit_plane(points, rng, ceiling, up)
    # n . (R_recorded p + t_recorded) + distance = 0 in sensor coordinates.
    height = distance + normal @ offset
    clearance = abs(height)
    if ceiling:
        if height >= 0:
            raise ValueError("fitted ceiling is at or below the LiDAR")
        height = None if ceiling_height is None else ceiling_height + height
    if height is not None and height <= 0:
        raise ValueError("estimated sensor height must be positive")
    # The last row of Rz(yaw) Ry(pitch) Rx(roll) is independent of yaw.
    x, y, z = rotation.inv().apply(normal)
    result = {
        "rotation_x": math.degrees(math.atan2(y, z)),
        "rotation_y": math.degrees(math.atan2(-x, math.hypot(y, z))),
    }
    if height is not None:
        result["translation_z"] = float(height)
    return result, count, rms, clearance


def up_direction(path, start, end, rotation, hint):
    """Return an approximate up vector in the logged cloud frame."""
    if hint is not None:
        up = np.asarray(hint)
    else:
        samples = []
        with path.open("rb") as stream:
            for schema, _, msg in make_reader(stream).iter_messages(
                topics=["lidar_imu"], starting_at=start, ending_at=end
            ):
                if schema and schema.name == "unitree.L2Imu":
                    acc = json.loads(msg.data)["linear_acceleration"]
                    samples.append([acc[k] for k in "xyz"])
        if not samples:
            print("No L2 accelerometer samples. Assuming logged +Z is roughly up. "
                  "Use --up for tilted mounts.", file=sys.stderr)
            return np.array([0., 0., 1.])
        up = np.mean(samples, axis=0)
        if not 8 < np.linalg.norm(up) < 12:
            raise ValueError("unexpected stationary acceleration, check --up")
        print(f"Using {len(samples)} accelerometer samples for plane selection.", file=sys.stderr)
    if not np.isfinite(up).all() or np.linalg.norm(up) == 0:
        raise ValueError("--up must be a finite nonzero direction")
    return rotation.apply(up / np.linalg.norm(up))


def track(scans, interval, start, level, rotation, offset):
    """Register each leveled scan into the previous one, accumulating planar poses."""
    from mcap_to_map import assess_match, downsample, estimate_normals, match

    target = None
    motion = np.eye(4)
    poses = [np.zeros(3)]
    for timestamp, _, xyz in scans:
        seconds = (timestamp - start) * 1e-9
        if seconds < interval[0]:
            continue
        if seconds >= interval[1]:
            break
        cloud = downsample(level.apply(rotation.inv().apply(xyz - offset)), 0.08)
        if len(cloud.points) < 100:
            raise ValueError(f"too few points at {seconds:.2f}s")
        estimate_normals(cloud, 0.08)
        if target is not None:
            match_result = match(cloud, target, motion, 0.20)
            quality = assess_match(cloud, target, match_result, 0.35, 0.08, 0.001)
            if quality.rejection:
                raise ValueError(f"ICP at {seconds:.2f}s failed ({quality.rejection})")
            motion = match_result.transformation
            if motion[2, 2] < math.cos(math.radians(3)) or abs(motion[2, 3]) > 0.05:
                raise ValueError(f"nonplanar motion at {seconds:.2f}s")
            x, y, angle = poses[-1]
            dx, dy = motion[:2, 3]
            c, s = math.cos(angle), math.sin(angle)
            poses.append([x + c * dx - s * dy, y + s * dx + c * dy,
                          angle + math.atan2(motion[1, 0], motion[0, 0])])
        target = cloud
    if len(poses) < 5:
        raise ValueError(f"need at least five scans between {interval[0]} and {interval[1]}s")
    return np.asarray(poses)


def solve_motion(forward, spin):
    # Robot +X expressed in the leveled sensor frame gives negative mount yaw.
    direction = forward[-1, :2]
    distance = np.linalg.norm(direction)
    if distance < 0.5 or np.max(abs(forward[:, 2])) > math.radians(5):
        raise ValueError("need at least 0.5 m of straight forward travel with <5 degrees turn")
    yaw = -math.atan2(direction[1], direction[0])
    c, s = math.cos(yaw), math.sin(yaw)
    to_robot = np.array([[c, -s], [s, c]])
    if np.max(abs(forward[:, :2] @ to_robot[1])) > 0.05 * distance:
        raise ValueError("forward path is not straight")

    # For a fixed robot pivot, sensor displacement is (R(theta) - I) * mount_xy.
    # Fit all poses, including intermediate angles of a complete revolution.
    theta = spin[:, 2]
    if np.ptp(theta) < math.radians(60):
        raise ValueError("need at least 60 degrees of in-place rotation")
    c, s = np.cos(theta) - 1, np.sin(theta)
    design = np.stack([c, -s, s, c], axis=1).reshape(-1, 2)
    observed = (spin[:, :2] @ to_robot.T).ravel()
    xy = np.linalg.lstsq(design, observed, rcond=None)[0]
    rms = np.linalg.norm(design @ xy - observed) / math.sqrt(len(spin))
    if rms > 0.05:
        raise ValueError(f"inconsistent spin center (RMS {rms:.3f} m)")
    print(f"Forward {distance:.2f} m, spin span {math.degrees(np.ptp(theta)):.1f} deg, "
          f"pivot RMS {rms:.4f} m.", file=sys.stderr)
    return dict(rotation_z=math.degrees(yaw), translation_x=float(xy[0]), translation_y=float(xy[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--config", type=Path, help="lidar.json used when recording (default identity)")
    parser.add_argument("--topic", default="lidar_deskewed")
    parser.add_argument("--scans", type=int, default=30, help="use the first N scans (default 30)")
    parser.add_argument("--ceiling", action="store_true", help="fit a level ceiling instead of the floor")
    parser.add_argument("--ceiling-height", type=float, help="ceiling height above robot origin in meters (implies --ceiling)")
    parser.add_argument("--up", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="approximate up in sensor axes, overriding lidar_imu")
    for name in ("forward", "spin"):
        parser.add_argument(f"--{name}", type=float, nargs=2, metavar=("START", "END"),
                            help=f"{name} interval in seconds from first cloud")
    args = parser.parse_args()
    if bool(args.forward) != bool(args.spin):
        parser.error("provide both --forward and --spin for motion calibration")
    if args.forward:
        for a, b in (args.forward, args.spin):
            if not 0 <= a < b < math.inf:
                parser.error("expected finite intervals with 0 <= START < END")
        if max(args.forward[0], args.spin[0]) < min(args.forward[1], args.spin[1]):
            parser.error("motion intervals must be separate")
        os.environ.setdefault("OMP_NUM_THREADS", "4")
    if args.ceiling_height is not None:
        if not math.isfinite(args.ceiling_height) or args.ceiling_height <= 0:
            parser.error("--ceiling-height must be finite and positive")
        args.ceiling = True
    if args.scans < 1:
        parser.error("--scans must be positive")
    rng = np.random.default_rng(0)
    try:
        rotation, offset = recording_pose(args.config)
        chunks = []
        for stamp, _, xyz in islice(read_scans(args.input, args.topic), args.scans):
            if not chunks:
                start = stamp
            if args.forward and (stamp - start) * 1e-9 >= min(args.forward[0], args.spin[0]):
                break
            end = stamp
            if len(xyz) > 5000:
                xyz = xyz[rng.choice(len(xyz), 5000, replace=False)]
            chunks.append(xyz)
        if not chunks:
            raise ValueError("start the recording with a stationary interval")
        up = up_direction(args.input, start, end, rotation, args.up)
        points = np.concatenate(chunks).astype(float)
        result, count, rms, clearance = estimate(
            points, rotation, offset, rng, args.ceiling, args.ceiling_height, up
        )
        if args.forward:
            level = Rotation.from_euler("xyz", [result["rotation_x"], result["rotation_y"], 0],
                                        degrees=True)
            forward, spin = [
                track(read_scans(args.input, args.topic), interval, start, level, rotation, offset)
                for interval in (args.forward, args.spin)
            ]
            result.update(solve_motion(forward, spin))
    except (OSError, RuntimeError, McapError, KeyError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
    surface = "Ceiling" if args.ceiling else "Floor"
    print(f"{surface} distance {clearance:.4f} m, inliers {count}/{len(points)}, RMS {rms:.4f} m.",
          file=sys.stderr)
    if not args.forward:
        print("X, Y and yaw require --forward and --spin.", file=sys.stderr)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
