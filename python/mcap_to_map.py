"""Build a first-scan-frame PCD map from the LiDAR logger's deskewed clouds."""

# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "mcap",
#     "numpy",
#     "open3d==0.19.0",
#     "scipy",
#     "zstandard",
# ]
# ///

import argparse
import base64
import binascii
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d
from mcap.exceptions import McapError
from mcap.reader import make_reader
from scipy.spatial.transform import Rotation

registration = o3d.pipelines.registration


def decode_xyz(payload):
    message = json.loads(payload)
    stride = message["point_stride"]
    if type(stride) is not int or stride <= 0:
        raise ValueError("point_stride must be a positive integer")

    fields = {field["name"]: field for field in message["fields"]}
    offsets, formats = [], []
    for axis in ("x", "y", "z"):
        field = fields[axis]
        offset = field["offset"]
        # Foxglove NumericType values for FLOAT32 and FLOAT64.
        fmt = {7: "<f4", 8: "<f8"}.get(field["type"])
        if fmt is None or type(offset) is not int:
            raise ValueError(f"invalid {axis} field")
        if offset < 0 or offset + np.dtype(fmt).itemsize > stride:
            raise ValueError(f"{axis} field lies outside the point stride")
        offsets.append(offset)
        formats.append(fmt)

    # The logger applies extrinsics to XYZ and serializes an identity pose.
    pose = message.get("pose")
    if pose is not None:
        position = pose["position"]
        orientation = pose["orientation"]
        if (any(position[axis] != 0 for axis in "xyz")
                or any(orientation[axis] != 0 for axis in "xyz")
                or abs(orientation["w"]) != 1):
            raise ValueError("expected logger point clouds with an identity pose")

    raw = base64.b64decode(message["data"], validate=True)
    if len(raw) % stride:
        raise ValueError("point data length is not a multiple of point_stride")
    dtype = np.dtype({
        "names": ["x", "y", "z"], "formats": formats,
        "offsets": offsets, "itemsize": stride,
    })
    points = np.frombuffer(raw, dtype=dtype)
    xyz = np.column_stack((points["x"], points["y"], points["z"]))
    return xyz[np.isfinite(xyz).all(axis=1)]


def read_scans(path, topic):
    found = False
    with path.open("rb") as stream:
        for schema, channel, message in make_reader(stream).iter_messages(
            topics=[topic]
        ):
            found = True
            if (schema is None or schema.name != "foxglove.PointCloud"
                    or channel.message_encoding != "json"):
                raise ValueError(f"topic {topic!r} must contain JSON foxglove.PointCloud messages")
            try:
                yield message.log_time, message.publish_time, decode_xyz(message.data)
            except (ValueError, KeyError, TypeError, binascii.Error) as exc:
                raise ValueError(
                    f"malformed cloud on {topic!r} at MCAP log time {message.log_time}: {exc}"
                ) from exc
    if not found:
        raise ValueError(f"no messages found on topic {topic!r}")


def downsample(xyz, voxel_size):
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    return cloud.voxel_down_sample(voxel_size)


def estimate_normals(cloud, voxel_size):
    cloud.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=3 * voxel_size, max_nn=30)
    )


def match(source, target, initial, distance):
    estimate = registration.TransformationEstimationPointToPlane(
        registration.HuberLoss(distance / 2)
    )
    coarse = registration.registration_icp(
        source, target, 2 * distance, initial, estimate
    )
    return registration.registration_icp(
        source, target, distance, coarse.transformation, estimate
    )


@dataclass
class MatchQuality:
    fitness: float
    rmse: float
    inliers: int
    observability: float | None = None
    rejection: str | None = None


def assess_match(source, target, result, overlap, max_rmse, min_observability):
    quality = MatchQuality(
        result.fitness, result.inlier_rmse, len(result.correspondence_set)
    )
    if not np.isfinite(result.transformation).all() or not all(
        math.isfinite(value) for value in (quality.fitness, quality.rmse)
    ):
        quality.rejection = "nonfinite_registration"
    elif quality.inliers < 30:
        quality.rejection = "too_few_inliers"
    elif quality.fitness < overlap:
        quality.rejection = "low_overlap"
    elif quality.rmse > max_rmse:
        quality.rejection = "high_rmse"
    else:
        correspondence = np.asarray(result.correspondence_set)
        relative = (
            np.asarray(source.points)[correspondence[:, 0]]
            @ result.transformation[:3, :3].T
        )
        normals = np.asarray(target.normals)[correspondence[:, 1]]
        # Compare rotation and translation at the RMS range of the inliers.
        radius = max(0.1, np.sqrt(np.mean(np.sum(relative**2, axis=1))))
        jacobian = np.column_stack((np.cross(relative, normals) / radius, normals))
        eigenvalues = np.linalg.eigvalsh(jacobian.T @ jacobian)
        quality.observability = (
            float(max(0.0, eigenvalues[0]) / eigenvalues[-1])
            if eigenvalues[-1] > 0 else 0.0
        )
        if quality.observability < min_observability:
            quality.rejection = "unconstrained_motion"
    return quality


def transform_points(cloud, transform):
    return np.asarray(cloud.points) @ transform[:3, :3].T + transform[:3, 3]


def local_map(clouds, graph, size, voxel_size):
    anchor = np.linalg.inv(graph.nodes[-1].pose)
    start = max(0, len(clouds) - size)
    xyz = np.concatenate([
        transform_points(clouds[index], anchor @ graph.nodes[index].pose)
        for index in range(start, len(clouds))
    ])
    target = downsample(xyz, voxel_size)
    estimate_normals(target, voxel_size)
    return target


def predict_motion(previous_motion, times, now):
    if len(times) < 2:
        return np.eye(4)
    elapsed = times[-1] - times[-2]
    if elapsed <= 0 or now <= times[-1]:
        return previous_motion
    # Bound extrapolation across packet gaps before trying the last pose.
    scale = min(3.0, (now - times[-1]) / elapsed)
    prediction = np.eye(4)
    rotation = Rotation.from_matrix(previous_motion[:3, :3])
    prediction[:3, :3] = Rotation.from_rotvec(
        rotation.as_rotvec() * scale
    ).as_matrix()
    prediction[:3, 3] = scale * previous_motion[:3, 3]
    return prediction


def add_loop_closures(graph, clouds, args, distance):
    if len(clouds) < 11:
        return 0
    positions = np.array([node.pose[:3, 3] for node in graph.nodes])
    trajectory = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(positions))
    neighbors = o3d.geometry.KDTreeFlann(trajectory)
    overlap = max(args.min_overlap, 0.65)
    added = 0
    for current in range(10, len(clouds)):
        _, nearby, _ = neighbors.search_radius_vector_3d(positions[current], 1.0)
        candidates = [prior for prior in nearby if current - prior >= 10]
        for prior in candidates[:3]:
            initial = np.linalg.solve(graph.nodes[prior].pose, graph.nodes[current].pose)
            result = match(clouds[current], clouds[prior], initial, distance)
            if assess_match(clouds[current], clouds[prior], result, overlap,
                            args.max_rmse, args.min_observability).rejection:
                continue
            reverse = registration.evaluate_registration(
                clouds[prior], clouds[current], distance,
                np.linalg.inv(result.transformation),
            )
            if assess_match(clouds[prior], clouds[current], reverse, overlap,
                            args.max_rmse, args.min_observability).rejection:
                continue
            correction = np.linalg.solve(initial, result.transformation)
            angle = math.acos(np.clip((np.trace(correction[:3, :3]) - 1) / 2, -1, 1))
            if np.linalg.norm(correction[:3, 3]) > 0.5 or angle > math.radians(30):
                continue
            information = registration.get_information_matrix_from_point_clouds(
                clouds[current], clouds[prior], distance, result.transformation
            )
            graph.edges.append(registration.PoseGraphEdge(
                current, prior, result.transformation, information, uncertain=True
            ))
            added += 1
            break
    return added


def skipped_intervals(scans):
    intervals = []
    start = None
    for index, scan in enumerate(scans):
        if scan["status"] == "rejected":
            if start is None:
                start = index
        elif start is not None:
            intervals.append((start, index - 1))
            start = None
    if start is not None:
        intervals.append((start, len(scans) - 1))
    return [
        {
            "first_scan": a + 1, "last_scan": b + 1, "count": b - a + 1,
            "first_log_time_ns": scans[a]["log_time_ns"],
            "last_log_time_ns": scans[b]["log_time_ns"],
            "recovered": b < len(scans) - 1,
        }
        for a, b in intervals
    ]


def build_map(args):
    graph = registration.PoseGraph()
    clouds, accepted_scan_times, scans = [], [], []
    target = None
    previous_motion = np.eye(4)
    distance = 2.5 * args.voxel_size
    for log_time, publish_time, xyz in read_scans(args.input, args.topic):
        entry = {
            "scan": len(scans) + 1, "log_time_ns": log_time,
            "publish_time_ns": publish_time,
        }
        scans.append(entry)
        cloud = downsample(xyz, args.voxel_size)
        if len(cloud.points) < 30:
            entry.update(status="rejected", reason="too_few_points")
            continue

        if not clouds:
            graph.nodes.append(registration.PoseGraphNode(np.eye(4)))
        else:
            prediction = predict_motion(previous_motion, accepted_scan_times, publish_time)
            result = match(cloud, target, prediction, distance)
            quality = assess_match(cloud, target, result, args.min_overlap,
                                   args.max_rmse, args.min_observability)
            if quality.rejection and not np.allclose(prediction, np.eye(4)):
                retry = match(cloud, target, np.eye(4), distance)
                retry_quality = assess_match(
                    cloud, target, retry, args.min_overlap, args.max_rmse,
                    args.min_observability,
                )
                if not retry_quality.rejection or retry_quality.inliers > quality.inliers:
                    result, quality = retry, retry_quality

            entry.update(
                fitness=quality.fitness if math.isfinite(quality.fitness) else None,
                rmse_m=quality.rmse if math.isfinite(quality.rmse) else None,
                inliers=quality.inliers, observability=quality.observability,
            )
            if quality.rejection:
                entry.update(status="rejected", reason=quality.rejection)
                continue

            motion = result.transformation
            pose = graph.nodes[-1].pose @ motion
            information = registration.get_information_matrix_from_point_clouds(
                cloud, target, distance, motion
            )
            graph.edges.append(registration.PoseGraphEdge(
                len(clouds), len(clouds) - 1, motion, information
            ))
            graph.nodes.append(registration.PoseGraphNode(pose))
            previous_motion = motion
        estimate_normals(cloud, args.voxel_size)
        clouds.append(cloud)
        accepted_scan_times.append(publish_time)
        entry.update(status="accepted")
        target = local_map(clouds, graph, args.submap_scans, args.voxel_size)

    gaps = skipped_intervals(scans)
    longest_gap = max((gap["count"] for gap in gaps), default=0)
    trailing_gap = gaps[-1]["count"] if gaps and not gaps[-1]["recovered"] else 0
    error = None
    if len(clouds) < 2:
        error = f"need at least two aligned scans, accepted {len(clouds)}"
    elif trailing_gap >= args.max_trailing_gap:
        error = f"tracking lost: {trailing_gap} consecutive scans rejected at the end"
    closures = retained = 0
    if not error or (args.allow_partial and len(clouds) >= 2):
        closures = add_loop_closures(graph, clouds, args, distance)
        if closures:
            registration.global_optimization(
                graph,
                registration.GlobalOptimizationLevenbergMarquardt(),
                registration.GlobalOptimizationConvergenceCriteria(),
                registration.GlobalOptimizationOption(
                    max_correspondence_distance=distance, reference_node=0
                ),
            )
            retained = sum(edge.uncertain for edge in graph.edges)

    poses = iter(graph.nodes)
    for scan in scans:
        if scan["status"] == "accepted":
            scan["map_from_scan"] = next(poses).pose.tolist()
    rejected = Counter(scan["reason"] for scan in scans if scan["status"] == "rejected")
    report = {
        "input": str(args.input), "topic": args.topic, "map_frame": "first_accepted_scan",
        "aligned_scans": len(clouds), "rejected_scans": sum(rejected.values()),
        "rejection_reasons": dict(rejected), "longest_rejected_run": longest_gap,
        "trailing_rejected_run": trailing_gap, "skipped_intervals": gaps,
        "loop_closures_added": closures, "loop_closures_retained": retained,
        "tracking_error": error, "scans": scans,
    }
    report_path = args.output.with_suffix(".trajectory.json")
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Wrote trajectory and scan diagnostics to {report_path}.")
    if error:
        if not args.allow_partial or len(clouds) < 2:
            raise ValueError(error)
        print(f"Warning: exporting a partial map ({error}).", file=sys.stderr)

    xyz = np.concatenate([
        transform_points(cloud, node.pose)
        for cloud, node in zip(clouds, graph.nodes, strict=True)
    ])
    merged = downsample(xyz, args.voxel_size)
    if not o3d.io.write_point_cloud(str(args.output), merged, write_ascii=False):
        raise OSError(f"could not write {args.output}")
    print(
        f"Wrote {len(merged.points)} points to {args.output} in the first scan frame "
        f"({len(clouds)} aligned, {sum(rejected.values())} skipped, "
        f"longest gap {longest_gap}, {retained}/{closures} loop closures retained)."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, metavar="RECORDING.mcap")
    parser.add_argument("output", type=Path, metavar="MAP.pcd")
    parser.add_argument("--topic", default="lidar_deskewed")
    parser.add_argument("--voxel-size", type=float, default=0.08, help="voxel size in meters")
    parser.add_argument("--min-overlap", type=float, default=0.35, help="minimum ICP inlier fraction")
    parser.add_argument("--max-rmse", type=float, default=0.08, help="maximum ICP inlier RMSE in meters")
    parser.add_argument("--submap-scans", type=int, default=8,
                        help="recent aligned scans to use as the ICP target")
    parser.add_argument("--min-observability", type=float, default=0.001,
                        help="minimum normalized ICP Hessian eigenvalue ratio")
    parser.add_argument("--max-trailing-gap", type=int, default=10,
                        help="number of consecutive final rejections that fail the run")
    parser.add_argument("--allow-partial", action="store_true",
                        help="export a partial map if tracking remains lost")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".pcd":
        parser.error("output must have a .pcd extension")
    if not math.isfinite(args.voxel_size) or args.voxel_size <= 0:
        parser.error("--voxel-size must be finite and positive")
    if not 0 < args.min_overlap <= 1:
        parser.error("--min-overlap must be greater than zero and at most one")
    if not math.isfinite(args.max_rmse) or args.max_rmse <= 0:
        parser.error("--max-rmse must be finite and positive")
    if args.submap_scans < 1 or args.max_trailing_gap < 1:
        parser.error("--submap-scans and --max-trailing-gap must be positive")
    if not 0 < args.min_observability <= 1:
        parser.error("--min-observability must be greater than zero and at most one")
    try:
        build_map(args)
    except (OSError, ValueError, McapError, RuntimeError) as exc:
        print(f"mcap_to_map: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
