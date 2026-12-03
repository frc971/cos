"""Build a first-scan-frame PCD map from the LiDAR logger's deskewed clouds."""

# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "mcap",
#     "numpy",
#     "open3d==0.19.0",
#     "zstandard",
# ]
# ///

import argparse
import base64
import binascii
import json
import math
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from mcap.exceptions import McapError
from mcap.reader import make_reader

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
                yield decode_xyz(message.data)
            except (ValueError, KeyError, TypeError, binascii.Error) as exc:
                raise ValueError(
                    f"malformed cloud on {topic!r} at MCAP log time {message.log_time}: {exc}"
                ) from exc
    if not found:
        raise ValueError(f"no messages found on topic {topic!r}")


def prepare_cloud(xyz, voxel_size):
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    cloud = cloud.voxel_down_sample(voxel_size)
    if len(cloud.points) < 30:
        return None
    cloud.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=3 * voxel_size, max_nn=30)
    )
    return cloud


def match(source, target, initial, distance):
    estimate = registration.TransformationEstimationPointToPlane()
    coarse = registration.registration_icp(
        source, target, 2 * distance, initial, estimate
    )
    return registration.registration_icp(
        source, target, distance, coarse.transformation, estimate
    )


def accepted(result, overlap, max_rmse):
    return (
        np.isfinite(result.transformation).all()
        and result.fitness >= overlap
        and result.inlier_rmse <= max_rmse
        and len(result.correspondence_set) >= 30
    )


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
            if not accepted(result, overlap, args.max_rmse):
                continue
            reverse = registration.evaluate_registration(
                clouds[prior], clouds[current], distance,
                np.linalg.inv(result.transformation),
            )
            if not accepted(reverse, overlap, args.max_rmse):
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


def build_map(args):
    graph = registration.PoseGraph()
    clouds = []
    previous_motion = np.eye(4)
    distance = 2.5 * args.voxel_size
    skipped = 0
    for xyz in read_scans(args.input, args.topic):
        cloud = prepare_cloud(xyz, args.voxel_size)
        if cloud is None:
            skipped += 1
            continue
        if not clouds:
            graph.nodes.append(registration.PoseGraphNode(np.eye(4)))
        else:
            result = match(cloud, clouds[-1], previous_motion, distance)
            if not accepted(result, args.min_overlap, args.max_rmse):
                skipped += 1
                continue
            previous_motion = result.transformation
            # ICP maps current coordinates into the previous accepted scan.
            pose = graph.nodes[-1].pose @ previous_motion
            information = registration.get_information_matrix_from_point_clouds(
                cloud, clouds[-1], distance, previous_motion
            )
            graph.edges.append(registration.PoseGraphEdge(
                len(clouds), len(clouds) - 1, previous_motion, information
            ))
            graph.nodes.append(registration.PoseGraphNode(pose))
        clouds.append(cloud)

    if len(clouds) < 2:
        raise ValueError(
            f"need at least two aligned scans, accepted {len(clouds)} and skipped {skipped}"
        )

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

    xyz = np.concatenate([
        np.asarray(cloud.transform(node.pose).points)
        for cloud, node in zip(clouds, graph.nodes, strict=True)
    ])
    merged = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    merged = merged.voxel_down_sample(args.voxel_size)
    # Only XYZ is needed for the fixed registration target.
    if not o3d.io.write_point_cloud(str(args.output), merged, write_ascii=False):
        raise OSError(f"could not write {args.output}")
    print(
        f"Wrote {len(merged.points)} points to {args.output} in the first scan frame "
        f"({len(clouds)} scans aligned, {skipped} skipped, {closures} loop closures added)."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, metavar="RECORDING.mcap")
    parser.add_argument("output", type=Path, metavar="MAP.pcd")
    parser.add_argument("--topic", default="lidar_deskewed")
    parser.add_argument("--voxel-size", type=float, default=0.08, help="voxel size in meters")
    parser.add_argument("--min-overlap", type=float, default=0.35, help="minimum ICP inlier fraction")
    parser.add_argument("--max-rmse", type=float, default=0.08, help="maximum ICP inlier RMSE in meters")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".pcd":
        parser.error("output must have a .pcd extension")
    if not math.isfinite(args.voxel_size) or args.voxel_size <= 0:
        parser.error("--voxel-size must be finite and positive")
    if not 0 < args.min_overlap <= 1:
        parser.error("--min-overlap must be greater than zero and at most one")
    if not math.isfinite(args.max_rmse) or args.max_rmse <= 0:
        parser.error("--max-rmse must be finite and positive")
    try:
        build_map(args)
    except (OSError, ValueError, McapError, RuntimeError) as exc:
        print(f"mcap_to_map: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
