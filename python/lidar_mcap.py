"""Read JSON Foxglove clouds from lidar_mcap_logger."""

import base64
import binascii
import json

import numpy as np
from mcap.reader import make_reader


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
