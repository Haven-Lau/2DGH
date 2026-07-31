"""Compress a 2DGS/3DGS PLY (optionally with a `beta` column) into a compact
.bgsz file for the Spark-based web viewer at real-ty/spark/examples/beta-viewer/.

File layout (all little-endian):
    Header (16 bytes, NOT gzipped so the viewer can read it without inflating):
        0   4s   magic = b"BGSZ"
        4   u8   version = 1
        5   u8   flags: bit0 = hasBeta, bit1 = is2DGS, bits2-3 = shDegree (0-3)
        6   u32  numSplats
        10  6s   reserved (zero)
    Body: gzip-compressed, struct-of-arrays, in this exact order (all arrays
    length numSplats unless noted):
        pos_x, pos_y, pos_z          float16
        scale_0, scale_1             uint8  (log-quantized, see encode_log_scale8)
        scale_2                      uint8  (only present if NOT is2DGS)
        rot_x, rot_y, rot_z, rot_w   int8   (normalized quaternion * 127)
        opacity                      uint8  (activated/sigmoid value * 255)
        f_dc_r, f_dc_g, f_dc_b       int8   (raw SH DC term, see FDC_RANGE)
        f_rest_0 .. f_rest_{k-1}     int8   (raw SH higher-order terms, per
                                              coefficient, k = 9/24/45 for
                                              SH degree 1/2/3)
        beta                         uint8  (log-quantized, only if hasBeta)

Quantization ranges were chosen from real trained PLYs in this repo (see
2dnegs_experiments.md-style investigation): f_dc raw values reach ~7.7, f_rest
raw values reach ~0.85, so FDC_RANGE=8.0 and SH_REST_RANGE=2.0 leave headroom
without wasting precision. Scale and beta reuse the exact log-quantization
range the Spark viewer/renderer already use (LN_SCALE_MIN/MAX, BETA_MIN/MAX),
so a byte round-trips through both tools identically.

This is a bespoke format, not a general interchange format like .spz -- only
this repo's viewer can read it. That's the point: it has a slot for `beta`,
which no standard splat format does.
"""

import argparse
import gzip
import math
import os
import struct
import sys

import numpy as np

MAGIC = b"BGSZ"
VERSION = 1

LN_SCALE_MIN = -12.0
LN_SCALE_MAX = 9.0
FDC_RANGE = 8.0
SH_REST_RANGE = 2.0
BETA_MIN = 0.1
BETA_MAX = 64.0

PLY_TYPE_MAP = {
    "float": ("<f4", 4),
    "float32": ("<f4", 4),
    "double": ("<f8", 8),
    "float64": ("<f8", 8),
    "uchar": ("u1", 1),
    "uint8": ("u1", 1),
    "char": ("i1", 1),
    "int8": ("i1", 1),
    "ushort": ("<u2", 2),
    "uint16": ("<u2", 2),
    "short": ("<i2", 2),
    "int16": ("<i2", 2),
    "uint": ("<u4", 4),
    "uint32": ("<u4", 4),
    "int": ("<i4", 4),
    "int32": ("<i4", 4),
}


def read_binary_ply(path):
    with open(path, "rb") as f:
        header = b""
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: unexpected EOF in header")
            header += line
            if line.strip() == b"end_header":
                break
        header_text = header.decode("ascii", "ignore")

        if "binary_little_endian" not in header_text:
            raise ValueError(f"{path}: only binary_little_endian PLY is supported")

        count = None
        props = []
        in_vertex = False
        for line in header_text.splitlines():
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    count = int(parts[2])
            elif parts[0] == "property" and in_vertex:
                if parts[1] == "list":
                    raise ValueError(f"{path}: list properties not supported")
                props.append((parts[2], parts[1]))

        if count is None:
            raise ValueError(f"{path}: no vertex element found")

        dtype = np.dtype([(name, PLY_TYPE_MAP[t][0]) for name, t in props])
        body = f.read(count * dtype.itemsize)
        data = np.frombuffer(body, dtype=dtype, count=count)
        names = {name for name, _ in props}
        return data, names


def sh_degree_from_names(names):
    num_f_rest = 0
    while f"f_rest_{num_f_rest}" in names:
        num_f_rest += 1
    degree_by_count = {0: 0, 9: 1, 24: 2, 45: 3}
    if num_f_rest not in degree_by_count:
        raise ValueError(f"Unexpected f_rest count: {num_f_rest}")
    return degree_by_count[num_f_rest], num_f_rest


def encode_log_scale8(log_scale):
    n = (log_scale - LN_SCALE_MIN) / (LN_SCALE_MAX - LN_SCALE_MIN)
    n = np.clip(n, 0.0, 1.0)
    return (np.round(n * 254.0) + 1).astype(np.uint8)


def encode_signed8(value, value_range):
    n = np.clip(value / value_range, -1.0, 1.0)
    return np.round(n * 127.0).astype(np.int8)


def compress(input_path, output_path):
    data, names = read_binary_ply(input_path)
    n = len(data)
    has_beta = "beta" in names
    is2DGS = "scale_2" not in names
    sh_degree, num_f_rest = sh_degree_from_names(names)

    flags = (1 if has_beta else 0) | (2 if is2DGS else 0) | (sh_degree << 2)
    header = struct.pack("<4sBBI6s", MAGIC, VERSION, flags, n, b"\x00" * 6)

    chunks = []

    pos = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float32)
    for axis in range(3):
        chunks.append(pos[:, axis].astype(np.float16).tobytes())

    chunks.append(encode_log_scale8(data["scale_0"]).tobytes())
    chunks.append(encode_log_scale8(data["scale_1"]).tobytes())
    if not is2DGS:
        chunks.append(encode_log_scale8(data["scale_2"]).tobytes())

    quat = np.stack(
        [data["rot_1"], data["rot_2"], data["rot_3"], data["rot_0"]], axis=1
    ).astype(np.float32)
    quat_norm = np.linalg.norm(quat, axis=1, keepdims=True)
    quat_norm[quat_norm == 0] = 1.0
    quat = quat / quat_norm
    for axis in range(4):
        chunks.append(encode_signed8(quat[:, axis], 1.0).tobytes())

    opacity = 1.0 / (1.0 + np.exp(-data["opacity"].astype(np.float64)))
    chunks.append(np.round(np.clip(opacity, 0.0, 1.0) * 255.0).astype(np.uint8).tobytes())

    for ch in ("f_dc_0", "f_dc_1", "f_dc_2"):
        chunks.append(encode_signed8(data[ch].astype(np.float32), FDC_RANGE).tobytes())

    for i in range(num_f_rest):
        chunks.append(
            encode_signed8(data[f"f_rest_{i}"].astype(np.float32), SH_REST_RANGE).tobytes()
        )

    if has_beta:
        beta = np.clip(data["beta"].astype(np.float64), BETA_MIN, BETA_MAX)
        log_beta = np.log(beta)
        span = math.log(BETA_MAX) - math.log(BETA_MIN)
        norm = np.clip((log_beta - math.log(BETA_MIN)) / span, 0.0, 1.0)
        chunks.append(np.round(norm * 255.0).astype(np.uint8).tobytes())

    body = b"".join(chunks)
    compressed_body = gzip.compress(body, compresslevel=9)

    with open(output_path, "wb") as f:
        f.write(header)
        f.write(compressed_body)

    original_size = os.path.getsize(input_path)
    compressed_size = len(header) + len(compressed_body)
    print(
        f"{input_path} -> {output_path}\n"
        f"  splats: {n}  is2DGS: {is2DGS}  beta: {has_beta}  shDegree: {sh_degree}\n"
        f"  {original_size / 1e6:.2f} MB -> {compressed_size / 1e6:.2f} MB "
        f"({original_size / compressed_size:.1f}x)"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Input PLY file")
    parser.add_argument("-o", "--output", help="Output .bgsz file (default: alongside input)")
    args = parser.parse_args()

    output = args.output or os.path.splitext(args.input)[0] + ".bgsz"
    compress(args.input, output)


if __name__ == "__main__":
    main()
