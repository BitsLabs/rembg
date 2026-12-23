"""Pack the ISNet General Use checkpoint into 10-bit weights for the browser."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx

CHUNK_SIZE = 4 * 1024 * 1024
ISNET_SHA256 = "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fit_scales(weights, scales):
    """Try nearby quantizer steps, keeping the lowest weight error per block."""
    best = scales.copy()
    error = np.full(len(scales), np.inf)
    for shift in (0, -1, 1, -2, 2, 4, 8):
        trial = scales * np.float32(511 / (511 - shift))
        codes = np.clip(np.rint(weights / trial[:, None]), -512, 511)
        delta = weights - codes * trial[:, None]
        cost = np.sum(delta * delta, axis=1, dtype=np.float64)
        better = cost < error
        best[better] = trial[better]
        error[better] = cost[better]
    return best


def quantize(raw, *, optimize=False):
    weights = np.frombuffer(raw, dtype="<f4").reshape(-1, 128)
    scales = np.maximum(np.abs(weights).max(axis=1) / 511, 1e-15).astype("<f4")
    if optimize:
        scales = fit_scales(weights, scales)
    codes = (
        np.clip(np.rint(weights / scales[:, None]), -512, 511).astype(np.int16) + 512
    )
    records = np.empty((len(scales), 164), dtype=np.uint8)
    records[:, :4] = scales.view(np.uint8).reshape(-1, 4)
    # Pack four high two-bit fields into each byte, least significant first.
    high = (codes >> 8).reshape(-1, 32, 4)
    records[:, 4:36] = high @ np.array([1, 4, 16, 64], dtype=np.int16)
    records[:, 36:] = codes & 255
    restored = ((codes - 512) * scales[:, None]).astype("<f4")
    return records.tobytes(), restored.tobytes()


def pack(source, target, *, detail=False):
    original = source.read_bytes()
    if digest(original) != ISNET_SHA256:
        raise ValueError("Expected the rembg ISNet General Use FP32 checkpoint")
    graph = onnx.load_model_from_string(original)
    # With detail, keep the highest-resolution encoder and final decoder
    # filters in FP32, except the large decoder input projection.
    preserve = {
        node.input[1]
        for node in graph.graph.node
        if detail
        and node.op_type == "Conv"
        and node.name.startswith(("/stage1/", "/stage1d/"))
        and not node.name.startswith("/stage1d/rebnconvin/")
    }
    spans = []
    for tensor in graph.graph.initializer:
        raw = tensor.raw_data
        if (
            tensor.name in preserve
            or tensor.data_type != onnx.TensorProto.FLOAT
            or len(raw) < 4096
            or len(raw) % 512
        ):
            continue
        offset = original.index(raw)
        encoded, tensor.raw_data = quantize(raw, optimize=detail)
        spans.append((offset, len(raw), encoded))

    # Confirm all replacement offsets against a separately serialized ONNX graph.
    restored = graph.SerializeToString()
    cursor = 0
    payload = bytearray()
    steps = []
    for offset, length, encoded in sorted(spans):
        if offset < cursor or original[cursor:offset] != restored[cursor:offset]:
            raise ValueError("Invalid initializer layout")
        steps.append([offset - cursor, length // 512])
        payload.extend(original[cursor:offset])
        payload.extend(encoded)
        cursor = offset + length
    if original[cursor:] != restored[cursor:]:
        raise ValueError("Unexpected data following the final tensor")
    payload.extend(original[cursor:])

    parts = []
    for start in range(0, len(payload), CHUNK_SIZE):
        chunk = payload[start : start + CHUNK_SIZE]
        name = digest(chunk)
        (target / name).write_bytes(chunk)
        parts.append(name)
    manifest = {
        "format": "isnet-10-v1",
        "source": ISNET_SHA256,
        "size": len(original),
        "hash": digest(restored),
        "steps": steps,
        "parts": parts,
    }
    metadata = json.dumps(manifest, separators=(",", ":")).encode()
    total = len(payload) + len(metadata)
    if total > 60_000_000:
        raise ValueError(f"Pack is {total} bytes, over the 60 MB limit")
    (target / "manifest.json").write_bytes(metadata)
    print(f"{total} bytes, manifest SHA-256 {digest(metadata)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--detail",
        action="store_true",
        help="Keep outer stages in FP32 and optimize scales (not accepted by unpack.mjs)",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        pack(args.source, Path(staging), detail=args.detail)
        Path(staging).rename(args.output)
    # Temporary folders are private. Let a web server read the pack.
    args.output.chmod(0o755)
