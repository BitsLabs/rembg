"""Pack the BRIA RMBG 2.0 checkpoint into 16-bit weights for the browser."""

import argparse
from copy import deepcopy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import helper, numpy_helper

from .pack import CHUNK_SIZE, digest, quantize

BRIA = "5b486f08200f513f460da46dd701db5fbb47d79b4be4b708a19444bcd4e79958"


def strip_decoder(graph):
    # The last two decoder stages expand each output position into k*k samples.
    # Split only output rows. Each gather still reads the entire padded input,
    # including samples whose predicted coordinates cross the strip boundary.
    tensors = {v.name: v for v in graph.initializer}
    nodes = list(graph.node)
    skip = set()
    replace = {}
    for block, side in [(1, 256), (2, 128)]:
        for branch in range(3):
            prefix = f"/model/decoder/decoder_block{block}/dec_att/aspp_deforms.{branch}/atrous_conv/"
            group = [n for n in nodes if n.name.startswith(prefix)]
            lookup = {n.name[len(prefix) :]: n for n in group}
            final = lookup["Conv"]
            kernel = tensors[final.input[1]].dims[-1]
            if kernel == 1:
                continue
            rows = 8 if kernel >= 5 else 16
            roots = [lookup[k].output[0] for k in ("Add", "Reshape_18")]
            live = set(roots)
            body = []
            for n in group:
                if any(k in live for k in n.input):
                    body.append(n)
                    live.update(n.output)
                    skip.add(n.name)
            assert body[-1].name == final.name and len(body) > 30
            extra = []
            strips = []

            def constant(name, values):
                key = prefix + "strip_" + name
                if key not in tensors:
                    value = numpy_helper.from_array(
                        np.array(values, dtype=np.int64), key
                    )
                    graph.initializer.append(value)
                    tensors[key] = value
                return key

            for start in range(0, side, rows):
                suffix = f"_rows{start}"
                mapping = {}
                for key in roots:
                    mapping[key] = key + suffix
                    extra.append(
                        helper.make_node(
                            "Slice",
                            [
                                key,
                                constant(str(start), [start]),
                                constant(str(start + rows), [start + rows]),
                                constant("axis", [4]),
                            ],
                            [key + suffix],
                        )
                    )
                for orig in body:
                    n = deepcopy(orig)
                    n.name += suffix
                    for i, key in enumerate(n.input):
                        n.input[i] = mapping.get(key, key)
                    if n.op_type == "Reshape":
                        shape = numpy_helper.to_array(tensors[n.input[1]]).copy()
                        if len(shape) == 6 and shape[-1] == side:
                            shape[-2] = rows
                        elif len(shape) == 4 and shape[-1] == 1:
                            shape[-2] = kernel * kernel * side * rows
                        elif len(shape) == 4 and shape[-1] == side * kernel:
                            shape[-2] = rows * kernel
                        else:
                            raise ValueError((n.name, shape))
                        n.input[1] = constant(orig.name[len(prefix) :], shape)
                    for i, key in enumerate(n.output):
                        mapping[key] = key + suffix
                        n.output[i] = mapping[key]
                    extra.append(n)
                strips.append(mapping[final.output[0]])
            extra.append(helper.make_node("Concat", strips, list(final.output), axis=2))
            replace[final.name] = extra
    del graph.node[:]
    del graph.value_info[:]
    for n in nodes:
        if n.name in skip:
            graph.node.extend(replace.get(n.name, []))
        else:
            graph.node.append(n)
    used = {k for n in graph.node for k in n.input}
    for i in reversed(range(len(graph.initializer))):
        if graph.initializer[i].name not in used:
            del graph.initializer[i]


def quantize16(raw):
    weights = np.frombuffer(raw, dtype="<f4").reshape(-1, 128)
    scales = np.maximum(np.abs(weights).max(axis=1) / 32767, 1e-15).astype("<f4")
    codes = np.rint(weights / scales[:, None]).astype("<i2")
    records = np.empty((len(scales), 260), dtype=np.uint8)
    records[:, :4] = scales.view(np.uint8).reshape(-1, 4)
    records[:, 4:] = codes.view(np.uint8)
    return records.tobytes(), (codes * scales[:, None]).astype("<f4").tobytes()


def compress_part(data):
    # The published manifest hashes the gzip header too. Python versions
    # differ in the OS byte they emit for mtime=0. Preserve the original 03.
    part = gzip.compress(data, compresslevel=1, mtime=0)
    if part[9] != 3:
        part = part[:9] + bytes([3]) + part[10:]
    return part


def pack(path, root, bits):
    original = path.read_bytes()
    if digest(original) != BRIA:
        raise ValueError("Expected rembg BRIA RMBG 2.0")
    model = onnx.load_model_from_string(original)
    del original
    strip_decoder(model.graph)
    onnx.checker.check_model(model)
    print("Tiled nodes", len(model.graph.node), flush=True)
    weights = {n.input[1] for n in model.graph.node if n.op_type in ("MatMul", "Conv")}
    # Quantize learned matrices only. Geometry, masks, normalization constants,
    # bias and position tables are retained exactly.
    data = model.SerializeToString()
    spans = []
    cursor = 0
    for v in model.graph.initializer:
        if v.name not in weights or v.data_type != 1:
            continue
        raw = v.raw_data
        if len(raw) < 4096 or len(raw) % 512:
            continue
        offset = data.index(raw, cursor)
        encoded, v.raw_data = (quantize if bits == 10 else quantize16)(raw)
        spans.append((offset, len(raw), encoded))
        cursor = offset + len(raw)
    restored = model.SerializeToString()
    del model
    cursor = 0
    payload = bytearray()
    steps = []
    for offset, length, encoded in spans:
        if data[cursor:offset] != restored[cursor:offset]:
            raise ValueError("Invalid weight offset")
        payload.extend(data[cursor:offset])
        payload.extend(encoded)
        steps.append([offset - cursor, length // 512])
        cursor = offset + length
    if data[cursor:] != restored[cursor:]:
        raise ValueError("Invalid tail")
    payload.extend(data[cursor:])
    del data
    parts = []
    for i in range(0, len(payload), CHUNK_SIZE):
        part = compress_part(payload[i : i + CHUNK_SIZE])
        key = digest(part)
        (root / key).write_bytes(part)
        parts.append(key)
    metadata = json.dumps(
        dict(
            format=f"bria-{bits}-v1",
            source=BRIA,
            size=len(restored),
            hash=digest(restored),
            steps=steps,
            parts=parts,
        ),
        separators=(",", ":"),
    ).encode()
    (root / "manifest.json").write_bytes(metadata)
    print(
        "Graph",
        len(restored),
        "packed",
        sum(p.stat().st_size for p in root.iterdir()),
        "manifest",
        digest(metadata),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bits", type=int, choices=(10, 16), default=16)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output folder")
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        pack(args.source, Path(tmp), args.bits)
        Path(tmp).rename(args.output)
    # Temporary folders are private. Let a web server read the pack.
    args.output.chmod(0o755)
