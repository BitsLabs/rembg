"""Check that compact packs decode to the exact weights the packer measured."""

import gzip
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")
from compact import pack, pack_bria
from compact.pack import quantize
from compact.pack_bria import compress_part, quantize16

ROOT = Path(__file__).resolve().parents[1]
needs_node = pytest.mark.skipif(not shutil.which("node"), reason="Needs Node.js")


def weights():
    values = np.random.default_rng(27).normal(size=(100, 128)).astype("<f4")
    values[0] = 0
    values[1, 0] = -99
    values[2, 4] = 200
    return values


def node(script, *args):
    return subprocess.run(
        ["node", "--input-type=module", "-e", script, *map(str, args)],
        cwd=ROOT,
        capture_output=True,
        check=True,
        timeout=120,
    ).stdout


def test_optimized_scales_never_add_error():
    source = weights()

    def error(values):
        delta = np.frombuffer(values, dtype="<f4").reshape(source.shape) - source
        return np.sum(delta * delta, axis=1, dtype=np.float64)

    plain = error(quantize(source.tobytes())[1])
    tuned = error(quantize(source.tobytes(), optimize=True)[1])
    assert np.all(tuned <= plain) and np.any(tuned < plain)


@needs_node
@pytest.mark.parametrize("encode,size", [(quantize, 164), (quantize16, 260)])
def test_browser_decoder_matches_the_packer(tmp_path, encode, size):
    source = weights()
    packed, restored = encode(source.tobytes())
    assert len(packed) == size * len(source)
    levels = 511 if size == 164 else 32767
    limit = np.abs(source).max(axis=1, keepdims=True) / levels * 0.51
    assert np.all(
        np.abs(np.frombuffer(restored, "<f4").reshape(source.shape) - source) <= limit
    )
    (tmp_path / "packed").write_bytes(packed)
    decoded = node(
        """
        import {readFileSync, writeSync} from "node:fs";
        import {restoreGroups} from "./compact/unpack.mjs";
        const size = +process.argv[2], data = new Uint8Array(readFileSync(process.argv[1]));
        const count = data.length / size, output = new Uint8Array(count * 512);
        restoreGroups(data, 0, count, new DataView(output.buffer), 0, size);
        writeSync(1, output);
        """,
        tmp_path / "packed",
        size,
    )
    assert decoded == restored


@needs_node
def test_decoder_rejects_damaged_or_unknown_packs():
    messages = json.loads(node("""
            import {readManifest, unpack} from "./compact/unpack.mjs";
            const good = {format:"isnet-10-v1", size:178648008, steps:[[0, 1]], parts:[]};
            const chunked = {...good, steps:[[0, 348921]], parts:Array(14).fill("x")};
            const tries = [
              () => readManifest(new TextEncoder().encode("{}")),
              () => unpack({...good, format:"other"}),
              () => unpack({...good, size:2 ** 32}),
              () => unpack({...good, steps:[[0, 2 ** 32]]}),
              () => unpack({...good, steps:[[-1, 1]]}),
              () => unpack(good),
              () => unpack(chunked, () => new Uint8Array(1)),
            ];
            const messages = [];
            for (const attempt of tries)
              messages.push(await attempt().then(() => "accepted", error => error.message));
            console.log(JSON.stringify(messages));
            """))
    assert messages == [
        "Invalid model manifest digest",
        "Unsupported model or graph length",
        "Unsupported model or graph length",
        "Invalid weight span",
        "Invalid weight span",
        "Invalid package length",
        "Invalid model chunk x",
    ]


def test_packers_accept_only_the_measured_checkpoint(tmp_path):
    other = tmp_path / "other.onnx"
    other.write_bytes(b"not the checkpoint")
    with pytest.raises(ValueError, match="ISNet"):
        pack.pack(other, tmp_path)
    with pytest.raises(ValueError, match="BRIA"):
        pack_bria.pack(other, tmp_path, 16)


def test_gzip_header_hides_the_operating_system(monkeypatch):
    raw = b"browser weights" * 128
    expected = compress_part(raw)
    assert expected[9] == 3 and gzip.decompress(expected) == raw
    other = expected[:9] + b"\xff" + expected[10:]
    monkeypatch.setattr(gzip, "compress", lambda *args, **kwargs: other)
    assert compress_part(raw) == expected


@needs_node
@pytest.mark.skipif(not os.getenv("COMPACT_PACK"), reason="Set COMPACT_PACK to a pack")
def test_real_pack_restores_the_recorded_graph():
    folder = Path(os.environ["COMPACT_PACK"]).resolve()
    manifest = json.loads((folder / "manifest.json").read_text())
    result = json.loads(
        node(
            """
            import {readFileSync} from "node:fs";
            import {readManifest, sha256, unpack} from "./compact/unpack.mjs";
            const [folder, profile] = process.argv.slice(1);
            const read = name => new Uint8Array(readFileSync(folder + "/" + name));
            const manifest = await readManifest(read("manifest.json"), profile);
            const graph = await unpack(manifest, read);
            const damaged = read(manifest.parts[0]);
            damaged[0] ^= 1;
            const error = await unpack(manifest, () => damaged).catch(e => e.message);
            console.log(JSON.stringify({size:graph.length, hash:await sha256(graph), error}));
            """,
            folder,
            manifest["format"].split("-")[0],
        )
    )
    assert (result["size"], result["hash"]) == (manifest["size"], manifest["hash"])
    assert "chunk" in result["error"]
    for name in manifest["parts"]:
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == name
