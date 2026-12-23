# Compact models for the browser

rembg's models are large downloads. These tools store the same networks in fewer bytes and rebuild them in the browser before inference. Nothing in the `rembg` package changes.

| Model | Original | Packed | Saving | Weights stored as |
| --- | ---: | ---: | ---: | --- |
| ISNet General Use | 178.6 MB | 59.0 MB | 67% | 10-bit |
| BRIA RMBG 2.0 | 1,024.3 MB | 449.5 MB | 56% | 16-bit, gzip |

Packing makes the download and storage smaller. It does not reduce memory use: the rebuilt graph is as large as the original and runs in 32-bit precision.

## Pack a model

Tested with Python 3.12, NumPy 2.5 and ONNX 1.24.0. Run from the repository root, with the original checkpoint in rembg's model folder. Packing BRIA needs several GB of memory.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy onnx==1.24.0 pytest
python -m compact.pack ~/.rembg/models/isnet-general-use/isnet-general-use.onnx isnet-pack
python -m compact.pack_bria ~/.rembg/models/bria-rmbg/bria-rmbg.onnx bria-pack
```

Each folder holds a `manifest.json` and parts of at most 4 MiB named by their SHA-256.

## Rebuild it in the browser

Serve the repository over HTTPS or localhost, which browsers require for hashing. For a page next to `unpack.mjs`:

```js
import {readManifest, unpack} from "./unpack.mjs";

const read = async name => new Uint8Array(await (await fetch("../isnet-pack/" + name)).arrayBuffer());
const manifest = await readManifest(await read("manifest.json"), "isnet"); // or "bria"
const graph = await unpack(manifest, read);
// Pass graph to ort.InferenceSession.create() from ONNX Runtime Web.
```

`readManifest` accepts only the two packs listed above. It rejects packs made with `--detail` or `--bits 10`. The 10-bit BRIA pack visibly changed one of our test photos, so we do not use it. BRIA parts are gzip files, so a Python built with a different zlib may produce other hashes, which are rejected too. `unpack` checks every part and the finished graph before returning it.

## How it works

Weights are split into groups of 128. Each group keeps one 32-bit scale and stores its values as 10-bit or 16-bit integers. Everything else in the file is copied exactly. For BRIA, the last two decoder stages are also split into horizontal strips to lower peak memory.

## Quality

Rounding is lossy. We compared the ISNet pack with the unpacked model in the browser on 130 images. In that check, 129 images stayed within the limits we set: an average mask difference of at most 0.5 out of 255 overall and 2 along edges. One image missed the overall limit at 0.59. BRIA has not had the same full check.

That measures only what packing changes, not how good a cutout is. On 128 labeled photos, the packed ISNet's median edge error was about 39, against 19 for the original BRIA model. Compare results on your own photos before relying on either pack.

## Test

```bash
pytest tests/test_compact.py
COMPACT_PACK=isnet-pack pytest tests/test_compact.py   # also rebuilds a real pack
```

The decoder tests need Node.js.

## Licenses

The code here is under the repository's [MIT License](../LICENSE.txt). No model weights are included. Weights keep their own terms:

- ISNet comes from [DIS](https://github.com/xuebinqin/DIS), whose code uses Apache License 2.0. The project does not state separate terms for the weights.
- [BRIA RMBG 2.0](https://huggingface.co/briaai/RMBG-2.0) is released under CC BY-NC 4.0 for non-commercial use. Commercial use needs an agreement with BRIA. A pack is a modified copy of those weights, so treat it under the same terms.
