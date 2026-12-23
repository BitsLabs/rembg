// This digest binds the graph, model profile, layout and ordered chunk hashes.
export const manifestHash = "8bd78847760534004f638a31531488cfacdfd25d315d4a2ff4b3d808365e72a9";
const chunkSize = 4 * 1024 * 1024;
const profiles = {
  isnet: {hash: manifestHash, format:"isnet-10-v1", size:178648008, budget:60000000},
  bria: {hash:"287816f358704f8a797de7752f7c72d30ad6cbd250ccd162cb80a654d4097413",
    format:"bria-16-v1",size:1024679536,budget:650000000},
};
// Each block contains one FP32 scale and 128 signed values.
const blockBytes = manifest => manifest.format === "bria-16-v1" ? 260 : 164;

export async function sha256(bytes) {
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(hash), byte => byte.toString(16).padStart(2, "0")).join("");
}

export async function readManifest(bytes, profile = "isnet") {
  if (bytes.byteLength > 65536 || await sha256(bytes) !== profiles[profile]?.hash) {
    throw new Error("Invalid model manifest digest");
  }
  return JSON.parse(new TextDecoder().decode(bytes));
}

function packedSize(manifest) {
  const profile = Object.values(profiles).find(p => p.format === manifest.format);
  if (!profile || manifest.size !== profile.size) {
    throw new Error("Unsupported model or graph length");
  }
  const recordSize = blockBytes(manifest);
  let remaining = profile.size;
  let packed = 0;
  for (const [raw, groups] of manifest.steps) {
    if (!Number.isSafeInteger(raw) || !Number.isSafeInteger(groups) ||
        raw < 0 || groups < 1 || raw + groups * 512 > remaining) {
      throw new Error("Invalid weight span");
    }
    remaining -= raw + groups * 512;
    packed += raw + groups * recordSize;
  }
  packed += remaining;
  if (packed > profile.budget || manifest.parts.length !== Math.ceil(packed / chunkSize)) {
    throw new Error("Invalid package length");
  }
  return packed;
}

export function restoreGroups(data, start, count, output, position, recordSize) {
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  for (let group = 0; group < count; group++, start += recordSize) {
    const scale = view.getFloat32(start, true);
    if (recordSize === 260) {
      for (let i = 0; i < 128; i++) {
        output.setFloat32(position, view.getInt16(start + 4 + i * 2, true) * scale, true);
        position += 4;
      }
      continue;
    }
    for (let i = 0; i < 128; i++) {
      const high = (data[start + 4 + (i >> 2)] >> (2 * (i % 4))) & 3;
      const code = high * 256 + data[start + 36 + i];
      output.setFloat32(position, (code - 512) * scale, true);
      position += 4;
    }
  }
}

// readPart returns one Uint8Array from local storage or an installation source.
export async function unpack(manifest, readPart, onProgress) {
  let remaining = packedSize(manifest);
  const recordSize = blockBytes(manifest);
  const graphSize = manifest.size;
  const graph = new Uint8Array(graphSize);
  const output = new DataView(graph.buffer);
  let position = 0;
  let step = 0;
  let [raw, groups] = manifest.steps[0];
  let carry = new Uint8Array(0);

  let completed = 0;
  for (const hash of manifest.parts) {
    let chunk = await readPart(hash);
    if (manifest.format.startsWith("bria-")) {
      if (await sha256(chunk) !== hash) throw Error("Invalid compressed model chunk");
      const stream = new Blob([chunk]).stream().pipeThrough(new DecompressionStream("gzip"));
      chunk = new Uint8Array(await new Response(stream).arrayBuffer());
    } else if (await sha256(chunk) !== hash) {
      throw Error("Invalid model chunk " + hash);
    }
    if (chunk.length !== Math.min(remaining, chunkSize)) {
      throw new Error("Invalid model chunk " + hash);
    }
    remaining -= chunk.length;
    const data = new Uint8Array(carry.length + chunk.length);
    data.set(carry);
    data.set(chunk, carry.length);
    let offset = 0;
    while (offset < data.length) {
      if (raw) {
        const count = Math.min(raw, data.length - offset);
        graph.set(data.subarray(offset, offset + count), position);
        position += count;
        offset += count;
        raw -= count;
      } else if (groups) {
        const count = Math.min(groups, Math.floor((data.length - offset) / recordSize));
        if (count === 0) break;
        restoreGroups(data, offset, count, output, position, recordSize);
        offset += count * recordSize;
        position += count * 512;
        groups -= count;
      } else {
        [raw, groups] = manifest.steps[++step] ?? [graphSize - position, 0];
      }
    }
    // Retain only a partial record across chunk boundaries.
    carry = data.slice(offset);
    onProgress?.(++completed, manifest.parts.length);
  }
  if (position !== graphSize || carry.length || await sha256(graph) !== manifest.hash) {
    throw new Error("Reconstructed graph failed verification");
  }
  return graph;
}
