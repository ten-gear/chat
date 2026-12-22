import {
    assertSameNumbers,
    parseTrainingState,
    weightTargets,
    writeParameter,
    type TrainingState,
} from "./checkpoint_format.js";
import { gpt2ModelConfig } from "./gpt2_config.js";
import { type ChatGPT2 } from "./model.js";

const WEIGHTS_REPO = "https://huggingface.co/alexwmson/TenGear-llm";
const WEIGHTS_BASE = `${WEIGHTS_REPO}/resolve/main`;
const MANIFEST_URL = `${WEIGHTS_BASE}/training-state.json`;
const TENSORS_URL = `${WEIGHTS_BASE}/model.safetensors`;
const WEIGHT_CACHE = "tengear-weights";

export type LoadProgress = {
    label: string;
    detail: string | null;
    fraction: number | null;
    received?: number;
    total?: number | null;
};

const CHECKPOINT_DETAIL = "Some simple sanity checks before downloading or loading the weights.";
const DOWNLOAD_DETAIL = "Weights are stored as FP16 on Hugging Face for speed.";
const EXPAND_DETAIL = "Each FP16 value is converted to FP32 so the WebGPU kernels can run.";

type Safetensor = {
    dtype: string;
    shape: number[];
    start: number;
    end: number;
};

const LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
const EXPAND_CHUNK = 1_048_576;

export async function readCheckpointManifest(onProgress?: (progress: LoadProgress) => void): Promise<TrainingState> {
    onProgress?.({
        label: "Reading checkpoint",
        detail: CHECKPOINT_DETAIL,
        fraction: null,
    });
    const { response, cached } = await cachedOrFetched(MANIFEST_URL, MANIFEST_URL, "training-state.json");
    if (cached) {
        onProgress?.({
            label: "Reading cached checkpoint",
            detail: CHECKPOINT_DETAIL,
            fraction: null,
        });
    }
    const state = parseTrainingState(await response.json());
    assertSameNumbers("model", gpt2ModelConfig, state.model);
    return state;
}

export async function loadBrowserWeights(
    model: ChatGPT2,
    state: TrainingState,
    onProgress: (progress: LoadProgress) => void,
): Promise<void> {
    const cacheKey = `${TENSORS_URL}?step=${state.step}`;
    const cache = await openWeightCache();
    const cached = cache ? await cache.match(cacheKey) : undefined;
    const response = cached ?? await fetchWeights(TENSORS_URL, "model.safetensors");
    if (response.body === null)
        throw new Error(`Could not download model.safetensors from ${WEIGHTS_REPO}.`);
    const storing = cached === undefined && cache
        ? cache.put(cacheKey, response.clone()).then(() => dropOtherSteps(cache, cacheKey)).catch(() => {})
        : Promise.resolve();
    const lengthHeader = response.headers.get("content-length");
    const declared = lengthHeader === null ? null : Number(lengthHeader);
    const total = declared !== null && Number.isFinite(declared) && declared >= 0 ? declared : null;
    const fromCache = cached !== undefined;
    const downloadLabel = fromCache ? "Loading cached weights" : "Downloading weights";
    onProgress({
        label: downloadLabel,
        detail: DOWNLOAD_DETAIL,
        fraction: total !== null && total > 0 ? 0 : null,
        received: 0,
        total,
    });
    const bytes = await readBody(response.body, total, (received, expected) => {
        onProgress({
            label: downloadLabel,
            detail: DOWNLOAD_DETAIL,
            fraction: expected !== null && expected > 0 ? Math.min(1, received / expected) : null,
            received,
            total: expected,
        });
    });
    await storing;
    const { tensors, data } = parseSafetensors(bytes);
    assertSafetensors(tensors, state);

    const targets = weightTargets(model, state);
    const totalValues = state.parameters.reduce((sum, record) => sum + record.numel, 0);
    let written = 0;
    for (let index = 0; index < state.parameters.length; index++) {
        const record = state.parameters[index]!;
        const tensor = tensors.get(record.name)!;
        const values = await expandFloat16(data.subarray(tensor.start, tensor.end), done => {
            onProgress({
                label: "Expanding weights",
                detail: EXPAND_DETAIL,
                fraction: (written + done) / totalValues,
            });
        });
        writeParameter(record.name, targets[index]!, values);
        written += record.numel;
        onProgress({
            label: "Expanding weights",
            detail: EXPAND_DETAIL,
            fraction: written / totalValues,
        });
        if (record.numel > EXPAND_CHUNK || index % 8 === 0 || index === state.parameters.length - 1)
            await pause();
    }
}

// Syncing function for weights so we don't have to download the weights every time the page is loaded
async function cachedOrFetched(networkUrl: string, cacheKey: string, label: string): Promise<{ response: Response; cached: boolean }> {
    const cache = await openWeightCache();
    const cached = cache ? await cache.match(cacheKey) : undefined;
    if (cached)
        return { response: cached, cached: true };
    const response = await fetchWeights(networkUrl, label);
    if (cache)
        void cache.put(cacheKey, response.clone()).catch(() => {});
    return { response, cached: false };
}

async function openWeightCache(): Promise<Cache | null> {
    if (typeof caches === "undefined")
        return null;
    try {
        return await caches.open(WEIGHT_CACHE);
    }
    catch {
        return null;
    }
}

async function dropOtherSteps(cache: Cache, current: string): Promise<void> {
    const keys = await cache.keys();
    await Promise.all(keys.map(request => {
        if (!request.url.includes("model.safetensors") || request.url === current)
            return;
        return cache.delete(request);
    }));
}

async function fetchWeights(url: string, label: string): Promise<Response> {
    let response: Response;
    try {
        response = await fetch(url);
    }
    catch {
        throw new Error(`Could not reach ${WEIGHTS_REPO} to download ${label}.`);
    }
    if (!response.ok)
        throw new Error(`Could not download ${label} from ${WEIGHTS_REPO} (${response.status}).`);
    return response;
}

function parseSafetensors(bytes: Uint8Array): { tensors: Map<string, Safetensor>; data: Uint8Array } {
    if (bytes.byteLength < 8)
        throw new Error("model.safetensors is too small");
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const headerLength = Number(view.getBigUint64(0, true));
    if (!Number.isSafeInteger(headerLength) || headerLength < 2 || 8 + headerLength > bytes.byteLength)
        throw new Error("model.safetensors header is invalid");
    let header: unknown;
    try {
        header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerLength)));
    }
    catch {
        throw new Error("model.safetensors header is not valid JSON");
    }
    if (!isRecord(header))
        throw new Error("model.safetensors header is invalid");
    const data = bytes.subarray(8 + headerLength);
    const tensors = new Map<string, Safetensor>();
    for (const [name, value] of Object.entries(header)) {
        if (name === "__metadata__")
            continue;
        if (!isRecord(value))
            throw new Error(`model.safetensors tensor ${name} is invalid`);
        const dtype = value.dtype;
        const shape = value.shape;
        const offsets = value.data_offsets;
        if (typeof dtype !== "string" || !Array.isArray(shape) || !Array.isArray(offsets) || offsets.length !== 2)
            throw new Error(`model.safetensors tensor ${name} is invalid`);
        if (shape.some(dim => typeof dim !== "number" || !Number.isInteger(dim) || dim < 0))
            throw new Error(`model.safetensors tensor ${name} has an invalid shape`);
        const start = offsets[0];
        const end = offsets[1];
        if (typeof start !== "number" || typeof end !== "number" || !Number.isInteger(start) || !Number.isInteger(end))
            throw new Error(`model.safetensors tensor ${name} has invalid offsets`);
        if (start < 0 || end < start || end > data.byteLength)
            throw new Error(`model.safetensors tensor ${name} points outside the file`);
        tensors.set(name, { dtype, shape: shape as number[], start, end });
    }
    return { tensors, data };
}

function assertSafetensors(tensors: Map<string, Safetensor>, state: TrainingState): void {
    if (tensors.size !== state.parameters.length)
        throw new Error(`model.safetensors has ${tensors.size} tensors, checkpoint has ${state.parameters.length}`);
    for (const record of state.parameters) {
        const tensor = tensors.get(record.name);
        if (tensor === undefined)
            throw new Error(`model.safetensors is missing ${record.name}`);
        if (tensor.dtype !== "F16")
            throw new Error(`model.safetensors stores ${record.name} as ${tensor.dtype}, expected float16`);
        if (tensor.shape.length !== record.shape.length || tensor.shape.some((dim, index) => dim !== record.shape[index]))
            throw new Error(`model.safetensors tensor ${record.name} shape does not match the checkpoint`);
        if ((tensor.end - tensor.start) !== record.numel * 2 || tensor.start % 2 !== 0)
            throw new Error(`model.safetensors tensor ${record.name} has an unexpected size`);
    }
}

async function expandFloat16(bytes: Uint8Array, onSlice: (done: number) => void): Promise<Float32Array> {
    if (bytes.byteLength % 2 !== 0)
        throw new Error("float16 tensor length is not even");
    const count = bytes.byteLength / 2;
    const out = new Float32Array(count);
    const bits = new Uint32Array(out.buffer);
    const aligned = LITTLE_ENDIAN && bytes.byteOffset % 2 === 0;
    const halves = aligned ? new Uint16Array(bytes.buffer, bytes.byteOffset, count) : null;
    const view = aligned ? null : new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (let start = 0; start < count; start += EXPAND_CHUNK) {
        const end = Math.min(count, start + EXPAND_CHUNK);
        for (let index = start; index < end; index++) {
            const half = halves !== null ? halves[index]! : view!.getUint16(index * 2, true);
            bits[index] = float16BitsToFloat32(half);
        }
        onSlice(end);
        if (end < count)
            await pause();
    }
    return out;
}

function float16BitsToFloat32(half: number): number {
    const sign = (half & 0x8000) << 16;
    const exponent = (half >>> 10) & 0x1f;
    const fraction = half & 0x3ff;
    if (exponent === 0x1f)
        return sign | 0x7f800000 | (fraction << 13);
    if (exponent === 0) {
        if (fraction === 0)
            return sign;
        let mantissa = fraction;
        let subnormal = 1;
        while ((mantissa & 0x400) === 0) {
            mantissa <<= 1;
            subnormal--;
        }
        return sign | ((subnormal + 112) << 23) | ((mantissa & 0x3ff) << 13);
    }
    return sign | ((exponent + 112) << 23) | (fraction << 13);
}

async function readBody(
    body: ReadableStream<Uint8Array>,
    expected: number | null,
    onBytes: (received: number, total: number | null) => void,
): Promise<Uint8Array> {
    const reader = body.getReader();
    if (expected !== null && Number.isFinite(expected) && expected >= 0) {
        const bytes = new Uint8Array(expected);
        let offset = 0;
        while (true) {
            const { done, value } = await reader.read();
            if (done)
                break;
            if (value === undefined)
                continue;
            if (offset + value.byteLength > bytes.byteLength)
                throw new Error(`model.safetensors is larger than its declared size of ${expected} bytes`);
            bytes.set(value, offset);
            offset += value.byteLength;
            onBytes(offset, expected);
        }
        if (offset !== expected)
            throw new Error(`model.safetensors is ${offset} bytes, expected ${expected}`);
        return bytes;
    }
    const chunks: Uint8Array[] = [];
    let received = 0;
    while (true) {
        const { done, value } = await reader.read();
        if (done)
            break;
        if (value === undefined)
            continue;
        chunks.push(value);
        received += value.byteLength;
        onBytes(received, null);
    }
    const bytes = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
        bytes.set(chunk, offset);
        offset += chunk.byteLength;
    }
    return bytes;
}

function pause(): Promise<void> {
    return new Promise(resolve => setTimeout(resolve, 0));
}

function isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === "object" && value !== null && !Array.isArray(value);
}
