import {
    assertSameNumbers,
    packedWeightShape,
    parseTrainingState,
    weightTargets,
    writePackedParameter,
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
    fromCache?: boolean;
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
    const { response, fromCache, total } = await openWeightResponse(state, onProgress);
    if (response.body === null)
        throw new Error(`Could not download model.safetensors from ${WEIGHTS_REPO}.`);
    const downloadLabel = fromCache ? "Loading cached weights" : "Downloading weights";
    const report = (progress: LoadProgress) => onProgress({ ...progress, fromCache });
    report({
        label: downloadLabel,
        detail: DOWNLOAD_DETAIL,
        fraction: total !== null && total > 0 ? 0 : null,
        received: 0,
        total,
    });

    const totalValues = state.parameters.reduce((sum, record) => sum + record.numel, 0);
    let written = 0;
    let readingHeader = true;
    const stream = new ByteStream(response.body, total, received => {
        report({
            label: readingHeader ? downloadLabel : "Expanding weights",
            detail: readingHeader ? DOWNLOAD_DETAIL : EXPAND_DETAIL,
            fraction: readingHeader
                ? (total !== null && total > 0 ? Math.min(1, received / total) : null)
                : written / totalValues,
            received,
            total,
        });
    });
    const headerLength = readHeaderLength(await stream.readExact(8), total);
    const tensors = parseSafetensorsHeader(await stream.readExact(headerLength));
    assertSafetensors(tensors, state);
    readingHeader = false;

    const targets = weightTargets(model, state);
    const packed = new Map(state.parameters.map((record, index) => [record.name, {
        record,
        tensor: targets[index]!,
    }]));
    const ordered = [...tensors.entries()].sort((left, right) => left[1].start - right[1].start || left[1].end - right[1].end);
    report({
        label: "Expanding weights",
        detail: EXPAND_DETAIL,
        fraction: 0,
        received: stream.received,
        total,
    });
    let cursor = 0;
    for (let index = 0; index < ordered.length; index++) {
        const [name, tensor] = ordered[index]!;
        if (tensor.start < cursor)
            throw new Error(`model.safetensors tensor ${name} overlaps the previous tensor`);
        if (tensor.start > cursor)
            await stream.skip(tensor.start - cursor);
        const target = packed.get(name);
        if (target === undefined)
            throw new Error(`model.safetensors tensor ${name} is not in the checkpoint`);
        const bytes = await stream.readExact(tensor.end - tensor.start);
        cursor = tensor.end;
        const layout = packedWeightShape(name, target.record.shape);
        const values = layout === null
            ? await expandFloat16(bytes, done => {
                report({
                    label: "Expanding weights",
                    detail: EXPAND_DETAIL,
                    fraction: (written + done) / totalValues,
                    received: stream.received,
                    total,
                });
            })
            : await expandFloat16Transposed(bytes, layout.inSize, layout.outSize, done => {
                report({
                    label: "Expanding weights",
                    detail: EXPAND_DETAIL,
                    fraction: (written + done) / totalValues,
                    received: stream.received,
                    total,
                });
            });
        writePackedParameter(name, target.tensor, values);
        written += target.record.numel;
        report({
            label: "Expanding weights",
            detail: EXPAND_DETAIL,
            fraction: written / totalValues,
            received: stream.received,
            total,
        });
        if (target.record.numel > EXPAND_CHUNK || index % 8 === 0 || index === ordered.length - 1)
            await pause();
    }
    await stream.finish();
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

async function openWeightResponse(
    state: TrainingState,
    onProgress: (progress: LoadProgress) => void,
): Promise<{ response: Response; fromCache: boolean; total: number | null }> {
    const cacheKey = `${TENSORS_URL}?step=${state.step}`;
    const cache = await openWeightCache();
    if (cache !== null) {
        const cached = await cache.match(cacheKey);
        if (cached !== undefined)
            return { response: cached, fromCache: true, total: contentLength(cached) };
        const fetched = await fetchWeights(TENSORS_URL, "model.safetensors");
        const total = contentLength(fetched);
        try {
            await cache.put(cacheKey, trackDownload(fetched, total, onProgress));
            await dropOtherSteps(cache, cacheKey);
            const stored = await cache.match(cacheKey);
            if (stored !== undefined)
                return { response: stored, fromCache: false, total: contentLength(stored) ?? total };
        }
        catch {
            // The first response body is consumed by cache.put, so a failed store retries the download.
        }
        const retry = await fetchWeights(TENSORS_URL, "model.safetensors");
        return { response: retry, fromCache: false, total: contentLength(retry) };
    }
    const fetched = await fetchWeights(TENSORS_URL, "model.safetensors");
    return { response: fetched, fromCache: false, total: contentLength(fetched) };
}

function trackDownload(
    response: Response,
    total: number | null,
    onProgress: (progress: LoadProgress) => void,
): Response {
    if (response.body === null)
        return response;
    let received = 0;
    onProgress({
        label: "Downloading weights",
        detail: DOWNLOAD_DETAIL,
        fraction: total !== null && total > 0 ? 0 : null,
        received: 0,
        total,
    });
    const reader = response.body.getReader();
    const body = new ReadableStream<Uint8Array>({
        async pull(controller) {
            const { done, value } = await reader.read();
            if (done) {
                controller.close();
                return;
            }
            if (value !== undefined && value.byteLength > 0) {
                received += value.byteLength;
                onProgress({
                    label: "Downloading weights",
                    detail: DOWNLOAD_DETAIL,
                    fraction: total !== null && total > 0 ? Math.min(1, received / total) : null,
                    received,
                    total,
                });
                controller.enqueue(value);
            }
        },
        cancel(reason) {
            return reader.cancel(reason);
        },
    });
    return new Response(body, {
        status: response.status,
        statusText: response.statusText,
        headers: response.headers,
    });
}

function contentLength(response: Response): number | null {
    const lengthHeader = response.headers.get("content-length");
    const declared = lengthHeader === null ? null : Number(lengthHeader);
    return declared !== null && Number.isFinite(declared) && declared >= 0 ? declared : null;
}

function readHeaderLength(prefix: Uint8Array, total: number | null): number {
    if (prefix.byteLength < 8)
        throw new Error("model.safetensors is too small");
    const view = new DataView(prefix.buffer, prefix.byteOffset, prefix.byteLength);
    const headerLength = Number(view.getBigUint64(0, true));
    if (!Number.isSafeInteger(headerLength) || headerLength < 2)
        throw new Error("model.safetensors header is invalid");
    if (total !== null && 8 + headerLength > total)
        throw new Error("model.safetensors header is invalid");
    return headerLength;
}

function parseSafetensorsHeader(bytes: Uint8Array): Map<string, Safetensor> {
    let header: unknown;
    try {
        header = JSON.parse(new TextDecoder().decode(bytes));
    }
    catch {
        throw new Error("model.safetensors header is not valid JSON");
    }
    if (!isRecord(header))
        throw new Error("model.safetensors header is invalid");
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
        if (start < 0 || end < start)
            throw new Error(`model.safetensors tensor ${name} points outside the file`);
        tensors.set(name, { dtype, shape: shape as number[], start, end });
    }
    return tensors;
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
    const halves = float16View(bytes, count);
    for (let start = 0; start < count; start += EXPAND_CHUNK) {
        const end = Math.min(count, start + EXPAND_CHUNK);
        for (let index = start; index < end; index++)
            bits[index] = float16BitsToFloat32(halves(index));
        onSlice(end);
        if (end < count)
            await pause();
    }
    return out;
}

async function expandFloat16Transposed(
    bytes: Uint8Array,
    inSize: number,
    outSize: number,
    onSlice: (done: number) => void,
): Promise<Float32Array> {
    if (bytes.byteLength % 2 !== 0)
        throw new Error("float16 tensor length is not even");
    const count = bytes.byteLength / 2;
    if (inSize * outSize !== count)
        throw new Error(`float16 tensor has ${count} values, expected ${inSize * outSize}`);
    const out = new Float32Array(count);
    const bits = new Uint32Array(out.buffer);
    const halves = float16View(bytes, count);
    for (let start = 0; start < count; start += EXPAND_CHUNK) {
        const end = Math.min(count, start + EXPAND_CHUNK);
        for (let src = start; src < end; src++) {
            const row = Math.trunc(src / outSize);
            const column = src - row * outSize;
            bits[column * inSize + row] = float16BitsToFloat32(halves(src));
        }
        onSlice(end);
        if (end < count)
            await pause();
    }
    return out;
}

function float16View(bytes: Uint8Array, count: number): (index: number) => number {
    const aligned = LITTLE_ENDIAN && bytes.byteOffset % 2 === 0;
    if (aligned) {
        const halves = new Uint16Array(bytes.buffer, bytes.byteOffset, count);
        return index => halves[index]!;
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    return index => view.getUint16(index * 2, true);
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

class ByteStream {
    received = 0;
    private readonly reader: ReadableStreamDefaultReader<Uint8Array>;
    private chunk: Uint8Array | null = null;
    private offset = 0;
    private ended = false;

    constructor(
        body: ReadableStream<Uint8Array>,
        private readonly expected: number | null,
        private readonly onBytes: (received: number) => void,
    ) {
        this.reader = body.getReader();
    }

    async readExact(count: number): Promise<Uint8Array> {
        const out = new Uint8Array(count);
        let filled = 0;
        while (filled < count) {
            if (!await this.fill())
                throw new Error("model.safetensors ended early");
            const take = Math.min(count - filled, this.chunk!.byteLength - this.offset);
            out.set(this.chunk!.subarray(this.offset, this.offset + take), filled);
            filled += take;
            this.consume(take);
        }
        return out;
    }

    async skip(count: number): Promise<void> {
        let left = count;
        while (left > 0) {
            if (!await this.fill())
                throw new Error("model.safetensors ended early");
            const take = Math.min(left, this.chunk!.byteLength - this.offset);
            left -= take;
            this.consume(take);
        }
    }

    async finish(): Promise<void> {
        while (await this.fill())
            this.consume(this.chunk!.byteLength - this.offset);
        if (this.expected !== null && this.received !== this.expected)
            throw new Error(`model.safetensors is ${this.received} bytes, expected ${this.expected}`);
    }

    private async fill(): Promise<boolean> {
        if (this.chunk !== null && this.offset < this.chunk.byteLength)
            return true;
        this.chunk = null;
        this.offset = 0;
        while (!this.ended) {
            const { done, value } = await this.reader.read();
            if (done) {
                this.ended = true;
                return false;
            }
            if (value !== undefined && value.byteLength > 0) {
                this.chunk = value;
                return true;
            }
        }
        return false;
    }

    private consume(count: number): void {
        this.offset += count;
        this.received += count;
        if (this.expected !== null && this.received > this.expected)
            throw new Error(`model.safetensors is larger than its declared size of ${this.expected} bytes`);
        this.onBytes(this.received);
    }
}

function pause(): Promise<void> {
    return new Promise(resolve => setTimeout(resolve, 0));
}

function isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === "object" && value !== null && !Array.isArray(value);
}
