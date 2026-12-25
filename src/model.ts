import {
    Layer,
    Model,
    Tensor,
    TensorData,
    writeStorage,
    type KvSlot,
} from "tengear";
import * as layers from "tengear";
import { gpt2ModelConfig } from "./gpt2_config.js";

const WEIGHT_STD = 0.02;

class ChatBlock extends Layer {
    readonly norm1: layers.LayerNorm;
    readonly attn: layers.MHAFlashAttention;
    readonly norm2: layers.LayerNorm;
    readonly mlp: layers.MLP;
    constructor(nEmbd: number, nHead: number, maxSeq: number, init: layers.WeightInit, residual: layers.WeightInit, dropout = 0) {
        super();
        this.norm1 = new layers.LayerNorm(nEmbd);
        this.attn = new layers.MHAFlashAttention(nEmbd, nHead, maxSeq, dropout, init, residual);
        this.norm2 = new layers.LayerNorm(nEmbd);
        this.mlp = new layers.MLP(nEmbd, 4, init, residual);
    }
    forward(input: Tensor): Tensor {
        const x = input.add(this.attn.forward(this.norm1.forward(input)));
        return x.add(this.mlp.forward(this.norm2.forward(x)));
    }
    forwardCached(input: Tensor, slot: KvSlot): Tensor {
        const x = input.add(this.attn.forward(this.norm1.forward(input), 0, slot));
        return x.add(this.mlp.forward(this.norm2.forward(x)));
    }
}

export class ChatGPT2 extends Model {
    readonly split: boolean;
    readonly embed: layers.Embedding | null;
    readonly embedLow: layers.Embedding | null;
    readonly embedHigh: layers.Embedding | null;
    readonly blocks: ChatBlock[];
    readonly norm: layers.LayerNorm;
    readonly head: layers.Linear | null;
    readonly headLow: layers.Linear | null;
    readonly headHigh: layers.Linear | null;
    readonly slots: { key: TensorData; value: TensorData }[];
    readonly vocab: number;
    readonly nEmbd: number;
    readonly vocabHalf: number;
    readonly maxSeq: number;
    length = 0;

    constructor(vocab: number, nEmbd: number, nHead: number, nLayer: number, maxSeq: number, split: boolean) {
        super();
        if (split && vocab % 2 !== 0)
            throw new Error("the chat vocabulary must split into two equal halves");
        const init = layers.normalParameter(WEIGHT_STD);
        const residual = layers.normalParameter(WEIGHT_STD / Math.sqrt(2 * nLayer));
        this.split = split;
        this.vocab = vocab;
        this.nEmbd = nEmbd;
        this.vocabHalf = vocab / 2;
        this.maxSeq = maxSeq;
        this.embed = split ? null : new layers.Embedding(vocab, nEmbd, init);
        this.embedLow = split ? new layers.Embedding(this.vocabHalf, nEmbd, init) : null;
        this.embedHigh = split ? new layers.Embedding(this.vocabHalf, nEmbd, init) : null;
        this.blocks = [];
        this.slots = [];
        const headDim = nEmbd / nHead;
        for (let i = 0; i < nLayer; i++) {
            const block = new ChatBlock(nEmbd, nHead, maxSeq, init, residual);
            this.addModule(`block${i}`, block);
            this.blocks.push(block);
            this.slots.push({
                key: TensorData.fill([1, nHead, maxSeq, headDim], 0),
                value: TensorData.fill([1, nHead, maxSeq, headDim], 0),
            });
        }
        this.norm = new layers.LayerNorm(nEmbd);
        this.head = split ? null : new layers.Linear(nEmbd, vocab, init);
        this.headLow = split ? new layers.Linear(nEmbd, this.vocabHalf, init) : null;
        this.headHigh = split ? new layers.Linear(nEmbd, this.vocabHalf, init) : null;
    }

    forward(_ids: Tensor): Tensor {
        throw new Error("ChatGPT2.forward is asynchronous; use forwardCaptured");
    }

    // Last-position logits and last-layer head-averaged attention. Prefill leaves attention null.
    async forwardCaptured(ids: Tensor, capture: boolean): Promise<{ logits: Float32Array; attention: Float32Array | null }> {
        const { logits, scores, heads, kv, scale } = await this.run(ids, capture);
        if (scores === null)
            return { logits, attention: null };
        const raw = await scores.toFloat32();
        return { logits, attention: averageAttention(raw, heads, kv, scale) };
    }

    private async run(ids: Tensor, capture: boolean): Promise<{
        logits: Float32Array;
        scores: Tensor | null;
        heads: number;
        kv: number;
        scale: number;
    }> {
        const [batch, span] = ids.shape();
        if (batch !== 1) throw new Error("the chat cache holds one sequence");
        if (span < 1 || this.length + span > this.maxSeq) throw new Error("the chat cache is full");
        let hidden = await this.embedIds(ids, span);
        let scores: Tensor | null = null;
        let heads = 0;
        let kv = 0;
        let scale = 1;
        const last = this.blocks.length - 1;
        for (let i = 0; i < this.blocks.length; i++) {
            const block = this.blocks[i]!;
            const slot = this.slots[i]!;
            const cache: KvSlot = { key: slot.key, value: slot.value, length: this.length };
            if (capture && i === last && span === 1) {
                const origin = this.length;
                const normed = block.norm1.forward(hidden);
                const attnOut = block.attn.forward(normed, 0, cache);
                const probed = attentionScores(block.attn, normed, slot.key, origin, span);
                scores = probed.scores;
                heads = probed.heads;
                kv = probed.kv;
                scale = probed.scale;
                const x = hidden.add(attnOut);
                hidden = x.add(block.mlp.forward(block.norm2.forward(x)));
            }
            else {
                hidden = block.forwardCached(hidden, cache);
            }
        }
        this.length += span;
        return { logits: await this.lastLogits(hidden), scores, heads, kv, scale };
    }

    private async embedIds(ids: Tensor, span: number): Promise<Tensor> {
        if (!this.split) {
            if (this.embed === null)
                throw new Error("the chat embedding table is missing");
            return this.embed.forward(ids);
        }
        if (this.embedLow === null || this.embedHigh === null)
            throw new Error("the split chat embedding tables are missing");
        const host = await ids.toFloat32();
        if (host.length !== span)
            throw new Error("token ids do not match the span");
        for (let i = 0; i < span; i++) {
            const id = host[i]!;
            if (!Number.isInteger(id) || id < 0 || id >= this.vocab)
                throw new Error(`token id ${id} is outside the vocabulary`);
        }
        if (span === 1) {
            const id = host[0]!;
            if (id < this.vocabHalf)
                return this.embedLow.forward(ids);
            return this.embedHigh.forward(this.idsTensor(new Float32Array([id - this.vocabHalf]), 1));
        }
        const lowIds = new Float32Array(span);
        const highIds = new Float32Array(span);
        for (let i = 0; i < span; i++) {
            const id = host[i]!;
            if (id < this.vocabHalf) {
                lowIds[i] = id;
                highIds[i] = 0;
            }
            else {
                lowIds[i] = 0;
                highIds[i] = id - this.vocabHalf;
            }
        }
        const lowHidden = await this.embedLow.forward(this.idsTensor(lowIds, span)).toFloat32();
        const highHidden = await this.embedHigh.forward(this.idsTensor(highIds, span)).toFloat32();
        const merged = new Float32Array(span * this.nEmbd);
        for (let i = 0; i < span; i++) {
            const src = host[i]! < this.vocabHalf ? lowHidden : highHidden;
            merged.set(src.subarray(i * this.nEmbd, (i + 1) * this.nEmbd), i * this.nEmbd);
        }
        const data = TensorData.empty([1, span, this.nEmbd]);
        writeStorage(data._storage, merged);
        return new Tensor(data);
    }

    private async lastLogits(hidden: Tensor): Promise<Float32Array> {
        const time = hidden.shape()[1]!;
        if (!this.split) {
            if (this.head === null)
                throw new Error("the chat language-model head is missing");
            const flat = await this.head.forward(this.norm.forward(hidden)).toFloat32();
            if (flat.length !== time * this.vocab)
                throw new Error("chat logits have an unexpected size");
            const row = new Float32Array(this.vocab);
            row.set(flat.subarray((time - 1) * this.vocab, time * this.vocab));
            return row;
        }
        if (this.headLow === null || this.headHigh === null)
            throw new Error("the split chat language-model heads are missing");
        const normed = this.norm.forward(hidden);
        const [lowHost, highHost] = await Promise.all([
            this.headLow.forward(normed).toFloat32(),
            this.headHigh.forward(normed).toFloat32(),
        ]);
        const half = this.vocabHalf;
        if (lowHost.length !== time * half || highHost.length !== time * half)
            throw new Error("split head logits have an unexpected size");
        const row = new Float32Array(this.vocab);
        const start = (time - 1) * half;
        row.set(lowHost.subarray(start, start + half), 0);
        row.set(highHost.subarray(start, start + half), half);
        return row;
    }

    private idsTensor(values: Float32Array, span: number): Tensor {
        const data = TensorData.empty([1, span]);
        writeStorage(data._storage, values);
        return new Tensor(data);
    }
}

export function fullVocabBindingBytes(vocab = gpt2ModelConfig.vocab, nEmbd = gpt2ModelConfig.nEmbd): number {
    return vocab * nEmbd * 4;
}

type GpuAdapterLike = {
    limits: {
        maxStorageBufferBindingSize: number;
        maxBufferSize: number;
    };
};

type GpuLike = {
    requestAdapter(): Promise<GpuAdapterLike | null>;
};

export async function needsVocabSplit(): Promise<boolean> {
    const gpu = gpuApi();
    if (gpu === undefined)
        return true;
    const adapter = await gpu.requestAdapter();
    if (adapter === null)
        return true;
    const bytes = fullVocabBindingBytes();
    return adapter.limits.maxStorageBufferBindingSize < bytes || adapter.limits.maxBufferSize < bytes;
}

export async function createChatGpt2(): Promise<ChatGPT2> {
    const config = gpt2ModelConfig;
    const split = await needsVocabSplit();
    return new ChatGPT2(config.vocab, config.nEmbd, config.nHead, config.nLayer, config.maxSeq, split);
}

export function residentBytes(model: ChatGPT2): { weights: number; cache: number; tables: number; count: number } {
    let count = 0;
    for (const parameter of model.parameters()) {
        const value = parameter.value;
        if (value instanceof Tensor)
            count += value.size();
    }
    let cache = 0;
    for (const slot of model.slots)
        cache += (slot.key.size + slot.value.size) * 4;
    let tables = 0;
    for (const block of model.blocks)
        tables += (block.attn.rope.sin.size() + block.attn.rope.cos.size()) * 4;
    return { weights: count * 4, cache, tables, count };
}

function gpuApi(): GpuLike | undefined {
    const nav = (globalThis as { navigator?: { gpu?: GpuLike } }).navigator;
    if (nav?.gpu !== undefined)
        return nav.gpu;
    return (globalThis as { gpu?: GpuLike }).gpu;
}

// Explicit scores for the query that flash attention just ran. Decode attends to the whole prefix.
function attentionScores(
    attn: layers.MHAFlashAttention,
    normed: Tensor,
    keyCache: TensorData,
    origin: number,
    span: number,
): { scores: Tensor; heads: number; kv: number; scale: number } {
    const batch = normed.shape()[0]!;
    const time = normed.shape()[1]!;
    const headsOf = (value: Tensor) => value.view(batch, time, attn.nHead, attn.headDim).permute(0, 2, 1, 3);
    const query = attn.rope.forward(headsOf(attn.q.forward(normed)), origin).tocontiguous();
    const kv = origin + span;
    const [keyBatch, keyHeads, keySteps, keyDim] = keyCache.shape;
    if (kv < 0 || kv > keySteps)
        throw new Error("attention prefix is outside the cache");
    const key = new Tensor(TensorData.share(keyCache._storage, [keyBatch, keyHeads, kv, keyDim], keyCache._stride));
    const scores = query.matmul(key.permute(0, 1, 3, 2).tocontiguous());
    return { scores, heads: attn.nHead, kv, scale: 1 / Math.sqrt(attn.headDim) };
}

function averageAttention(raw: Float32Array, heads: number, kv: number, scale: number): Float32Array {
    const out = new Float32Array(kv);
    if (heads < 1 || kv < 1)
        return out;
    for (let head = 0; head < heads; head++) {
        const base = head * kv;
        let max = -Infinity;
        for (let position = 0; position < kv; position++)
            max = Math.max(max, raw[base + position]! * scale);
        let sum = 0;
        const weights = new Float32Array(kv);
        for (let position = 0; position < kv; position++) {
            const weight = Math.exp(raw[base + position]! * scale - max);
            weights[position] = weight;
            sum += weight;
        }
        const share = heads * sum;
        if (share === 0)
            continue;
        for (let position = 0; position < kv; position++)
            out[position]! += weights[position]! / share;
    }
    return out;
}
