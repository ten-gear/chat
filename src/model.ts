import {
    Layer,
    Model,
    Tensor,
    TensorData,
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
    readonly embed: layers.Embedding;
    readonly blocks: ChatBlock[];
    readonly norm: layers.LayerNorm;
    readonly head: layers.Linear;
    readonly slots: { key: TensorData; value: TensorData }[];
    readonly maxSeq: number;
    length = 0;

    constructor(vocab: number, nEmbd: number, nHead: number, nLayer: number, maxSeq: number) {
        super();
        const init = layers.normalParameter(WEIGHT_STD);
        const residual = layers.normalParameter(WEIGHT_STD / Math.sqrt(2 * nLayer));
        this.maxSeq = maxSeq;
        this.embed = new layers.Embedding(vocab, nEmbd, init);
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
        this.head = new layers.Linear(nEmbd, vocab, init);
    }

    forward(ids: Tensor): Tensor {
        return this.run(ids, false).logits;
    }

    // Last-layer head-averaged attention for a one-token decode. Prefill leaves it null.
    async forwardCaptured(ids: Tensor, capture: boolean): Promise<{ logits: Tensor; attention: Float32Array | null }> {
        const { logits, scores, heads, kv, scale } = this.run(ids, capture);
        if (scores === null)
            return { logits, attention: null };
        const raw = await scores.toFloat32();
        return { logits, attention: averageAttention(raw, heads, kv, scale) };
    }

    private run(ids: Tensor, capture: boolean): {
        logits: Tensor;
        scores: Tensor | null;
        heads: number;
        kv: number;
        scale: number;
    } {
        const [batch, span] = ids.shape();
        if (batch !== 1) throw new Error("the chat cache holds one sequence");
        if (span < 1 || this.length + span > this.maxSeq) throw new Error("the chat cache is full");
        let hidden = this.embed.forward(ids);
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
        return { logits: this.head.forward(this.norm.forward(hidden)), scores, heads, kv, scale };
    }
}

export function createChatGpt2(): ChatGPT2 {
    const config = gpt2ModelConfig;
    return new ChatGPT2(config.vocab, config.nEmbd, config.nHead, config.nLayer, config.maxSeq);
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
