export type Candidate = {
    id: number;
    probability: number;
};

// Draws one id from the temperature-scaled logits. Zero temperature is greedy.
export function pickToken(logits: Float32Array, start: number, vocab: number, temperature: number): number {
    if (!(temperature > 0)) {
        let best = 0;
        let bestValue = -Infinity;
        for (let i = 0; i < vocab; i++) {
            const value = logits[start + i]!;
            if (value > bestValue) {
                bestValue = value;
                best = i;
            }
        }
        return best;
    }

    let max = -Infinity;
    for (let i = 0; i < vocab; i++)
        max = Math.max(max, logits[start + i]! / temperature);

    const weights = new Float32Array(vocab);
    let sum = 0;
    for (let i = 0; i < vocab; i++) {
        const weight = Math.exp(logits[start + i]! / temperature - max);
        weights[i] = weight;
        sum += weight;
    }

    let draw = Math.random() * sum;
    for (let i = 0; i < vocab; i++) {
        draw -= weights[i]!;
        if (draw <= 0)
            return i;
    }
    return vocab - 1;
}

// The k largest probabilities under the same distribution pickToken samples from.
export function rankCandidates(
    logits: Float32Array,
    start: number,
    vocab: number,
    temperature: number,
    k = 10,
): Candidate[] {
    const weights = new Float32Array(vocab);
    if (!(temperature > 0)) {
        let best = 0;
        let bestValue = -Infinity;
        for (let i = 0; i < vocab; i++) {
            const value = logits[start + i]!;
            weights[i] = value;
            if (value > bestValue) {
                bestValue = value;
                best = i;
            }
        }
        const order = topIndices(weights, Math.min(k, vocab));
        return order.map(id => ({ id, probability: id === best ? 1 : 0 }));
    }

    let max = -Infinity;
    for (let i = 0; i < vocab; i++)
        max = Math.max(max, logits[start + i]! / temperature);
    let sum = 0;
    for (let i = 0; i < vocab; i++) {
        const weight = Math.exp(logits[start + i]! / temperature - max);
        weights[i] = weight;
        sum += weight;
    }
    const order = topIndices(weights, Math.min(k, vocab));
    return order.map(id => ({ id, probability: sum > 0 ? weights[id]! / sum : 0 }));
}

function topIndices(weights: Float32Array, k: number): number[] {
    const order = Array.from({ length: weights.length }, (_, index) => index);
    order.sort((left, right) => weights[right]! - weights[left]! || left - right);
    return order.slice(0, k);
}
