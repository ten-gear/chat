import { Module, Parameter, Tensor, TensorData, writeStorage } from "tengear";

export const CHECKPOINT_VERSION = 1;

export type CheckpointModelConfig = {
    vocab: number;
    nEmbd: number;
    nHead: number;
    nLayer: number;
    maxSeq: number;
};

type CheckpointHyperparameters = {
    learningRate: number;
    warmupSteps: number;
    minLearningRate: number;
    beta1: number;
    beta2: number;
    eps: number;
    weightDecay: number;
    batchSize: number;
    blockSize: number;
};

export type ParameterRecord = {
    name: string;
    shape: number[];
    numel: number;
    adamStep: number;
};

export type TrainingState = {
    version: number;
    step: number;
    seed: number;
    model: CheckpointModelConfig;
    hyperparameters: CheckpointHyperparameters;
    parameters: ParameterRecord[];
};

export function checkpointStep(latest: string): string {
    const name = latest.trim();
    if (!/^step-(0|[1-9]\d*)$/.test(name))
        throw new Error(`latest checkpoint pointer is invalid: ${name}`);
    return name;
}

export function weightBytes(state: TrainingState): number {
    return state.parameters.reduce((total, record) => total + record.numel, 0) * 4;
}

// The tensors, in model.bin order, after the checkpoint manifest has been checked against the module.
export function weightTargets(model: Module, state: TrainingState): Tensor[] {
    const named = parameterMap(model, state);
    return state.parameters.map(record => {
        const parameter = named.get(record.name);
        if (parameter === undefined)
            throw new Error(`checkpoint parameter ${record.name} is not in the model`);
        const tensor = parameter.value;
        if (!(tensor instanceof Tensor))
            throw new Error(`parameter ${record.name} is not a tensor`);
        assertContiguous(record.name, tensor);
        if (!sameShape(tensor.data._shape, record.shape) || tensor.data.size !== record.numel)
            throw new Error(`parameter ${record.name} shape does not match the checkpoint`);
        return tensor;
    });
}

export function packedWeightShape(name: string, shape: readonly number[]): { inSize: number; outSize: number } | null {
    if (!name.endsWith(".weights") || shape.length !== 2)
        return null;
    return { inSize: shape[0]!, outSize: shape[1]! };
}

// File order is [in, out]. Packing [out, in] makes the in axis contiguous, which is the
// column-major GEMV. The shape stays [in, out] so the checkpoint manifest still matches.
export function writePackedParameter(name: string, tensor: Tensor, values: Float32Array): void {
    const packed = packedWeightShape(name, tensor.data._shape);
    if (packed !== null) {
        if (packed.inSize * packed.outSize !== values.length)
            throw new Error(`parameter ${name} has ${values.length} values, expected ${packed.inSize * packed.outSize}`);
        writeStorage(tensor.data._storage, values);
        tensor.data._stride[0] = 1;
        tensor.data._stride[1] = packed.inSize;
        return;
    }
    writeStorage(tensor.data._storage, values);
}

export function writeParameter(name: string, tensor: Tensor, values: Float32Array): void {
    const packed = packedWeightShape(name, tensor.data._shape);
    if (packed !== null) {
        if (packed.inSize * packed.outSize !== values.length)
            throw new Error(`parameter ${name} has ${values.length} values, expected ${packed.inSize * packed.outSize}`);
        writePackedParameter(name, tensor, transposeInOut(values, packed.inSize, packed.outSize));
        return;
    }
    writePackedParameter(name, tensor, values);
}

function transposeInOut(values: Float32Array, inSize: number, outSize: number): Float32Array {
    const out = new Float32Array(values.length);
    for (let i = 0; i < inSize; i++) {
        const row = i * outSize;
        for (let o = 0; o < outSize; o++)
            out[o * inSize + i] = values[row + o]!;
    }
    return out;
}

export function parseTrainingState(value: unknown): TrainingState {
    if (!isRecord(value))
        throw new Error("training-state.json must be an object");
    const version = readFinite(value, "version", "checkpoint");
    if (version !== CHECKPOINT_VERSION)
        throw new Error(`unsupported checkpoint version ${version}`);
    const step = readFinite(value, "step", "checkpoint");
    assertNonNegativeInteger(step, "checkpoint step");
    const seed = readFinite(value, "seed", "checkpoint");
    if (!isRecord(value.model))
        throw new Error("checkpoint model config is missing");
    if (!isRecord(value.hyperparameters))
        throw new Error("checkpoint hyperparameters are missing");
    return {
        version,
        step,
        seed,
        model: readModelConfig(value.model),
        hyperparameters: readHyperparameters(value.hyperparameters),
        parameters: parseManifest(value.parameters),
    };
}

export function assertSameNumbers(label: string, expected: object, actual: object): void {
    const expectedRecord = expected as Record<string, number>;
    const actualRecord = actual as Record<string, number>;
    for (const [key, value] of Object.entries(expectedRecord)) {
        if (actualRecord[key] !== value)
            throw new Error(`checkpoint ${label}.${key} is ${actualRecord[key]}, script has ${value}`);
    }
}

function parameterMap(model: Module, state: TrainingState): Map<string, Parameter> {
    const named = new Map(model.namedParameters());
    if (named.size !== state.parameters.length)
        throw new Error(`checkpoint has ${state.parameters.length} parameters, model has ${named.size}`);
    for (const record of state.parameters) {
        if (!named.has(record.name))
            throw new Error(`checkpoint parameter ${record.name} is not in the model`);
    }
    for (const parameterName of named.keys()) {
        if (!state.parameters.some(record => record.name === parameterName))
            throw new Error(`model parameter ${parameterName} is missing from the checkpoint`);
    }
    return named;
}

function assertContiguous(name: string, tensor: Tensor): void {
    const expected = TensorData.calculateStrides(tensor.data._shape);
    const stride = tensor.data._stride;
    if (expected.length !== stride.length || expected.some((value, index) => value !== stride[index]))
        throw new Error(`parameter ${name} is not contiguous row-major`);
}

function readModelConfig(value: Record<string, unknown>): CheckpointModelConfig {
    return {
        vocab: readFinite(value, "vocab", "model"),
        nEmbd: readFinite(value, "nEmbd", "model"),
        nHead: readFinite(value, "nHead", "model"),
        nLayer: readFinite(value, "nLayer", "model"),
        maxSeq: readFinite(value, "maxSeq", "model"),
    };
}

function readHyperparameters(value: Record<string, unknown>): CheckpointHyperparameters {
    return {
        learningRate: readFinite(value, "learningRate", "hyperparameters"),
        warmupSteps: readFinite(value, "warmupSteps", "hyperparameters"),
        minLearningRate: readFinite(value, "minLearningRate", "hyperparameters"),
        beta1: readFinite(value, "beta1", "hyperparameters"),
        beta2: readFinite(value, "beta2", "hyperparameters"),
        eps: readFinite(value, "eps", "hyperparameters"),
        weightDecay: readFinite(value, "weightDecay", "hyperparameters"),
        batchSize: readFinite(value, "batchSize", "hyperparameters"),
        blockSize: readFinite(value, "blockSize", "hyperparameters"),
    };
}

function parseManifest(value: unknown): ParameterRecord[] {
    if (!Array.isArray(value))
        throw new Error("checkpoint parameters must be a list");
    const names = new Set<string>();
    return value.map((entry, index) => {
        if (!isRecord(entry))
            throw new Error(`checkpoint parameter ${index} is invalid`);
        const name = entry.name;
        if (typeof name !== "string" || name.length === 0)
            throw new Error(`checkpoint parameter ${index} has an invalid name`);
        if (names.has(name))
            throw new Error(`checkpoint parameter ${name} is duplicated`);
        names.add(name);
        if (!Array.isArray(entry.shape) || entry.shape.some(dim => typeof dim !== "number" || !Number.isInteger(dim) || dim < 0))
            throw new Error(`checkpoint parameter ${name} has an invalid shape`);
        const shape = [...entry.shape] as number[];
        const numel = entry.numel;
        if (typeof numel !== "number" || !Number.isInteger(numel) || numel < 0)
            throw new Error(`checkpoint parameter ${name} has an invalid numel`);
        const expected = shape.reduce((total, dim) => total * dim, 1);
        if (numel !== expected)
            throw new Error(`checkpoint parameter ${name} numel ${numel} does not match its shape`);
        const adamStep = entry.adamStep;
        if (typeof adamStep !== "number" || !Number.isInteger(adamStep) || adamStep < 0)
            throw new Error(`checkpoint parameter ${name} has an invalid Adam step`);
        return { name, shape, numel, adamStep };
    });
}

function readFinite(record: Record<string, unknown>, key: string, label: string): number {
    const value = record[key];
    if (typeof value !== "number" || !Number.isFinite(value))
        throw new Error(`${label}.${key} must be a finite number`);
    return value;
}

function sameShape(left: number[], right: number[]): boolean {
    return left.length === right.length && left.every((value, index) => value === right[index]);
}

function assertNonNegativeInteger(value: number, label: string): void {
    if (!Number.isInteger(value) || value < 0)
        throw new Error(`${label} must be a non-negative integer, received ${value}`);
}

function isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === "object" && value !== null && !Array.isArray(value);
}
