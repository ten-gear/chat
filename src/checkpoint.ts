import { existsSync } from "node:fs";
import { open, readFile, stat, type FileHandle } from "node:fs/promises";
import { join } from "node:path";
import { Module } from "tengear";
import {
    assertSameNumbers,
    checkpointStep,
    parseTrainingState,
    weightBytes,
    weightTargets,
    writeParameter,
    type CheckpointModelConfig,
    type TrainingState,
} from "./checkpoint_format.js";

export type { CheckpointModelConfig } from "./checkpoint_format.js";

const LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

// Copies model.bin onto the parameters. Adam moments, the step counter, and the saved hyperparameters stay unused.
export async function loadModelWeights(
    root: string,
    model: Module,
    expectedModel: CheckpointModelConfig,
): Promise<{ step: number } | null> {
    const opened = await openLatest(root);
    if (opened === null)
        return null;
    assertSameNumbers("model", expectedModel, opened.state.model);
    const tensors = weightTargets(model, opened.state);
    await loadModelFile(join(opened.directory, "model.bin"), opened.state, tensors);
    return { step: opened.state.step };
}

async function openLatest(root: string): Promise<{ directory: string; state: TrainingState } | null> {
    const latestPath = join(root, "latest");
    if (!existsSync(latestPath))
        return null;

    const name = checkpointStep(await readFile(latestPath, "utf8"));
    const directory = join(root, name);
    if (!existsSync(directory))
        throw new Error(`latest checkpoint ${name} is missing`);

    const state = parseTrainingState(JSON.parse(await readFile(join(directory, "training-state.json"), "utf8")));
    if (`step-${state.step}` !== name)
        throw new Error(`checkpoint directory ${name} does not match step ${state.step}`);
    return { directory, state };
}

async function loadModelFile(path: string, state: TrainingState, tensors: ReturnType<typeof weightTargets>): Promise<void> {
    await assertByteSize(path, weightBytes(state), "model.bin");
    const file = await open(path, "r");
    try {
        for (let index = 0; index < state.parameters.length; index++) {
            const record = state.parameters[index]!;
            const tensor = tensors[index];
            if (tensor === undefined)
                throw new Error(`checkpoint parameter ${record.name} is not in the model`);
            writeParameter(record.name, tensor, await readFloat32(file, record.numel));
        }
    }
    finally {
        await file.close();
    }
}

async function readFloat32(file: FileHandle, count: number): Promise<Float32Array> {
    const bytes = new Uint8Array(count * 4);
    let offset = 0;
    while (offset < bytes.length) {
        const { bytesRead } = await file.read(bytes, offset, bytes.length - offset, null);
        if (bytesRead === 0)
            throw new Error("checkpoint file ended early");
        offset += bytesRead;
    }
    if (LITTLE_ENDIAN)
        return new Float32Array(bytes.buffer, bytes.byteOffset, count);
    const values = new Float32Array(count);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (let index = 0; index < count; index++)
        values[index] = view.getFloat32(index * 4, true);
    return values;
}

async function assertByteSize(path: string, expected: number, label: string): Promise<void> {
    if (!existsSync(path))
        throw new Error(`${label} is missing`);
    const { size } = await stat(path);
    if (size !== expected)
        throw new Error(`${label} is ${size} bytes, expected ${expected}`);
}
