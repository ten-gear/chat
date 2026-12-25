import { createInterface } from "node:readline/promises";
import { stdin, stdout } from "node:process";
import { fileURLToPath } from "node:url";
import { initBackend, Tensor, tensorScope, TensorData, writeStorage } from "tengear";
import { loadModelWeights } from "./checkpoint.js";
import { createGpt2Encoder, EOT, encodeNextTurn, encodeTurns } from "./gpt2_encoder.js";
import { gpt2ModelConfig } from "./gpt2_config.js";
import { createChatGpt2, type ChatGPT2 } from "./model.js";
import { pickToken } from "./sample.js";

const WEIGHTS = process.env.CHECKPOINT ?? fileURLToPath(new URL("../checkpoints/smol-smoltalk/", import.meta.url));
const TEMPERATURE = 1;

type Turn = { role: string; content: string };

function isDirectRun(script: string): boolean {
    const entry = process.argv[1]?.replaceAll("\\", "/");
    return entry !== undefined && (entry.endsWith(`/${script}.ts`) || entry.endsWith(`/${script}.js`));
}

function promptIds(encoder: ReturnType<typeof createGpt2Encoder>, turns: Turn[]): number[] {
    const ids = encodeTurns(encoder, [...turns, { role: "assistant", content: "" }]);
    if (ids === undefined)
        throw new Error("conversation produced no tokens");
    return ids;
}

async function sampleSpan(model: ChatGPT2, ids: number[], temperature: number): Promise<number> {
    return tensorScope(() => {
        const values = Float32Array.from(ids);
        const data = TensorData.empty([1, ids.length]);
        writeStorage(data._storage, values);
        return model.forwardCaptured(new Tensor(data), false).then(({ logits }) => {
            if (logits.length !== gpt2ModelConfig.vocab)
                throw new Error(`logits cover ${logits.length} tokens, expected ${gpt2ModelConfig.vocab}`);
            return pickToken(logits, 0, logits.length, temperature);
        });
    });
}

async function chat(): Promise<void> {
    await initBackend({ backend: "webgpu" });
    const model = await createChatGpt2();
    const loaded = await loadModelWeights(WEIGHTS, model, gpt2ModelConfig);
    if (loaded === null)
        throw new Error(`no checkpoint in ${WEIGHTS}`);
    model.eval();
    console.log(`loaded weights from ${WEIGHTS} step ${loaded.step}`);

    const encoder = createGpt2Encoder();
    const limit = gpt2ModelConfig.maxSeq;
    const ids: number[] = [];
    const rl = createInterface({ input: stdin, output: stdout });
    const abort = new AbortController();
    const stop = () => {
        if (abort.signal.aborted)
            process.exit(130);
        abort.abort();
    };
    rl.on("SIGINT", stop);
    process.on("SIGINT", stop);
    try {
        while (true) {
            const line = await rl.question("> ", { signal: abort.signal }).catch(() => undefined);
            if (line === undefined) return;
            if (line.length === 0) continue;
            const span = ids.length === 0
                ? promptIds(encoder, [{ role: "user", content: line }])
                : encodeNextTurn(encoder, line);
            if (ids.length + span.length >= limit) {
                console.log("context is full");
                return;
            }
            if (stdin.isTTY)
                stdin.setRawMode(false);
            let sample = await sampleSpan(model, span, TEMPERATURE);
            ids.push(...span);
            while (ids.length < limit) {
                await new Promise(resolve => setImmediate(resolve));
                if (abort.signal.aborted) {
                    stdout.write("\n");
                    return;
                }
                if (sample === EOT) {
                    ids.push(sample);
                    await sampleSpan(model, [sample], TEMPERATURE);
                    break;
                }
                ids.push(sample);
                stdout.write(encoder.decode([sample]));
                if (ids.length >= limit) break;
                sample = await sampleSpan(model, [sample], TEMPERATURE);
            }
            stdout.write("\n");
            if (ids.length >= limit) {
                console.log("context is full");
                return;
            }
        }
    }
    finally {
        process.off("SIGINT", stop);
        rl.close();
    }
}

if (isDirectRun("chat"))
    await chat();
