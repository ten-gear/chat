import { getBackendKind, initBackend, Tensor, tensorScope, TensorData, writeStorage, type BackendKind } from "tengear";
import { createGpt2Encoder, EOT, encodeNextTurn, encodeTurns } from "./gpt2_encoder.js";
import { gpt2ModelConfig } from "./gpt2_config.js";
import { createChatGpt2, residentBytes, type ChatGPT2 } from "./model.js";
import { pickToken, rankCandidates } from "./sample.js";
import { loadBrowserWeights, readCheckpointManifest, type LoadProgress } from "./weights.js";

const STORAGE_KEY = "tengear.chats";
const PREFILL_CHUNK = 64;

export type Phase = "loading" | "ready" | "generating" | "restoring" | "error";

export type ViewCandidate = {
    id: number;
    label: string;
    probability: number;
    sampled: boolean;
};

export type ViewToken = {
    key: string;
    text: string;
    contextIndex: number;
    heat: number;
    hovered: boolean;
    interactive: boolean;
};

export type ViewTurn =
    | { role: "user"; content: string }
    | {
        role: "assistant";
        tokens: ViewToken[];
        fork: { step: number; index: number; count: number } | null;
        caption: string | null;
        live: boolean;
    };

export type View = {
    phase: Phase;
    load: LoadProgress;
    error: string | null;
    contextNote: string | null;
    paramsLabel: string;
    backendLabel: string;
    backendTone: "webgpu" | "cpu" | "other";
    tokensPerSecond: number | null;
    tokenCount: number;
    maxTokens: number;
    memoryMb: number | null;
    temperature: number;
    speed: number;
    paused: boolean;
    chats: { id: string; title: string; active: boolean }[];
    turns: ViewTurn[];
    candidates: ViewCandidate[];
    step: number | null;
    sampledLabel: string | null;
    canSend: boolean;
    canPause: boolean;
    canBranch: boolean;
    canReset: boolean;
    webgpuHelp: boolean;
};

type TokenNode = {
    id: number;
    contextIndex: number;
    attention: Float32Array | null;
    children: TokenNode[];
    active: number;
};

type Reply = {
    roots: TokenNode[];
    activeRoot: number;
    open: boolean;
};

type Turn =
    | { role: "user"; content: string }
    | { role: "assistant"; reply: Reply };

type Chat = {
    id: string;
    title: string;
    updatedAt: number;
    turns: Turn[];
};

type Fork = {
    reply: Reply;
    parent: TokenNode | null;
    active: number;
    count: number;
    step: number;
};

type Encoder = ReturnType<typeof createGpt2Encoder>;

export class Session {
    private chats: Chat[];
    private activeId: string;
    private model: ChatGPT2 | null = null;
    private encoder: Encoder | null = null;
    private contextIds: number[] = [];
    private phase: Phase = "loading";
    private load: LoadProgress = { label: "Starting the runtime", detail: null, fraction: null };
    private error: string | null = null;
    private contextNote: string | null = null;
    private backendLabel = "—";
    private backendTone: View["backendTone"] = "other";
    private paramsMillions: number | null = null;
    private modelBytes: number | null = null;
    private tokensPerSecond: number | null = null;
    private temperature = 0.1;
    private speed = 100;
    private paused = false;
    private logits: Float32Array | null = null;
    private sampledId: number | null = null;
    private sampleTemperature = 0.8;
    private step: number | null = null;
    private choice: number | null = null;
    private hoverIndex: number | null = null;
    private cachedCandidates: ViewCandidate[] | null = null;
    private runId = 0;
    private busy = false;
    private lock: Promise<void> = Promise.resolve();
    private listeners = new Set<() => void>();
    private webgpuHelp = false;
    private view: View;

    constructor() {
        const chat = blankChat();
        this.chats = [chat];
        this.activeId = chat.id;
        this.view = this.build();
    }

    subscribe = (listener: () => void): (() => void) => {
        this.listeners.add(listener);
        return () => {
            this.listeners.delete(listener);
        };
    };

    getSnapshot = (): View => this.view;

    async boot(): Promise<void> {
        this.phase = "loading";
        this.webgpuHelp = false;
        this.load = { label: "Starting the runtime", detail: null, fraction: null };
        this.emit();
        try {
            try {
                await initBackend({ backend: "webgpu" });
            }
            catch {
                this.webgpuHelp = true;
                this.phase = "ready";
                this.load = { label: "", detail: null, fraction: null };
                this.emit();
                return;
            }
            const backend = describeBackend(getBackendKind());
            this.backendLabel = backend.label;
            this.backendTone = backend.tone;
            const state = await readCheckpointManifest(progress => {
                this.load = progress;
                this.emit();
            });
            this.load = { label: "Preparing the model", detail: null, fraction: null };
            this.emit();
            this.model = createChatGpt2();
            await loadBrowserWeights(this.model, state, progress => {
                this.load = progress;
                this.emit();
            });
            this.model.eval();
            this.encoder = createGpt2Encoder();
            const resident = residentBytes(this.model);
            this.paramsMillions = Math.max(1, Math.round(resident.count / 1e6));
            this.modelBytes = resident.weights + resident.cache + resident.tables;
            this.loadStorage();
            if (this.active().turns.length > 0) {
                this.phase = "restoring";
                this.load = { label: "Restoring conversation", detail: null, fraction: null };
                this.emit();
                try {
                    await this.prefill(this.active());
                }
                catch (error) {
                    this.resetCache();
                    this.contextNote = error instanceof Error ? error.message : "The saved conversation could not be restored.";
                }
            }
            this.phase = "ready";
            this.load = { label: "", detail: null, fraction: null };
        }
        catch (error) {
            this.phase = "error";
            this.error = error instanceof Error ? error.message : "The model failed to load.";
        }
        this.emit();
    }

    send(text: string): void {
        const content = text.trim();
        if (content.length === 0 || this.phase !== "ready" || this.model === null)
            return;
        this.runId += 1;
        const runId = this.runId;
        const chat = this.active();
        if (chat.turns.every(turn => turn.role !== "user"))
            chat.title = content.replace(/\s+/g, " ").slice(0, 48);
        chat.updatedAt = Date.now();
        chat.turns.push({ role: "user", content });
        chat.turns.push({ role: "assistant", reply: { roots: [], activeRoot: 0, open: true } });
        this.phase = "generating";
        this.contextNote = null;
        this.paused = false;
        this.choice = null;
        this.emit();
        this.task(async () => {
            const span = this.nextSpan(content);
            if (span === null) {
                this.contextNote = "Context is full.";
                this.closeReply();
                this.phase = "ready";
                this.persist();
                this.emit();
                return;
            }
            const seeded = await this.withModel(async () => {
                if (this.runId !== runId)
                    return null;
                const result = await this.forwardIds(span, false);
                this.contextIds.push(...span);
                return result.logits;
            });
            if (seeded === null || this.runId !== runId)
                return;
            await this.loop(runId, seeded);
        });
    }

    newChat(): void {
        if (this.phase === "loading" || this.model === null || this.encoder === null)
            return;
        this.runId += 1;
        this.task(async () => {
            await this.withModel(async () => {
                this.persist();
                this.resetCache();
                this.clearLive();
                const current = this.active();
                if (current.turns.length > 0) {
                    const chat = blankChat();
                    this.chats.push(chat);
                    this.activeId = chat.id;
                }
                this.phase = "ready";
                this.persist();
                this.emit();
            });
        });
    }

    openChat(id: string): void {
        if (id === this.activeId || this.phase === "loading" || this.model === null || this.encoder === null)
            return;
        this.runId += 1;
        this.task(async () => {
            await this.withModel(async () => {
                this.persist();
                this.clearLive();
                this.activeId = id;
                this.phase = "restoring";
                this.load = { label: "Restoring conversation", detail: null, fraction: null };
                this.emit();
                this.resetCache();
                await this.prefill(this.active());
                this.phase = "ready";
                this.load = { label: "", detail: null, fraction: null };
                this.emit();
            });
        });
    }

    setTemperature(value: number): void {
        this.temperature = clamp(value, 0, 2);
        this.cachedCandidates = null;
        this.emit();
    }

    resample(): void {
        if (this.logits === null || this.phase !== "generating")
            return;
        this.sampledId = pickToken(this.logits, 0, this.logits.length, this.temperature);
        this.sampleTemperature = this.temperature;
        this.cachedCandidates = null;
        this.emit();
    }

    setSpeed(value: number): void {
        this.speed = clamp(Math.round(value), 0, 100);
        this.emit();
    }

    togglePause(): void {
        if (this.phase !== "generating")
            return;
        this.paused = !this.paused;
        this.emit();
    }

    choose(id: number): void {
        if (this.phase !== "generating" || this.busy)
            return;
        this.choice = id;
    }

    stop(): void {
        if (this.phase !== "generating")
            return;
        this.choice = EOT;
    }

    hover(contextIndex: number | null): void {
        if (this.hoverIndex === contextIndex)
            return;
        this.hoverIndex = contextIndex;
        this.emit();
    }

    shiftBranch(delta: number): void {
        if (this.busy || this.phase === "loading" || this.phase === "error" || this.phase === "restoring")
            return;
        const reply = this.lastReply();
        if (reply === null || deepestFork(reply) === null)
            return;
        const fork = deepestFork(reply)!;
        const next = mod(fork.active + delta, fork.count);
        if (fork.parent === null)
            reply.activeRoot = next;
        else
            fork.parent.active = next;
        const resume = this.phase === "generating" && reply.open;
        this.runId += 1;
        const runId = this.runId;
        this.choice = null;
        this.emit();
        this.task(async () => {
            const logits = await this.withModel(async () => {
                if (this.runId !== runId)
                    return null;
                this.phase = "restoring";
                this.load = { label: "Restoring branch", detail: null, fraction: null };
                this.emit();
                const replayed = await this.replaySuffix(reply);
                if (replayed !== null && !reply.open)
                    await this.commitEnd();
                return replayed;
            });
            if (logits === null || this.runId !== runId)
                return;
            this.persist();
            if (resume) {
                this.phase = "generating";
                this.load = { label: "", detail: null, fraction: null };
                this.emit();
                await this.loop(runId, logits);
            }
            else {
                this.publish(logits);
                this.phase = "ready";
                this.load = { label: "", detail: null, fraction: null };
                this.emit();
            }
        });
    }

    private async loop(runId: number, logits: Float32Array): Promise<void> {
        let pending = logits;
        while (this.runId === runId) {
            if (this.model !== null && this.model.length >= this.model.maxSeq) {
                this.contextNote = "Context is full.";
                this.finish(runId);
                return;
            }
            this.publish(pending);
            const choice = await this.wait(runId);
            if (this.runId !== runId)
                return;
            let sampled = this.sampledId ?? pickToken(pending, 0, pending.length, this.temperature);
            if (choice === null && this.temperature !== this.sampleTemperature) {
                sampled = pickToken(pending, 0, pending.length, this.temperature);
                this.sampledId = sampled;
                this.sampleTemperature = this.temperature;
            }
            const token = choice ?? sampled;
            if (token === EOT) {
                const committed = await this.withModel(async () => {
                    if (this.runId !== runId)
                        return false;
                    await this.commitEnd();
                    return true;
                });
                if (committed !== true || this.runId !== runId)
                    return;
                this.finish(runId);
                return;
            }
            const produced = await this.withModel(async () => {
                if (this.runId !== runId || this.model === null)
                    return null;
                const sampledForFork = sampled === EOT ? token : sampled;
                const { node, undo } = this.insertChosen(token, sampledForFork);
                const position = this.model.length;
                node.contextIndex = position;
                if (token !== sampledForFork) {
                    const sibling = sampledSibling(this.lastReply(), node);
                    if (sibling !== null)
                        sibling.contextIndex = position;
                }
                this.emit();
                try {
                    const result = await this.forwardIds([token], true);
                    if (this.runId !== runId) {
                        undo();
                        this.model.length = position;
                        return null;
                    }
                    node.attention = result.attention;
                    this.contextIds.push(token);
                    this.noteRate(result.ms);
                    return result.logits;
                }
                catch (error) {
                    undo();
                    this.model.length = position;
                    throw error;
                }
            });
            if (produced === null || this.runId !== runId)
                return;
            pending = produced;
            this.active().updatedAt = Date.now();
        }
    }

    private finish(runId: number): void {
        if (this.runId !== runId)
            return;
        this.choice = null;
        this.closeReply();
        this.phase = "ready";
        this.paused = false;
        this.persist();
        this.emit();
    }

    private publish(logits: Float32Array): void {
        this.logits = logits;
        this.sampleTemperature = this.temperature;
        this.sampledId = pickToken(logits, 0, logits.length, this.temperature);
        this.cachedCandidates = null;
        const reply = this.lastReply();
        this.step = (reply === null ? 0 : activePath(reply).length) + 1;
        this.phase = this.phase === "ready" ? "generating" : this.phase;
        this.emit();
    }

    private insertChosen(chosen: number, sampled: number): { node: TokenNode; undo: () => void } {
        const reply = this.lastReply();
        if (reply === null)
            throw new Error("no reply is open");
        const position = this.model?.length ?? 0;
        const chosenNode = makeNode(chosen, position);
        const path = activePath(reply);
        const extras = chosen === sampled ? [chosenNode] : [makeNode(sampled, position), chosenNode];
        if (path.length === 0) {
            const previousRoots = reply.roots;
            const previousActive = reply.activeRoot;
            reply.roots = extras;
            reply.activeRoot = extras.length - 1;
            return {
                node: chosenNode,
                undo: () => {
                    reply.roots = previousRoots;
                    reply.activeRoot = previousActive;
                },
            };
        }
        const parent = path[path.length - 1]!;
        const previousChildren = parent.children.slice();
        const previousActive = parent.active;
        parent.children = [...parent.children, ...extras];
        parent.active = parent.children.length - 1;
        return {
            node: chosenNode,
            undo: () => {
                parent.children = previousChildren;
                parent.active = previousActive;
            },
        };
    }

    private async replaySuffix(reply: Reply): Promise<Float32Array | null> {
        const fork = deepestFork(reply);
        if (fork === null || this.model === null)
            return this.logits;
        const suffix = activePath(reply).slice(fork.step - 1);
        const first = suffix[0];
        if (first === undefined)
            return null;
        const rewind = first.contextIndex;
        if (rewind < 0 || rewind > this.contextIds.length)
            throw new Error("branch is outside the context");
        this.model.length = rewind;
        this.contextIds.length = rewind;
        let logits: Float32Array | null = null;
        for (const node of suffix) {
            node.contextIndex = this.model.length;
            const result = await this.forwardIds([node.id], true);
            node.attention = result.attention;
            this.contextIds.push(node.id);
            logits = result.logits;
        }
        return logits;
    }

    private nextSpan(content: string): number[] | null {
        if (this.encoder === null || this.model === null)
            return null;
        const span = this.contextIds.length === 0
            ? promptIds(this.encoder, content)
            : encodeNextTurn(this.encoder, content);
        if (this.model.length + span.length > this.model.maxSeq)
            return null;
        return span;
    }

    private async prefill(chat: Chat): Promise<void> {
        if (this.encoder === null || this.model === null)
            return;
        const ids = restoredContextIds(this.encoder, chat.turns);
        if (ids.length === 0)
            return;
        const fitted = ids.length > this.model.maxSeq ? ids.slice(0, this.model.maxSeq) : ids;
        if (fitted.length < ids.length)
            this.contextNote = "Saved conversation is longer than the context.";
        await this.forwardIds(fitted, false);
        this.contextIds = fitted.slice();
    }

    // The stop stays in the cache and out of the transcript, so the next user turn follows it.
    private async commitEnd(): Promise<void> {
        if (this.model === null)
            return;
        if (this.model.length + 1 > this.model.maxSeq) {
            this.contextNote = "Context is full.";
            return;
        }
        await this.forwardIds([EOT], false);
        this.contextIds.push(EOT);
    }

    private async forwardIds(ids: number[], capture: boolean): Promise<{ logits: Float32Array; attention: Float32Array | null; ms: number }> {
        if (capture || ids.length <= PREFILL_CHUNK)
            return this.forwardSlice(ids, capture);
        let last: { logits: Float32Array; attention: Float32Array | null; ms: number } | null = null;
        for (let start = 0; start < ids.length; start += PREFILL_CHUNK) {
            const slice = ids.slice(start, start + PREFILL_CHUNK);
            last = await this.forwardSlice(slice, false);
        }
        if (last === null)
            throw new Error("conversation produced no tokens");
        return last;
    }

    private async forwardSlice(ids: number[], capture: boolean): Promise<{ logits: Float32Array; attention: Float32Array | null; ms: number }> {
        const model = this.model;
        if (model === null)
            throw new Error("the model is not loaded");
        const started = performance.now();
        const result = await tensorScope(async () => {
            const values = Float32Array.from(ids);
            const data = TensorData.empty([1, ids.length]);
            writeStorage(data._storage, values);
            const forwarded = await model.forwardCaptured(new Tensor(data), capture);
            const flat = await forwarded.logits.toFloat32();
            const shape = forwarded.logits.shape();
            const time = shape[1]!;
            const vocab = shape[2]!;
            if (time !== ids.length)
                throw new Error(`logits cover ${time} positions, expected ${ids.length}`);
            const row = new Float32Array(vocab);
            row.set(flat.subarray((time - 1) * vocab, time * vocab));
            const attention = forwarded.attention === null ? null : new Float32Array(forwarded.attention);
            return { logits: row, attention };
        });
        return { ...result, ms: performance.now() - started };
    }

    private async wait(runId: number): Promise<number | null> {
        const started = performance.now();
        if (delayMs(this.speed) === 0 && !this.paused) {
            if (this.runId !== runId)
                return null;
            return this.takeChoice();
        }
        while (this.runId === runId) {
            const choice = this.takeChoice();
            if (choice !== null)
                return choice;
            if (!this.paused && performance.now() - started >= delayMs(this.speed))
                return null;
            await sleep(this.paused ? 40 : 16);
        }
        return null;
    }

    private takeChoice(): number | null {
        if (this.choice === null)
            return null;
        const id = this.choice;
        this.choice = null;
        return id;
    }

    private async withModel<T>(fn: () => Promise<T>): Promise<T> {
        let release = () => {};
        const gate = new Promise<void>(resolve => {
            release = resolve;
        });
        const previous = this.lock;
        this.lock = gate;
        await previous;
        this.busy = true;
        this.emit();
        try {
            return await fn();
        }
        finally {
            this.busy = false;
            release();
        }
    }

    private task(work: () => Promise<void>): void {
        void work().catch(error => {
            const message = error instanceof Error ? error.message : "Generation failed.";
            this.closeReply();
            if (this.model === null || this.encoder === null) {
                this.phase = "error";
                this.error = message;
            }
            else {
                this.contextNote = message;
                this.phase = "ready";
                this.paused = false;
            }
            this.emit();
        });
    }

    private resetCache(): void {
        if (this.model !== null)
            this.model.length = 0;
        this.contextIds = [];
    }

    private clearLive(): void {
        this.logits = null;
        this.sampledId = null;
        this.step = null;
        this.choice = null;
        this.hoverIndex = null;
        this.cachedCandidates = null;
        this.paused = false;
        this.contextNote = null;
        this.tokensPerSecond = null;
    }

    private closeReply(): void {
        const reply = this.lastReply();
        if (reply !== null)
            reply.open = false;
    }

    private noteRate(ms: number): void {
        if (!(ms > 0))
            return;
        const sample = 1000 / ms;
        this.tokensPerSecond = this.tokensPerSecond === null ? sample : this.tokensPerSecond * 0.7 + sample * 0.3;
    }

    private lastReply(): Reply | null {
        const turns = this.active().turns;
        for (let index = turns.length - 1; index >= 0; index--) {
            const turn = turns[index]!;
            if (turn.role === "assistant")
                return turn.reply;
        }
        return null;
    }

    private active(): Chat {
        const chat = this.chats.find(item => item.id === this.activeId);
        if (chat === undefined)
            throw new Error("active chat is missing");
        return chat;
    }

    private persist(): void {
        try {
            const chats = this.chats.filter(chat => chat.turns.length > 0).map(chat => toStored(chat, this.encoder));
            const active = this.active();
            const activeId = active.turns.length > 0 ? active.id : chats[0]?.id ?? active.id;
            localStorage.setItem(STORAGE_KEY, JSON.stringify({ chats, activeId }));
        }
        catch {
            // A full disk should not stop generation.
        }
    }

    private loadStorage(): void {
        try {
            const raw = localStorage.getItem(STORAGE_KEY);
            if (raw === null)
                return;
            const parsed: unknown = JSON.parse(raw);
            if (!isRecord(parsed) || !Array.isArray(parsed.chats))
                return;
            const chats = parsed.chats.flatMap(entry => {
                const chat = storedChat(entry);
                return chat === null ? [] : [chat];
            });
            if (chats.length === 0)
                return;
            this.chats = chats;
            const requested = typeof parsed.activeId === "string" ? parsed.activeId : "";
            this.activeId = chats.some(chat => chat.id === requested) ? requested : chats[0]!.id;
        }
        catch {
            // Ignore unreadable history and start empty.
        }
    }

    private emit(): void {
        this.view = this.build();
        for (const listener of this.listeners)
            listener();
    }

    private build(): View {
        const chat = this.chats.find(item => item.id === this.activeId) ?? this.chats[0];
        const attention = this.attentionView(chat ?? null);
        const turns = chat === undefined ? [] : chat.turns.map(turn => this.displayTurn(turn, attention));
        const millions = this.paramsMillions ?? 162;
        return {
            phase: this.phase,
            load: this.load,
            error: this.error,
            contextNote: this.contextNote,
            paramsLabel: `${millions}M model, trained and run on TenGear, my from-scratch ML framework. No server.`,
            backendLabel: this.backendLabel,
            backendTone: this.backendTone,
            tokensPerSecond: this.tokensPerSecond,
            tokenCount: this.model?.length ?? 0,
            maxTokens: this.model?.maxSeq ?? gpt2ModelConfig.maxSeq,
            memoryMb: this.memoryTotal(),
            temperature: this.temperature,
            speed: this.speed,
            paused: this.paused,
            chats: this.chats
                .filter(item => item.turns.length > 0)
                .slice()
                .sort((left, right) => right.updatedAt - left.updatedAt)
                .map(item => ({ id: item.id, title: item.title, active: item.id === this.activeId })),
            turns,
            candidates: this.candidateView(),
            step: this.step,
            sampledLabel: this.sampledId === null || this.encoder === null ? null : decodeToken(this.encoder, this.sampledId),
            canSend: this.phase === "ready" && this.model !== null,
            canPause: this.phase === "generating",
            canBranch: this.phase === "generating" || this.phase === "ready",
            canReset: this.phase !== "loading" && this.model !== null && this.encoder !== null,
            webgpuHelp: this.webgpuHelp,
        };
    }

    private memoryTotal(): number | null {
        if (this.modelBytes === null)
            return null;
        const bytes = this.modelBytes + attentionBytes(this.chats) + (this.logits?.byteLength ?? 0);
        return Math.round(bytes / (1024 * 1024));
    }

    private candidateView(): ViewCandidate[] {
        if (this.logits === null || this.encoder === null)
            return [];
        if (this.cachedCandidates !== null)
            return this.cachedCandidates;
        const encoder = this.encoder;
        this.cachedCandidates = rankCandidates(this.logits, 0, this.logits.length, this.temperature).map(candidate => ({
            id: candidate.id,
            label: decodeToken(encoder, candidate.id),
            probability: candidate.probability,
            sampled: candidate.id === this.sampledId,
        }));
        return this.cachedCandidates;
    }

    private attentionView(chat: Chat | null): { heats: Map<number, number>; caption: string | null; hoverIndex: number | null } {
        if (chat === null || this.encoder === null || this.hoverIndex === null)
            return { heats: new Map(), caption: null, hoverIndex: null };
        const hover = visibleTokens(chat).find(node => node.contextIndex === this.hoverIndex && node.attention !== null);
        if (hover?.attention == null)
            return { heats: new Map(), caption: null, hoverIndex: null };
        let best: { node: TokenNode; weight: number } | null = null;
        const weights: { index: number; weight: number }[] = [];
        for (const node of visibleTokens(chat)) {
            if (node.contextIndex < 0 || node.contextIndex >= hover.contextIndex)
                continue;
            const weight = hover.attention[node.contextIndex] ?? 0;
            weights.push({ index: node.contextIndex, weight });
            if (best === null || weight > best.weight)
                best = { node, weight };
        }
        const max = best?.weight ?? 0;
        const heats = new Map<number, number>();
        if (max > 0) {
            for (const entry of weights)
                heats.set(entry.index, entry.weight / max);
        }
        const hovering = captionText(decodeToken(this.encoder, hover.id));
        const layer = gpt2ModelConfig.nLayer;
        const caption = best !== null && max > 0
            ? `Attention peek: hovering ${hovering} · layer ${layer}, avg of heads · strongest on ${captionText(decodeToken(this.encoder, best.node.id))} (${max.toFixed(2)})`
            : `Attention peek: hovering ${hovering} · layer ${layer}, avg of heads`;
        return { heats, caption, hoverIndex: hover.contextIndex };
    }

    private displayTurn(turn: Turn, attention: { heats: Map<number, number>; caption: string | null; hoverIndex: number | null }): ViewTurn {
        if (turn.role === "user")
            return { role: "user", content: turn.content };
        const path = activePath(turn.reply);
        const fork = forkInfo(turn.reply);
        const hoveredHere = path.some(node => node.contextIndex === attention.hoverIndex);
        return {
            role: "assistant",
            tokens: path.map((node, index) => ({
                key: `${index}-${node.contextIndex}-${node.id}`,
                text: this.encoder === null ? "" : decodeToken(this.encoder, node.id),
                contextIndex: node.contextIndex,
                heat: attention.heats.get(node.contextIndex) ?? 0,
                hovered: node.contextIndex === attention.hoverIndex,
                interactive: node.attention !== null,
            })),
            fork,
            caption: hoveredHere ? attention.caption : null,
            live: turn.reply.open && (this.phase === "generating" || this.phase === "restoring"),
        };
    }
}

function blankChat(): Chat {
    return { id: crypto.randomUUID(), title: "New chat", updatedAt: Date.now(), turns: [] };
}

function makeNode(id: number, contextIndex: number): TokenNode {
    return { id, contextIndex, attention: null, children: [], active: 0 };
}

function activePath(reply: Reply): TokenNode[] {
    if (reply.roots.length === 0)
        return [];
    const path: TokenNode[] = [];
    let node: TokenNode | undefined = reply.roots[reply.activeRoot];
    while (node !== undefined) {
        path.push(node);
        node = node.children[node.active];
    }
    return path;
}

function visibleTokens(chat: Chat): TokenNode[] {
    const tokens: TokenNode[] = [];
    for (const turn of chat.turns) {
        if (turn.role === "assistant")
            tokens.push(...activePath(turn.reply));
    }
    return tokens;
}

function deepestFork(reply: Reply): Fork | null {
    let found: Fork | null = null;
    if (reply.roots.length > 1)
        found = { reply, parent: null, active: reply.activeRoot, count: reply.roots.length, step: 1 };
    const path = activePath(reply);
    for (let index = 0; index < path.length; index++) {
        const node = path[index]!;
        if (node.children.length > 1)
            found = { reply, parent: node, active: node.active, count: node.children.length, step: index + 2 };
    }
    return found;
}

function forkInfo(reply: Reply): { step: number; index: number; count: number } | null {
    const fork = deepestFork(reply);
    if (fork === null)
        return null;
    return { step: fork.step, index: fork.active, count: fork.count };
}

function sampledSibling(reply: Reply | null, chosen: TokenNode): TokenNode | null {
    if (reply === null)
        return null;
    if (reply.roots.includes(chosen)) {
        const other = reply.roots.find(node => node !== chosen);
        return other ?? null;
    }
    for (const node of walk(reply)) {
        if (node.children.includes(chosen))
            return node.children.find(child => child !== chosen) ?? null;
    }
    return null;
}

function attentionBytes(chats: Chat[]): number {
    let bytes = 0;
    for (const chat of chats) {
        for (const turn of chat.turns) {
            if (turn.role !== "assistant")
                continue;
            for (const node of walk(turn.reply)) {
                if (node.attention !== null)
                    bytes += node.attention.byteLength;
            }
        }
    }
    return bytes;
}

function walk(reply: Reply): TokenNode[] {
    const nodes: TokenNode[] = [];
    const visit = (node: TokenNode) => {
        nodes.push(node);
        for (const child of node.children)
            visit(child);
    };
    for (const root of reply.roots)
        visit(root);
    return nodes;
}

function restoredContextIds(encoder: Encoder, turns: Turn[]): number[] {
    const ids: number[] = [];
    for (const turn of turns) {
        if (turn.role === "user") {
            const span = ids.length === 0 ? promptIds(encoder, turn.content) : encodeNextTurn(encoder, turn.content);
            ids.push(...span);
        }
        else {
            for (const node of activePath(turn.reply))
                ids.push(node.id);
            ids.push(EOT);
        }
    }
    return ids;
}

function promptIds(encoder: Encoder, content: string): number[] {
    const ids = encodeTurns(encoder, [{ role: "user", content }, { role: "assistant", content: "" }]);
    if (ids === undefined)
        throw new Error("conversation produced no tokens");
    return ids;
}

function decodeToken(encoder: Encoder, id: number): string {
    return encoder.decode([id]);
}

function captionText(text: string): string {
    const trimmed = text.replace(/\s+/g, " ").trim();
    return trimmed.length > 0 ? trimmed : "·";
}

function toStored(chat: Chat, encoder: Encoder | null): { id: string; title: string; updatedAt: number; messages: unknown[] } {
    return {
        id: chat.id,
        title: chat.title,
        updatedAt: chat.updatedAt,
        messages: chat.turns.map(turn => {
            if (turn.role === "user")
                return { role: "user", content: turn.content };
            const tokenIds = activePath(turn.reply).map(node => node.id);
            const content = encoder === null ? "" : tokenIds.length === 0 ? "" : encoder.decode(tokenIds);
            return { role: "assistant", content, tokenIds };
        }),
    };
}

function storedChat(value: unknown): Chat | null {
    if (!isRecord(value) || typeof value.id !== "string" || typeof value.title !== "string")
        return null;
    if (typeof value.updatedAt !== "number" || !Array.isArray(value.messages))
        return null;
    const turns: Turn[] = [];
    for (const message of value.messages) {
        if (!isRecord(message) || (message.role !== "user" && message.role !== "assistant") || typeof message.content !== "string")
            return null;
        if (message.role === "user") {
            turns.push({ role: "user", content: message.content });
            continue;
        }
        const tokenIds = Array.isArray(message.tokenIds)
            ? message.tokenIds.filter((id): id is number => typeof id === "number" && Number.isInteger(id) && id >= 0)
            : [];
        turns.push({ role: "assistant", reply: chain(tokenIds) });
    }
    return { id: value.id, title: value.title, updatedAt: value.updatedAt, turns };
}

function chain(ids: number[]): Reply {
    const reply: Reply = { roots: [], activeRoot: 0, open: false };
    let parent: TokenNode | null = null;
    for (const id of ids) {
        const node = makeNode(id, -1);
        if (parent === null)
            reply.roots = [node];
        else {
            parent.children = [node];
            parent.active = 0;
        }
        parent = node;
    }
    return reply;
}

function describeBackend(kind: BackendKind | null): { label: string; tone: View["backendTone"] } {
    if (kind === "webgpu")
        return { label: "WebGPU", tone: "webgpu" };
    if (kind === "cpu" || kind === "native-cpu")
        return { label: "CPU", tone: "cpu" };
    if (kind === "cuda")
        return { label: "CUDA", tone: "other" };
    return { label: "—", tone: "other" };
}

function delayMs(speed: number): number {
    return (100 - speed) * 10;
}

function clamp(value: number, min: number, max: number): number {
    if (Number.isNaN(value))
        return min;
    return Math.min(max, Math.max(min, value));
}

function mod(value: number, count: number): number {
    return ((value % count) + count) % count;
}

function sleep(ms: number): Promise<void> {
    return new Promise(resolve => setTimeout(resolve, ms));
}

function isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === "object" && value !== null && !Array.isArray(value);
}
