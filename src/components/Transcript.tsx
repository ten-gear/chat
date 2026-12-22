import { useEffect, useRef, useState, type ReactNode, type TouchEvent } from "react";
import { segmentReply } from "../code_blocks.js";
import type { Phase, ViewToken, ViewTurn } from "../session.js";
import type { LoadProgress } from "../weights.js";
import { ChatHistory, type ChatItem } from "./Sidebar.js";
import { WebGpuDialog } from "./WebGpuDialog.js";

export function Transcript({
    phase,
    load,
    error,
    contextNote,
    turns,
    onHover,
    onBranch,
    canBranch,
    webgpuHelp,
    chats,
    historyOpen,
    historyDisabled,
    onHistoryToggle,
    onHistoryClose,
    onNewChat,
    onOpenChat,
    children,
}: {
    phase: Phase;
    load: LoadProgress;
    error: string | null;
    contextNote: string | null;
    turns: ViewTurn[];
    onHover: (contextIndex: number | null) => void;
    onBranch: (delta: number) => void;
    canBranch: boolean;
    webgpuHelp: boolean;
    chats: ChatItem[];
    historyOpen: boolean;
    historyDisabled: boolean;
    onHistoryToggle: () => void;
    onHistoryClose: () => void;
    onNewChat: () => void;
    onOpenChat: (id: string) => void;
    children: ReactNode;
}) {
    const scroller = useRef<HTMLDivElement>(null);
    const swipe = useRef<{ x: number; y: number } | null>(null);
    const [helpOpen, setHelpOpen] = useState(false);
    const tokenCount = turns.reduce((total, turn) => total + (turn.role === "assistant" ? turn.tokens.length : 0), 0);
    useEffect(() => {
        const node = scroller.current;
        if (node !== null)
            node.scrollTop = node.scrollHeight;
    }, [tokenCount, phase, turns.length]);

    const onDrawerTouchStart = (event: TouchEvent<HTMLElement>) => {
        const touch = event.changedTouches[0];
        swipe.current = { x: touch.clientX, y: touch.clientY };
    };
    const onDrawerTouchEnd = (event: TouchEvent<HTMLElement>) => {
        const start = swipe.current;
        swipe.current = null;
        if (start === null)
            return;
        const touch = event.changedTouches[0];
        const dx = touch.clientX - start.x;
        const dy = touch.clientY - start.y;
        if (dx < -40 && Math.abs(dx) > Math.abs(dy))
            onHistoryClose();
    };

    return (
        <section className="card transcript-card">
            <div className="chat-toolbar">
                <button
                    type="button"
                    className="history-toggle"
                    aria-expanded={historyOpen}
                    aria-controls="chat-history-drawer"
                    onClick={onHistoryToggle}
                >
                    ☰ History
                </button>
                <button type="button" className="chat-new" onClick={onNewChat} disabled={historyDisabled}>+ New chat</button>
            </div>
            <div
                className="transcript"
                ref={scroller}
                aria-live="polite"
                onPointerUp={event => {
                    if (event.pointerType !== "mouse")
                        onHover(null);
                }}
            >
                {phase === "loading" || phase === "error" || (phase === "restoring" && turns.length === 0)
                    ? <Status load={phase === "error" ? { label: error ?? "The model failed to load.", detail: null, fraction: null } : load} error={phase === "error"} />
                    : null}
                {turns.map((turn, index) => turn.role === "user"
                    ? <p key={index} className="user-bubble">{turn.content}</p>
                    : (
                        <div
                            key={index}
                            className="assistant"
                            onPointerLeave={event => {
                                if (event.pointerType === "mouse")
                                    onHover(null);
                            }}
                        >
                            <Reply tokens={turn.tokens} live={turn.live} onHover={onHover} />
                            {turn.fork ? (
                                <p className="branch">
                                    Branched at step {turn.fork.step}
                                    <button type="button" onClick={() => onBranch(-1)} disabled={!canBranch} aria-label="Previous branch">‹</button>
                                    <span>{turn.fork.index + 1} / {turn.fork.count}</span>
                                    <button type="button" onClick={() => onBranch(1)} disabled={!canBranch} aria-label="Next branch">›</button>
                                </p>
                            ) : null}
                        </div>
                    ))}
                {contextNote ? <p className="note">{contextNote}</p> : null}
                {phase === "ready" && turns.length === 0 ? <p className="hint-copy">The model runs here, keep it simple. For example: {webgpuHelp ? <button type="button" className="webgpu-warn" onClick={() => setHelpOpen(true)} aria-label="WebGPU is unavailable">⚠️</button> : null}<br />
                    What is the capital of France?<br />
                    Write me a Python function that sums an array of numbers<br />
                    Write a C++ function that determines whether a number is prime
                </p> : null}
                {phase === "restoring" && turns.length > 0 ? <p className="note">{load.label}</p> : null}
            </div>
            {children}
            <div
                className={historyOpen ? "history-scrim open" : "history-scrim"}
                onClick={onHistoryClose}
            />
            <aside
                id="chat-history-drawer"
                className={historyOpen ? "history-drawer open" : "history-drawer"}
                aria-hidden={!historyOpen}
                onTouchStart={onDrawerTouchStart}
                onTouchEnd={onDrawerTouchEnd}
            >
                <ChatHistory chats={chats} disabled={historyDisabled} onNew={onNewChat} onOpen={onOpenChat} />
            </aside>
            {helpOpen ? <WebGpuDialog onClose={() => setHelpOpen(false)} /> : null}
        </section>
    );
}

function Status({ load, error }: { load: LoadProgress; error: boolean }) {
    const bytes = error ? null : formatLoadBytes(load);
    return (
        <div className={error ? "status error" : "status"}>
            <p>{load.label}</p>
            {!error && load.detail ? <p className="status-detail">{load.detail}</p> : null}
            {bytes === null ? null : <p className="status-bytes">{bytes}</p>}
            {load.fraction === null || error
                ? null
                : (
                    <div className="progress" role="progressbar" aria-valuenow={Math.round(load.fraction * 100)} aria-valuemin={0} aria-valuemax={100}>
                        <span style={{ width: `${Math.round(load.fraction * 100)}%` }} />
                    </div>
                )}
        </div>
    );
}

function formatLoadBytes(load: LoadProgress): string | null {
    if (load.received === undefined)
        return null;
    const received = `${(load.received / 1_000_000).toFixed(1)} MB`;
    const total = load.total != null && Number.isFinite(load.total)
        ? ` / ${(load.total / 1_000_000).toFixed(1)} MB`
        : "";
    const cache = load.label === "Loading cached weights" ? " from cache" : "";
    return `${received}${total}${cache}`;
}

function Reply({ tokens, live, onHover }: { tokens: ViewToken[]; live: boolean; onHover: (contextIndex: number | null) => void }) {
    const segments = segmentReply(tokens);
    if (segments.length === 0)
        return live ? <p className="tokens"><span className="cursor" aria-hidden="true" /></p> : null;
    return segments.map((segment, index) => {
        const last = index === segments.length - 1;
        const cursor = last && live ? <span className="cursor" aria-hidden="true" /> : null;
        if (segment.kind === "code")
            return (
                <pre key={index} className="code-block">
                    {segment.language.length > 0 ? <span className="code-lang">{segment.language}</span> : null}
                    <code className="code-body">{spans(segment.pieces, onHover)}{cursor}</code>
                </pre>
            );
        return (
            <p key={index} className="tokens">
                {segment.runs.map((run, runIndex) => run.inline
                    ? <code key={runIndex} className="inline-code">{spans(run.pieces, onHover)}</code>
                    : spans(run.pieces, onHover, runIndex))}
                {cursor}
            </p>
        );
    });
}

function spans(pieces: { token: ViewToken; text: string; part: number }[], onHover: (contextIndex: number | null) => void, keyPrefix = 0) {
    return pieces.map(piece => (
        <TokenSpan key={`${keyPrefix}-${piece.token.key}-${piece.part}`} token={piece.token} text={piece.text} onHover={onHover} />
    ));
}

function TokenSpan({ token, text, onHover }: { token: ViewToken; text: string; onHover: (contextIndex: number | null) => void }) {
    return (
        <span
            className={tokenClass(token.hovered, token.heat)}
            style={token.heat > 0 ? { ["--heat" as string]: token.heat.toFixed(3) } : undefined}
            onPointerEnter={token.interactive ? event => {
                if (event.pointerType === "mouse")
                    onHover(token.contextIndex);
            } : undefined}
            onPointerUp={token.interactive ? event => {
                if (event.pointerType === "mouse")
                    return;
                event.stopPropagation();
                onHover(token.hovered ? null : token.contextIndex);
            } : undefined}
        >
            {text}
        </span>
    );
}

function tokenClass(hovered: boolean, heat: number): string {
    const names = ["token"];
    if (hovered)
        names.push("hovered");
    if (heat > 0.04)
        names.push("hot");
    return names.join(" ");
}
