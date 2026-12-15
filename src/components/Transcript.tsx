import { useEffect, useRef, type ReactNode } from "react";
import type { Phase, ViewTurn } from "../session.js";

export function Transcript({
    phase,
    loadLabel,
    loadFraction,
    error,
    contextNote,
    turns,
    onHover,
    onBranch,
    canBranch,
    children,
}: {
    phase: Phase;
    loadLabel: string;
    loadFraction: number | null;
    error: string | null;
    contextNote: string | null;
    turns: ViewTurn[];
    onHover: (contextIndex: number | null) => void;
    onBranch: (delta: number) => void;
    canBranch: boolean;
    children: ReactNode;
}) {
    const scroller = useRef<HTMLDivElement>(null);
    const tokenCount = turns.reduce((total, turn) => total + (turn.role === "assistant" ? turn.tokens.length : 0), 0);
    useEffect(() => {
        const node = scroller.current;
        if (node !== null)
            node.scrollTop = node.scrollHeight;
    }, [tokenCount, phase, turns.length]);

    return (
        <section className="card transcript-card">
            <div className="transcript" ref={scroller} aria-live="polite">
                {phase === "loading" || phase === "error" || (phase === "restoring" && turns.length === 0)
                    ? <Status label={phase === "error" ? error ?? "The model failed to load." : loadLabel} fraction={phase === "error" ? null : loadFraction} error={phase === "error"} />
                    : null}
                {turns.map((turn, index) => turn.role === "user"
                    ? <p key={index} className="user-bubble">{turn.content}</p>
                    : (
                        <div key={index} className="assistant">
                            <p className="tokens" onMouseLeave={() => onHover(null)}>
                                {turn.tokens.map(token => (
                                    <span
                                        key={token.key}
                                        className={tokenClass(token.hovered, token.heat)}
                                        style={token.heat > 0 ? { ["--heat" as string]: token.heat.toFixed(3) } : undefined}
                                        onMouseEnter={token.interactive ? () => onHover(token.contextIndex) : undefined}
                                    >
                                        {token.text}
                                    </span>
                                ))}
                                {turn.live ? <span className="cursor" aria-hidden="true" /> : null}
                            </p>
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
                {phase === "ready" && turns.length === 0 ? <p className="hint-copy">The model runs here, keep it simple. For example: <br />
                    What color is the sky?<br />
                    Write me a python function that sums an array of numbers
                </p> : null}
                {phase === "restoring" && turns.length > 0 ? <p className="note">{loadLabel}</p> : null}
            </div>
            {children}
        </section>
    );
}

function Status({ label, fraction, error }: { label: string; fraction: number | null; error: boolean }) {
    return (
        <div className={error ? "status error" : "status"}>
            <p>{label}</p>
            {fraction === null || error
                ? null
                : (
                    <div className="progress" role="progressbar" aria-valuenow={Math.round(fraction * 100)} aria-valuemin={0} aria-valuemax={100}>
                        <span style={{ width: `${Math.round(fraction * 100)}%` }} />
                    </div>
                )}
        </div>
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
