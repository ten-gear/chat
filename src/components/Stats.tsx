export function Stats({
    tokensPerSecond,
    backendLabel,
    backendTone,
    tokenCount,
    maxTokens,
    memoryMb,
}: {
    tokensPerSecond: number | null;
    backendLabel: string;
    backendTone: "webgpu" | "cpu" | "other";
    tokenCount: number;
    maxTokens: number;
    memoryMb: number | null;
}) {
    return (
        <section className="card stats">
            <div>
                <p className="stat-label">Tokens / s</p>
                <p className="stat-value">{tokensPerSecond === null ? "—" : tokensPerSecond.toFixed(1)}</p>
            </div>
            <div>
                <p className="stat-label">Backend</p>
                <p className="stat-value backend">
                    <span className={`dot ${backendTone}`} />
                    {backendLabel}
                </p>
            </div>
            <div>
                <p className="stat-label">Tokens</p>
                <p className="stat-value">{tokenCount} / {maxTokens}</p>
            </div>
            <div>
                <p className="stat-label">Memory</p>
                <p className="stat-value">{memoryMb === null ? "—" : `${memoryMb} MB`}</p>
            </div>
        </section>
    );
}
