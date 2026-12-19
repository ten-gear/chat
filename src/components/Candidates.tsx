import type { ViewCandidate } from "../session.js";

export function Candidates({
    step,
    temperature,
    candidates,
    sampledLabel,
    interactive,
    onChoose,
}: {
    step: number | null;
    temperature: number;
    candidates: ViewCandidate[];
    sampledLabel: string | null;
    interactive: boolean;
    onChoose: (id: number) => void;
}) {
    const probabilityLine = step === null ? "Top 10 by probability" : `Top 10 by probability · step ${step}`;
    return (
        <section className="card candidates">
            <h2>Next-token candidates</h2>
            <p className="sub desktop-only">{probabilityLine}</p>
            <p className="hint desktop-only">Click a token to branch the reply from here</p>
            <p className="sub mobile-only">{probabilityLine} · tap one to branch</p>
            {candidates.length === 0
                ? <p className="empty-candidates">Tokens show up here while the model is writing.</p>
                : (
                    <ol className="candidate-list">
                        {candidates.map((candidate, index) => (
                            <li key={candidate.id}>
                                <button
                                    type="button"
                                    className={candidate.sampled ? "candidate sampled" : "candidate"}
                                    onClick={() => onChoose(candidate.id)}
                                    disabled={!interactive}
                                >
                                    <span className="rank">{index + 1}</span>
                                    <span className="chip">
                                        <span className="chip-fill" aria-hidden="true" style={{ width: `${Math.max(2, candidate.probability * 100)}%` }} />
                                        <span className="chip-text">{visibleToken(candidate.label)}</span>
                                    </span>
                                    <span className="bar" aria-hidden="true"><span style={{ width: `${Math.max(2, candidate.probability * 100)}%` }} /></span>
                                    <span className="percent">{Math.round(candidate.probability * 100)}%</span>
                                </button>
                            </li>
                        ))}
                    </ol>
                )}
            {sampledLabel !== null
                ? <p className="sampled">Sampled: <code>{visibleToken(sampledLabel)}</code> · temp {temperature.toFixed(2)}</p>
                : null}
        </section>
    );
}

function visibleToken(text: string): string {
    let index = 0;
    while (text[index] === " ")
        index += 1;
    return " ".repeat(index) + text.slice(index).replaceAll("\n", "↵").replaceAll("\t", "⇥");
}
