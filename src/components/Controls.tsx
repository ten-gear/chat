export function Controls({
    speed,
    temperature,
    paused,
    canPause,
    onSpeed,
    onTemperature,
    onResample,
    onPause,
}: {
    speed: number;
    temperature: number;
    paused: boolean;
    canPause: boolean;
    onSpeed: (value: number) => void;
    onTemperature: (value: number) => void;
    onResample: () => void;
    onPause: () => void;
}) {
    return (
        <section className="card controls">
            <label className="slider-row">
                <span className="slider-name">
                    <span className="label-desktop">Generation speed</span>
                    <span className="label-mobile">Speed</span>
                    <span className="slider-tip" id="speed-hint" role="tooltip">How long the model waits before the next token. 0 waits a second, 100 doesn't wait.</span>
                </span>
                <input
                    type="range"
                    min={0}
                    max={100}
                    step={1}
                    value={speed}
                    style={{ ["--fill" as string]: `${speed}%` }}
                    onChange={event => onSpeed(Number(event.target.value))}
                    aria-describedby="speed-hint"
                />
                <span className="slider-value">{speed}</span>
                <button type="button" className="pause" onClick={onPause} disabled={!canPause} aria-label={paused ? "Resume" : "Pause"}>
                    {paused ? <Play /> : <PauseBars />}
                </button>
            </label>
            <label className="slider-row">
                <span className="slider-name">
                    <span className="label-desktop">Temperature</span>
                    <span className="label-mobile">Temperature</span>
                    <span className="slider-tip" id="temperature-hint" role="tooltip">How random the next token is. 0 always picks the most likely, higher values sometimes choose rarer ones.</span>
                </span>
                <input
                    type="range"
                    min={0}
                    max={2}
                    step={0.01}
                    value={temperature}
                    style={{ ["--fill" as string]: `${(temperature / 2) * 100}%` }}
                    onChange={event => onTemperature(Number(event.target.value))}
                    onPointerUp={onResample}
                    onKeyUp={onResample}
                    aria-valuetext={temperature.toFixed(2)}
                    aria-describedby="temperature-hint"
                />
                <span className="slider-value">{temperature.toFixed(2)}</span>
            </label>
            <button type="button" className="pause-wide" onClick={onPause} disabled={!canPause}>
                {paused ? "▶ Resume" : "❚❚ Pause"}
            </button>
        </section>
    );
}

function PauseBars() {
    return (
        <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
            <rect x="3" y="2" width="2.4" height="10" rx="0.6" fill="currentColor" />
            <rect x="8.6" y="2" width="2.4" height="10" rx="0.6" fill="currentColor" />
        </svg>
    );
}

function Play() {
    return (
        <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
            <path d="M4 2.5v9l8-4.5-8-4.5Z" fill="currentColor" />
        </svg>
    );
}
