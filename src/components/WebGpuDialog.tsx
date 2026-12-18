import { useState } from "react";
import { currentWebGpuClient, webgpuAdvice } from "../webgpu_help.js";
import { Logo } from "./Logo.js";

export function WebGpuDialog() {
    const advice = webgpuAdvice(currentWebGpuClient());
    return (
        <div className="webgpu-scrim">
            <div className="webgpu-dialog card" role="dialog" aria-modal="true" aria-labelledby="webgpu-title">
                <div className="webgpu-title">
                    <Logo size={22} />
                    <h2 id="webgpu-title">Sorry, this demo needs WebGPU</h2>
                </div>
                <p className="webgpu-lead">{advice.lead}</p>
                {advice.steps.length > 0
                    ? (
                        <ol className="webgpu-steps">
                            {advice.steps.map(step => (
                                <li key={step.text}>
                                    <p>{step.text}</p>
                                    {step.copy === null ? null : <CopyAddress value={step.copy} />}
                                </li>
                            ))}
                        </ol>
                    )
                    : null}
                <button type="button" className="webgpu-reload" onClick={() => location.reload()}>Reload</button>
            </div>
        </div>
    );
}

function CopyAddress({ value }: { value: string }) {
    const [copied, setCopied] = useState(false);
    return (
        <span className="webgpu-copy">
            <code>{value}</code>
            <button
                type="button"
                onClick={() => {
                    void navigator.clipboard.writeText(value).then(() => {
                        setCopied(true);
                        window.setTimeout(() => setCopied(false), 1500);
                    }).catch(() => {});
                }}
            >
                {copied ? "Copied" : "Copy"}
            </button>
        </span>
    );
}
