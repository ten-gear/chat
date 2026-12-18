export type WebGpuStep = {
    text: string;
    copy: string | null;
};

export type WebGpuAdvice = {
    lead: string;
    steps: WebGpuStep[];
};

export type WebGpuClient = {
    agent: string;
    secure: boolean;
    brave: boolean;
    ios: boolean;
};

export function currentWebGpuClient(): WebGpuClient {
    const agent = navigator.userAgent;
    return {
        agent,
        secure: window.isSecureContext,
        brave: "brave" in navigator,
        ios: /iPhone|iPad|iPod/.test(agent) || (/Macintosh/.test(agent) && navigator.maxTouchPoints > 1),
    };
}

export function webgpuAdvice(client: WebGpuClient): WebGpuAdvice {
    if (!client.secure)
        return {
            lead: "Browsers only offer WebGPU on a secure page.",
            steps: [{ text: "Open this page over HTTPS, then reload.", copy: null }],
        };

    const { agent } = client;
    if (client.ios)
        return {
            lead: "On an iPhone or iPad, WebGPU comes with the system.",
            steps: [
                { text: "Update to iOS 26 or iPadOS 26 or later. WebGPU is on in WebKit, which every browser on this device uses.", copy: null },
                { text: "On an older system, open Settings, Apps, Safari, Advanced, Feature Flags, turn on WebGPU, then restart Safari.", copy: null },
            ],
        };

    const android = /Android/.test(agent);
    const firefox = /Firefox\//.test(agent);
    if (android && firefox)
        return {
            lead: "Firefox on Android keeps WebGPU off in the regular release.",
            steps: [
                { text: "Install Firefox Beta or Nightly.", copy: null },
                { text: "Open this address, accept the warning, and set gfx.webgpu.ignore-blocklist to true.", copy: "about:config" },
                { text: "Reload this page.", copy: null },
            ],
        };

    if (android)
        return {
            lead: "This browser keeps WebGPU off for some Android GPUs until you enable it. This needs Android 12 or newer.",
            steps: [
                { text: "Open a new tab, go to this address, and set Unsafe WebGPU Support to Enabled.", copy: chromiumFlag(agent, client.brave) },
                { text: "Relaunch the browser, then reload this page.", copy: null },
            ],
        };

    if (firefox)
        return {
            lead: "Update Firefox. Where WebGPU is still off, turn the preference on.",
            steps: [
                { text: "Open this address, accept the warning, and set dom.webgpu.enabled to true.", copy: "about:config" },
                { text: "Reload this page.", copy: null },
            ],
        };

    const safari = /Safari\//.test(agent) && !/Chrome|Chromium|Edg|OPR|Android/.test(agent);
    if (safari)
        return {
            lead: "Safari offers WebGPU starting with macOS 26. Safari on earlier macOS versions does not offer WebGPU.",
            steps: [{ text: "Update to macOS 26, then reload this page.", copy: null }],
        };

    if (/Chrome|Chromium|Edg|OPR/.test(agent) || client.brave) {
        const flag = chromiumFlag(agent, client.brave);
        const linux = /Linux/.test(agent) && !/Android|CrOS/.test(agent);
        if (linux)
            return {
                lead: "On Linux, this flag is how Chrome turns WebGPU on for a GPU outside its allowlist.",
                steps: [
                    { text: "Open a new tab, paste this address, and set Unsafe WebGPU Support to Enabled.", copy: flag },
                    { text: "Relaunch the browser, then reload this page.", copy: null },
                ],
            };
        return {
            lead: "WebGPU is normally already on in this browser.",
            steps: [
                { text: "Turn on graphics acceleration. Open this address, enable Use graphics acceleration when available, and relaunch.", copy: chromiumSettings(agent, client.brave) },
                { text: "If WebGPU is still blocked, open this address and set Unsafe WebGPU Support to Enabled, then relaunch.", copy: flag },
                { text: "Reload this page.", copy: null },
            ],
        };
    }

    return {
        lead: "Open this page in a current Chrome, Edge, or Safari.",
        steps: [],
    };
}

function chromiumScheme(agent: string, brave: boolean): string {
    if (brave) return "brave";
    if (/EdgA?\//.test(agent)) return "edge";
    if (/OPR\/|Opera/.test(agent)) return "opera";
    return "chrome";
}

function chromiumFlag(agent: string, brave: boolean): string {
    return `${chromiumScheme(agent, brave)}://flags/#enable-unsafe-webgpu`;
}

function chromiumSettings(agent: string, brave: boolean): string {
    return `${chromiumScheme(agent, brave)}://settings/system`;
}
