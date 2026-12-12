import { Tiktoken } from "js-tiktoken/lite";
import gpt2 from "js-tiktoken/ranks/gpt2";

export const SEPARATOR = "<|endoftext|>";
export const EOT = 50256;

const ALLOWED_SPECIAL = [SEPARATOR];

export function createGpt2Encoder(): Tiktoken {
    const encoder = new Tiktoken(gpt2);
    const special = gpt2.special_tokens[SEPARATOR];
    const encoded = encoder.encode(SEPARATOR, [SEPARATOR]);
    if (special !== EOT || encoded.length !== 1 || encoded[0] !== EOT)
        throw new Error(`GPT-2 encoder did not map ${SEPARATOR} to ${EOT}`);
    return encoder;
}

function describe(value: unknown): string {
    if (value === null) return "null";
    if (value === undefined) return "undefined";
    if (Array.isArray(value)) return `an array of ${value.length}`;
    if (typeof value === "object")
        return `an object with keys ${Object.keys(value).slice(0, 8).join(", ")}`;
    return typeof value;
}

type ChatMessage = { role: string; content: string };

function chatMessages(messages: unknown, path: string): ChatMessage[] {
    if (messages === null || messages === undefined) return [];
    if (!Array.isArray(messages))
        throw new Error(`${path} messages is ${describe(messages)}, expected a list of {role, content}`);
    const kept: ChatMessage[] = [];
    for (let i = 0; i < messages.length; i++) {
        const message: unknown = messages[i];
        if (typeof message !== "object" || message === null)
            throw new Error(`${path} message ${i} is ${describe(message)}, expected {role, content}`);
        const record = message as Record<string, unknown>;
        const role = record.role;
        const content = record.content;
        if (typeof role !== "string" || typeof content !== "string")
            throw new Error(`${path} message ${i} is ${describe(message)}, expected {role, content}`);
        if (role.length === 0 && content.length === 0) continue;
        kept.push({ role, content });
    }
    return kept;
}

function appendSegment(encoder: Tiktoken, text: string, ids: number[]): void {
    if (text.length === 0) return;
    const encoded = encoder.encode(text, ALLOWED_SPECIAL);
    for (let i = 0; i < encoded.length; i++)
        ids.push(encoded[i]!);
}

function encodeKept(encoder: Tiktoken, kept: ChatMessage[]): number[] {
    const ids: number[] = [];
    for (let i = 0; i < kept.length; i++) {
        if (i > 0) appendSegment(encoder, "\n", ids);
        const message = kept[i]!;
        appendSegment(encoder, `${message.role}\n`, ids);
        appendSegment(encoder, message.content, ids);
    }
    return ids;
}

// The tokens appended when a cached conversation gains another user turn:
// the joining newline, the user message, and the next assistant header.
export function encodeNextTurn(encoder: Tiktoken, content: string): number[] {
    const ids: number[] = [];
    appendSegment(encoder, "\n", ids);
    appendSegment(encoder, "user\n", ids);
    appendSegment(encoder, content, ids);
    appendSegment(encoder, "\n", ids);
    appendSegment(encoder, "assistant\n", ids);
    return ids;
}

// Turn ids in training order, without the trailing <|endoftext|>.
export function encodeTurns(encoder: Tiktoken, messages: unknown, path = "conversation"): number[] | undefined {
    const kept = chatMessages(messages, path);
    if (kept.length === 0) return undefined;
    return encodeKept(encoder, kept);
}
