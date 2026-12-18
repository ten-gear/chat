export type Piece<T> = {
    token: T;
    text: string;
    part: number;
};

export type Run<T> = {
    inline: boolean;
    pieces: Piece<T>[];
};

export type Segment<T> =
    | { kind: "prose"; runs: Run<T>[] }
    | { kind: "code"; language: string; pieces: Piece<T>[] };

type Region =
    | { kind: "prose"; start: number; end: number }
    | { kind: "code"; start: number; end: number; language: string };

export function segmentReply<T extends { text: string }>(tokens: T[]): Segment<T>[] {
    const text = tokens.map(token => token.text).join("");
    return regions(text).map(region => {
        if (region.kind === "code")
            return { kind: "code", language: region.language, pieces: piecesIn(tokens, region.start, region.end) };
        return { kind: "prose", runs: inlineRuns(tokens, text, region.start, region.end) };
    });
}

function regions(text: string): Region[] {
    const found: Region[] = [];
    let proseStart = 0;
    let index = 0;
    while (index < text.length) {
        const open = matchFence(text, index, false);
        if (open === null) {
            index += 1;
            continue;
        }
        if (index > proseStart)
            found.push({ kind: "prose", start: proseStart, end: index });
        const close = findClose(text, open.end);
        if (close === null) {
            found.push({ kind: "code", start: open.end, end: text.length, language: open.language });
            proseStart = text.length;
            break;
        }
        found.push({ kind: "code", start: open.end, end: close.start, language: open.language });
        index = close.end;
        proseStart = index;
    }
    if (proseStart < text.length)
        found.push({ kind: "prose", start: proseStart, end: text.length });
    return found;
}

function findClose(text: string, from: number): { start: number; end: number } | null {
    let index = from;
    while (index < text.length) {
        const close = matchFence(text, index, true);
        if (close !== null)
            return { start: index, end: close.end };
        index += 1;
    }
    return null;
}

function matchFence(text: string, index: number, closing: boolean): { end: number; language: string } | null {
    if (index > 0 && text[index - 1] !== "\n")
        return null;
    let cursor = index;
    let spaces = 0;
    while (cursor < text.length && text[cursor] === " " && spaces < 3) {
        cursor += 1;
        spaces += 1;
    }
    const ticks = cursor;
    while (cursor < text.length && text[cursor] === "`")
        cursor += 1;
    if (cursor - ticks < 3)
        return null;
    if (closing) {
        while (cursor < text.length && (text[cursor] === " " || text[cursor] === "\t"))
            cursor += 1;
        if (cursor < text.length && text[cursor] !== "\n")
            return null;
        if (text[cursor] === "\n")
            cursor += 1;
        return { end: cursor, language: "" };
    }
    const infoStart = cursor;
    while (cursor < text.length && text[cursor] !== "\n")
        cursor += 1;
    const language = text.slice(infoStart, cursor).trim().split(/\s+/)[0] ?? "";
    if (text[cursor] === "\n")
        cursor += 1;
    return { end: cursor, language };
}

function inlineRuns<T extends { text: string }>(tokens: T[], text: string, start: number, end: number): Run<T>[] {
    const runs: Run<T>[] = [];
    let proseStart = start;
    let index = start;
    while (index < end) {
        if (!isSingleTick(text, index, start, end)) {
            index += 1;
            continue;
        }
        const close = findInlineClose(text, index, start, end);
        if (close === null)
            break;
        if (index > proseStart)
            runs.push({ inline: false, pieces: piecesIn(tokens, proseStart, index) });
        runs.push({ inline: true, pieces: piecesIn(tokens, index + 1, close) });
        index = close + 1;
        proseStart = index;
    }
    if (proseStart < end)
        runs.push({ inline: false, pieces: piecesIn(tokens, proseStart, end) });
    return runs;
}

function findInlineClose(text: string, open: number, start: number, end: number): number | null {
    let index = open + 1;
    while (index < end && text[index] !== "\n") {
        if (isSingleTick(text, index, start, end))
            return index;
        index += 1;
    }
    return null;
}

function isSingleTick(text: string, index: number, start: number, end: number): boolean {
    if (text[index] !== "`")
        return false;
    if (index > start && text[index - 1] === "`")
        return false;
    if (index + 1 < end && text[index + 1] === "`")
        return false;
    return true;
}

function piecesIn<T extends { text: string }>(tokens: T[], start: number, end: number): Piece<T>[] {
    const pieces: Piece<T>[] = [];
    let offset = 0;
    for (const token of tokens) {
        const tokenStart = offset;
        const tokenEnd = offset + token.text.length;
        offset = tokenEnd;
        const sliceStart = Math.max(tokenStart, start);
        const sliceEnd = Math.min(tokenEnd, end);
        if (sliceStart >= sliceEnd)
            continue;
        pieces.push({
            token,
            text: token.text.slice(sliceStart - tokenStart, sliceEnd - tokenStart),
            part: sliceStart - tokenStart,
        });
    }
    return pieces;
}
