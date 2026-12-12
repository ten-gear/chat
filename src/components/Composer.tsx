import { useState, type FormEvent } from "react";

export function Composer({
    disabled,
    generating,
    onSend,
    onStop,
}: {
    disabled: boolean;
    generating: boolean;
    onSend: (text: string) => void;
    onStop: () => void;
}) {
    const [text, setText] = useState("");
    const submit = (event: FormEvent) => {
        event.preventDefault();
        if (generating) {
            onStop();
            return;
        }
        const value = text.trim();
        if (value.length === 0 || disabled)
            return;
        onSend(value);
        setText("");
    };
    return (
        <form className="composer" onSubmit={submit}>
            <input
                value={text}
                onChange={event => setText(event.target.value)}
                placeholder="Ask lobotomy-pt"
                aria-label="Message"
                disabled={disabled}
            />
            {generating
                ? (
                    <button type="submit" className="send" aria-label="Stop">
                        <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                            <rect x="4" y="4" width="8" height="8" rx="1.5" fill="currentColor" />
                        </svg>
                    </button>
                )
                : (
                    <button type="submit" className="send" disabled={disabled || text.trim().length === 0} aria-label="Send">
                        <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                            <path d="M8 13V3M8 3 3.5 7.5M8 3l4.5 4.5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                        </svg>
                    </button>
                )}
        </form>
    );
}
