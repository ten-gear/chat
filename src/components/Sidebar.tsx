export type ChatItem = { id: string; title: string; active: boolean };

export function ChatHistory({
    chats,
    disabled,
    onNew,
    onOpen,
}: {
    chats: ChatItem[];
    disabled: boolean;
    onNew: () => void;
    onOpen: (id: string) => void;
}) {
    return (
        <>
            <button type="button" className="new-chat" onClick={onNew} disabled={disabled}>+ New chat</button>
            <p className="recents-label">Recents</p>
            <div className="recents">
                {chats.length === 0
                    ? <p className="empty-recents">No conversations yet</p>
                    : chats.map(chat => (
                        <button
                            key={chat.id}
                            type="button"
                            className={chat.active ? "recent active" : "recent"}
                            onClick={() => onOpen(chat.id)}
                        >
                            {chat.title}
                        </button>
                    ))}
            </div>
        </>
    );
}

export function Sidebar({
    chats,
    disabled,
    onNew,
    onOpen,
}: {
    chats: ChatItem[];
    disabled: boolean;
    onNew: () => void;
    onOpen: (id: string) => void;
}) {
    return (
        <section className="card sidebar">
            <ChatHistory chats={chats} disabled={disabled} onNew={onNew} onOpen={onOpen} />
        </section>
    );
}
