export function Sidebar({
    chats,
    disabled,
    onNew,
    onOpen,
}: {
    chats: { id: string; title: string; active: boolean }[];
    disabled: boolean;
    onNew: () => void;
    onOpen: (id: string) => void;
}) {
    return (
        <section className="card sidebar">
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
        </section>
    );
}
