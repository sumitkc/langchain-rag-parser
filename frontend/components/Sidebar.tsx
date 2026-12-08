"use client";

import type { Chat } from "@/lib/types";

interface Props {
  chats: Chat[];
  activeId: string | null;
  open: boolean;
  onNew: () => void;
  onSelect: (id: string) => void;
  onDelete: (id: string) => void;
  onClose: () => void;
}

export default function Sidebar({ chats, activeId, open, onNew, onSelect, onDelete, onClose }: Props) {
  return (
    <>
      <div className={`backdrop ${open ? "show" : ""}`} onClick={onClose} />
      <aside className={`sidebar ${open ? "open" : ""}`}>
        <button className="new-chat" onClick={onNew}>
          <span aria-hidden>✎</span> New chat
        </button>

        <div className="history-label">Chats</div>
        <nav className="history">
          {chats.length === 0 && <p className="history-empty">No conversations yet</p>}
          {chats.map((chat) => (
            <div key={chat.id} className={`history-item ${chat.id === activeId ? "active" : ""}`}>
              <button className="history-title" onClick={() => onSelect(chat.id)} title={chat.title}>
                {chat.title}
              </button>
              <button
                className="history-delete"
                aria-label={`Delete chat: ${chat.title}`}
                onClick={() => onDelete(chat.id)}
              >
                ✕
              </button>
            </div>
          ))}
        </nav>
      </aside>
    </>
  );
}
