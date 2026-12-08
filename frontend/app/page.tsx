"use client";

import { useEffect, useRef, useState } from "react";
import Composer from "@/components/Composer";
import Message from "@/components/Message";
import Sidebar from "@/components/Sidebar";
import { useChats } from "@/lib/useChats";

export default function Home() {
  const { chats, activeChat, activeId, isStreaming, error, send, stop, newChat, selectChat, deleteChat } =
    useChats();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);

  const messages = activeChat?.messages ?? [];
  const lastContent = messages[messages.length - 1]?.content;

  // Keep the latest text in view while streaming.
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages.length, lastContent]);

  return (
    <div className="app">
      <Sidebar
        chats={chats}
        activeId={activeId}
        open={sidebarOpen}
        onNew={() => {
          newChat();
          setSidebarOpen(false);
        }}
        onSelect={(id) => {
          selectChat(id);
          setSidebarOpen(false);
        }}
        onDelete={deleteChat}
        onClose={() => setSidebarOpen(false)}
      />

      <main className="main">
        <header className="topbar">
          <button className="menu-btn" aria-label="Open sidebar" onClick={() => setSidebarOpen(true)}>
            ☰
          </button>
          <span className="model-name">Chat</span>
        </header>

        {messages.length === 0 ? (
          <div className="empty">
            <h1>What can I help with?</h1>
          </div>
        ) : (
          <div className="thread">
            <div className="thread-inner">
              {messages.map((m, i) => (
                <Message key={m.id} message={m} streaming={isStreaming && i === messages.length - 1} />
              ))}
              {error && <div className="error">{error}</div>}
              <div ref={bottomRef} />
            </div>
          </div>
        )}

        {messages.length === 0 && error && <div className="error empty-error">{error}</div>}
        <Composer isStreaming={isStreaming} onSend={send} onStop={stop} />
      </main>
    </div>
  );
}
