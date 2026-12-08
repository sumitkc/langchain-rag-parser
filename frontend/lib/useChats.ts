"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { streamAsk } from "./api";
import type { Chat, ChatMessage } from "./types";

const STORAGE_KEY = "chat-history-v1";

const uid = () => crypto.randomUUID();

export function useChats() {
  const [chats, setChats] = useState<Chat[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  // Load saved chats once on the client.
  useEffect(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) setChats(JSON.parse(raw));
    } catch {
      // ignore corrupt storage
    }
    setLoaded(true);
  }, []);

  useEffect(() => {
    if (!loaded) return;
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(chats));
    } catch {
      // storage may be full or unavailable
    }
  }, [chats, loaded]);

  const activeChat = chats.find((c) => c.id === activeId) ?? null;

  const updateChat = useCallback((id: string, fn: (chat: Chat) => Chat) => {
    setChats((prev) => prev.map((c) => (c.id === id ? fn(c) : c)));
  }, []);

  const newChat = useCallback(() => {
    abortRef.current?.abort();
    setActiveId(null);
    setError(null);
  }, []);

  const selectChat = useCallback((id: string) => {
    abortRef.current?.abort();
    setActiveId(id);
    setError(null);
  }, []);

  const deleteChat = useCallback(
    (id: string) => {
      if (id === activeId) abortRef.current?.abort();
      setChats((prev) => prev.filter((c) => c.id !== id));
      setActiveId((cur) => (cur === id ? null : cur));
    },
    [activeId]
  );

  const stop = useCallback(() => abortRef.current?.abort(), []);

  const send = useCallback(
    async (text: string) => {
      const content = text.trim();
      if (!content || isStreaming) return;

      setError(null);
      const userMsg: ChatMessage = { id: uid(), role: "user", content };
      const assistantMsg: ChatMessage = { id: uid(), role: "assistant", content: "" };

      let chatId = activeId;
      let history: ChatMessage[] = activeChat?.messages ?? [];

      if (!chatId) {
        chatId = uid();
        history = [];
        const title = content.length > 40 ? content.slice(0, 40) + "…" : content;
        setChats((prev) => [
          { id: chatId!, title, messages: [userMsg, assistantMsg], updatedAt: Date.now() },
          ...prev,
        ]);
        setActiveId(chatId);
      } else {
        updateChat(chatId, (c) => ({
          ...c,
          messages: [...c.messages, userMsg, assistantMsg],
          updatedAt: Date.now(),
        }));
      }

      const id = chatId;
      const controller = new AbortController();
      abortRef.current = controller;
      setIsStreaming(true);

      try {
        const payload = [...history, userMsg].map(({ role, content }) => ({ role, content }));
        for await (const piece of streamAsk(payload, controller.signal)) {
          updateChat(id, (c) => ({
            ...c,
            messages: c.messages.map((m) =>
              m.id === assistantMsg.id ? { ...m, content: m.content + piece } : m
            ),
          }));
        }
      } catch (err) {
        if (!(err instanceof DOMException && err.name === "AbortError")) {
          setError(err instanceof Error ? err.message : "Something went wrong");
        }
      } finally {
        // Drop an assistant message that never received any text.
        updateChat(id, (c) => ({
          ...c,
          messages: c.messages.filter((m) => m.id !== assistantMsg.id || m.content !== ""),
        }));
        setIsStreaming(false);
        abortRef.current = null;
      }
    },
    [activeId, activeChat, isStreaming, updateChat]
  );

  return {
    chats,
    activeChat,
    activeId,
    isStreaming,
    error,
    send,
    stop,
    newChat,
    selectChat,
    deleteChat,
  };
}
