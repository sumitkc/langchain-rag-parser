"use client";

import { useEffect, useRef, useState } from "react";

interface Props {
  isStreaming: boolean;
  onSend: (text: string) => void;
  onStop: () => void;
}

export default function Composer({ isStreaming, onSend, onStop }: Props) {
  const [value, setValue] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);

  // Auto-grow the textarea up to a max height.
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [value]);

  const submit = () => {
    if (!value.trim() || isStreaming) return;
    onSend(value);
    setValue("");
  };

  return (
    <div className="composer-wrap">
      <div className="composer">
        <textarea
          ref={ref}
          rows={1}
          value={value}
          placeholder="Ask anything"
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              submit();
            }
          }}
        />
        {isStreaming ? (
          <button className="send-btn" onClick={onStop} aria-label="Stop generating">
            <span className="stop-icon" />
          </button>
        ) : (
          <button className="send-btn" onClick={submit} disabled={!value.trim()} aria-label="Send message">
            ↑
          </button>
        )}
      </div>
      <p className="disclaimer">AI can make mistakes. Check important info.</p>
    </div>
  );
}
