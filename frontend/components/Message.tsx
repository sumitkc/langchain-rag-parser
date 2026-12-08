import type { ChatMessage } from "@/lib/types";

export default function Message({ message, streaming }: { message: ChatMessage; streaming: boolean }) {
  if (message.role === "user") {
    return (
      <div className="msg msg-user">
        <div className="bubble">{message.content}</div>
      </div>
    );
  }

  return (
    <div className="msg msg-assistant">
      <div className="assistant-text">
        {message.content}
        {streaming && <span className="cursor" aria-hidden />}
      </div>
    </div>
  );
}
