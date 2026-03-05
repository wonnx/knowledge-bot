"use client";

/**
 * ChatMessage component renders a single chat message bubble.
 *
 * Displays user messages on the right with a blue background,
 * and assistant messages on the left with a gray background.
 * Assistant messages may include source references rendered below.
 */

import type { SourceReference } from "@/types";
import SourceCard from "./SourceCard";

interface ChatMessageProps {
  role: "user" | "assistant";
  content: string;
  sources?: SourceReference[];
  isStreaming?: boolean;
  model?: string;
}

export default function ChatMessage({
  role,
  content,
  sources,
  isStreaming = false,
  model,
}: ChatMessageProps) {
  const isUser = role === "user";

  return (
    <div className={`flex ${isUser ? "justify-end" : "justify-start"} mb-4`}>
      <div className={`max-w-[80%] ${isUser ? "order-2" : "order-1"}`}>
        {/* Avatar */}
        <div
          className={`mb-1 flex items-center gap-2 ${
            isUser ? "flex-row-reverse" : ""
          }`}
        >
          <div
            className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-xs font-bold text-white ${
              isUser ? "bg-blue-600" : "bg-gray-500"
            }`}
          >
            {isUser ? "U" : "AI"}
          </div>
          <span className="text-xs text-gray-500">
            {isUser ? "You" : "Assistant"}
          </span>
          {!isUser && model && (
            <span className="rounded-full bg-gray-100 px-2 py-0.5 text-xs text-gray-400">
              {model}
            </span>
          )}
        </div>

        {/* Message bubble */}
        <div
          className={`rounded-2xl px-4 py-3 ${
            isUser
              ? "bg-blue-600 text-white"
              : "bg-white text-gray-900 shadow-sm ring-1 ring-gray-200"
          }`}
        >
          <div className="whitespace-pre-wrap text-sm leading-relaxed">
            {content}
            {isStreaming && (
              <span className="ml-1 inline-block h-4 w-1 animate-pulse bg-current" />
            )}
          </div>
        </div>

        {/* Source references (assistant only) */}
        {!isUser && sources && sources.length > 0 && (
          <div className="mt-2 space-y-1.5">
            <span className="text-xs font-medium text-gray-500">Sources:</span>
            {sources.map((source, index) => (
              <SourceCard key={`${source.url}-${index}`} source={source} />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
