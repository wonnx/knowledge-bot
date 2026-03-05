"use client";

/**
 * Main chat interface page.
 *
 * Features:
 * - Message input with send button
 * - Streaming response display (SSE consumption)
 * - Source references below each assistant answer
 * - Conversation history sidebar
 * - Source filter dropdown (All, Confluence, Jira, Slack, GitHub)
 */

import AuthGuard from "@/components/AuthGuard";
import ChatMessage from "@/components/ChatMessage";
import Layout from "@/components/Layout";
import {
  consumeChatStream,
  getChatHistory,
  getConversation,
  getModels,
} from "@/lib/api";
import type { ConversationSummary, ModelInfo, SourceReference } from "@/types";
import { useCallback, useEffect, useRef, useState } from "react";

interface DisplayMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: SourceReference[];
  isStreaming?: boolean;
  model?: string;
}

const MODEL_STORAGE_KEY = "kb_selected_model";

const SOURCE_FILTERS = [
  { value: "", label: "All Sources" },
  { value: "confluence", label: "Confluence" },
  { value: "jira", label: "Jira" },
  { value: "slack", label: "Slack" },
  { value: "github", label: "GitHub" },
];

export default function ChatPage() {
  const [messages, setMessages] = useState<DisplayMessage[]>([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [sourceFilter, setSourceFilter] = useState("");
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [historySidebarOpen, setHistorySidebarOpen] = useState(false);
  const [availableModels, setAvailableModels] = useState<ModelInfo[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>("");
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Auto-scroll to bottom when messages change
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // Load conversation history on mount
  const loadHistory = useCallback(async () => {
    try {
      const data = await getChatHistory(0, 50);
      setConversations(data.conversations);
    } catch {
      // Silently fail - history is non-critical
    }
  }, []);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  // Load available models on mount
  useEffect(() => {
    async function loadModels() {
      try {
        const data = await getModels();
        setAvailableModels(data.models);
        const stored = localStorage.getItem(MODEL_STORAGE_KEY);
        const validStored =
          stored && data.models.some((m) => m.id === stored && m.available);
        setSelectedModel(validStored ? stored : data.default_model_id);
      } catch {
        // Models endpoint unavailable — fall back to server default
      }
    }
    loadModels();
  }, []);

  // Load a specific conversation
  async function handleLoadConversation(id: string) {
    try {
      const data = await getConversation(id);
      setConversationId(data.id);
      setMessages(
        data.messages.map((msg) => ({
          id: msg.id,
          role: msg.role,
          content: msg.content,
          sources: (msg.metadata as { sources?: SourceReference[] })?.sources,
          model: (msg.metadata as { model?: string })?.model,
        }))
      );
      setHistorySidebarOpen(false);
    } catch {
      // Silently fail
    }
  }

  // Start a new conversation
  function handleNewConversation() {
    setMessages([]);
    setConversationId(null);
    setInput("");
    setHistorySidebarOpen(false);
  }

  // Send message and consume SSE stream
  async function handleSend() {
    const question = input.trim();
    if (!question || isLoading) return;

    // Add user message
    const userMsg: DisplayMessage = {
      id: `user-${Date.now()}`,
      role: "user",
      content: question,
    };
    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setIsLoading(true);

    // Reset textarea height
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }

    // Add placeholder for assistant response
    const assistantId = `assistant-${Date.now()}`;
    const assistantMsg: DisplayMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      isStreaming: true,
    };
    setMessages((prev) => [...prev, assistantMsg]);

    try {
      const stream = consumeChatStream({
        question,
        source_filter: sourceFilter || null,
        conversation_id: conversationId,
        model_id: selectedModel || null,
      });

      let sources: SourceReference[] = [];

      for await (const event of stream) {
        switch (event.type) {
          case "chunk":
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === assistantId
                  ? { ...msg, content: msg.content + event.content }
                  : msg
              )
            );
            break;

          case "sources":
            sources = event.sources;
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === assistantId ? { ...msg, sources } : msg
              )
            );
            break;

          case "done":
            setConversationId(event.conversation_id);
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === assistantId
                  ? { ...msg, isStreaming: false, model: event.model }
                  : msg
              )
            );
            // Refresh history
            loadHistory();
            break;

          case "error":
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === assistantId
                  ? {
                      ...msg,
                      content: `Error: ${event.message}`,
                      isStreaming: false,
                    }
                  : msg
              )
            );
            break;
        }
      }
    } catch (err) {
      setMessages((prev) =>
        prev.map((msg) =>
          msg.id === assistantId
            ? {
                ...msg,
                content: `Error: ${err instanceof Error ? err.message : "Failed to get response"}`,
                isStreaming: false,
              }
            : msg
        )
      );
    } finally {
      setIsLoading(false);
    }
  }

  // Handle Enter key (Shift+Enter for newline)
  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  }

  // Auto-resize textarea
  function handleInputChange(e: React.ChangeEvent<HTMLTextAreaElement>) {
    setInput(e.target.value);
    const el = e.target;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }

  return (
    <AuthGuard>
      <Layout>
        <div className="flex h-full">
          {/* Conversation History Sidebar (mobile toggle) */}
          {historySidebarOpen && (
            <div
              className="fixed inset-0 z-10 bg-black/50 lg:hidden"
              onClick={() => setHistorySidebarOpen(false)}
            />
          )}

          <aside
            className={`fixed inset-y-0 right-0 z-20 w-72 transform border-l bg-white transition-transform duration-200 lg:static lg:translate-x-0 ${
              historySidebarOpen ? "translate-x-0" : "translate-x-full"
            }`}
          >
            <div className="flex h-full flex-col">
              <div className="flex items-center justify-between border-b px-4 py-3">
                <h2 className="text-sm font-semibold text-gray-900">
                  History
                </h2>
                <button
                  onClick={handleNewConversation}
                  className="rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-blue-700"
                >
                  New Chat
                </button>
              </div>

              <div className="flex-1 overflow-y-auto">
                {conversations.length === 0 ? (
                  <p className="px-4 py-8 text-center text-sm text-gray-400">
                    No conversations yet
                  </p>
                ) : (
                  <ul className="divide-y">
                    {conversations.map((conv) => (
                      <li key={conv.id}>
                        <button
                          onClick={() => handleLoadConversation(conv.id)}
                          className={`w-full px-4 py-3 text-left transition-colors hover:bg-gray-50 ${
                            conversationId === conv.id ? "bg-blue-50" : ""
                          }`}
                        >
                          <p className="truncate text-sm font-medium text-gray-900">
                            {conv.title || "Untitled"}
                          </p>
                          <p className="mt-0.5 text-xs text-gray-400">
                            {conv.message_count} messages
                          </p>
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </div>
          </aside>

          {/* Main Chat Area */}
          <div className="flex flex-1 flex-col">
            {/* Chat Header */}
            <div className="flex items-center justify-between border-b bg-white px-4 py-3">
              <div className="flex items-center gap-3">
                <h1 className="text-lg font-semibold text-gray-900">Chat</h1>
                {/* Source filter */}
                <select
                  value={sourceFilter}
                  onChange={(e) => setSourceFilter(e.target.value)}
                  className="rounded-lg border border-gray-300 bg-white px-3 py-1.5 text-sm text-gray-700 focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
                >
                  {SOURCE_FILTERS.map((filter) => (
                    <option key={filter.value} value={filter.value}>
                      {filter.label}
                    </option>
                  ))}
                </select>

                {/* Model selector */}
                {availableModels.length > 0 && (
                  <select
                    value={selectedModel}
                    onChange={(e) => {
                      setSelectedModel(e.target.value);
                      localStorage.setItem(MODEL_STORAGE_KEY, e.target.value);
                    }}
                    className="rounded-lg border border-gray-300 bg-white px-3 py-1.5 text-sm text-gray-700 focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
                  >
                    {availableModels.map((model) => (
                      <option
                        key={model.id}
                        value={model.id}
                        disabled={!model.available}
                      >
                        {model.display_name}
                        {!model.available ? " (unavailable)" : ""}
                      </option>
                    ))}
                  </select>
                )}
              </div>

              <button
                onClick={() => setHistorySidebarOpen(!historySidebarOpen)}
                className="rounded-lg p-2 text-gray-600 hover:bg-gray-100 lg:hidden"
                title="Toggle history"
              >
                <svg
                  className="h-5 w-5"
                  fill="none"
                  viewBox="0 0 24 24"
                  stroke="currentColor"
                  strokeWidth={1.5}
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    d="M12 6v6h4.5m4.5 0a9 9 0 11-18 0 9 9 0 0118 0z"
                  />
                </svg>
              </button>
            </div>

            {/* Messages */}
            <div className="flex-1 overflow-y-auto px-4 py-6">
              {messages.length === 0 ? (
                <div className="flex h-full flex-col items-center justify-center text-center">
                  <div className="mb-4 flex h-16 w-16 items-center justify-center rounded-2xl bg-blue-100">
                    <svg
                      className="h-8 w-8 text-blue-600"
                      fill="none"
                      viewBox="0 0 24 24"
                      stroke="currentColor"
                      strokeWidth={1.5}
                    >
                      <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z"
                      />
                    </svg>
                  </div>
                  <h2 className="text-xl font-semibold text-gray-900">
                    Ask anything about your knowledge base
                  </h2>
                  <p className="mt-2 max-w-md text-sm text-gray-500">
                    Search across Confluence, Jira, Slack, and GitHub to find
                    answers from your internal documents.
                  </p>
                </div>
              ) : (
                <>
                  {messages.map((msg) => (
                    <ChatMessage
                      key={msg.id}
                      role={msg.role}
                      content={msg.content}
                      sources={msg.sources}
                      isStreaming={msg.isStreaming}
                      model={msg.model}
                    />
                  ))}
                  <div ref={messagesEndRef} />
                </>
              )}
            </div>

            {/* Input Area */}
            <div className="border-t bg-white px-4 py-3">
              <div className="mx-auto flex max-w-3xl items-end gap-3">
                <div className="relative flex-1">
                  <textarea
                    ref={textareaRef}
                    value={input}
                    onChange={handleInputChange}
                    onKeyDown={handleKeyDown}
                    placeholder="Ask a question... (Shift+Enter for new line)"
                    rows={1}
                    disabled={isLoading}
                    className="w-full resize-none rounded-xl border border-gray-300 bg-white px-4 py-3 pr-12 text-sm text-gray-900 placeholder-gray-400 focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500 disabled:opacity-60"
                  />
                </div>
                <button
                  onClick={handleSend}
                  disabled={isLoading || !input.trim()}
                  className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-blue-600 text-white transition-colors hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-gray-300"
                  title="Send message"
                >
                  {isLoading ? (
                    <div className="h-5 w-5 animate-spin rounded-full border-2 border-white border-t-transparent" />
                  ) : (
                    <svg
                      className="h-5 w-5"
                      fill="none"
                      viewBox="0 0 24 24"
                      stroke="currentColor"
                      strokeWidth={2}
                    >
                      <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        d="M6 12L3.269 3.126A59.768 59.768 0 0121.485 12 59.77 59.77 0 013.27 20.876L5.999 12zm0 0h7.5"
                      />
                    </svg>
                  )}
                </button>
              </div>
            </div>
          </div>
        </div>
      </Layout>
    </AuthGuard>
  );
}
