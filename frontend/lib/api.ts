/**
 * API client with JWT token management and SSE stream consumer.
 *
 * Provides fetchWithAuth() that automatically attaches Bearer tokens,
 * handles 401 responses with automatic token refresh, and
 * consumeChatStream() for reading SSE events from the chat endpoint.
 */

import type {
  ChatRequest,
  ConversationDetail,
  ConversationListResponse,
  ModelsResponse,
  SearchResponse,
  Source,
  SSEEvent,
  Stats,
  SyncLogListResponse,
  SyncTriggerResponse,
  TokenResponse,
} from "@/types";
import {
  clearTokens,
  getAccessToken,
  getRefreshToken,
  setTokens,
} from "./auth";

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

/**
 * Flag to prevent concurrent token refresh attempts.
 */
let isRefreshing = false;

/**
 * Attempt to refresh the access token using the stored refresh token.
 * Returns the new access token or null if refresh fails.
 */
async function refreshAccessToken(): Promise<string | null> {
  const refreshToken = getRefreshToken();
  if (!refreshToken) return null;

  try {
    const response = await fetch(`${API_BASE_URL}/api/auth/refresh`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ refresh_token: refreshToken }),
    });

    if (!response.ok) {
      clearTokens();
      return null;
    }

    const data: TokenResponse = await response.json();
    setTokens(data.access_token, data.refresh_token);
    return data.access_token;
  } catch {
    clearTokens();
    return null;
  }
}

/**
 * Fetch wrapper that automatically adds Bearer token and handles 401
 * responses by refreshing the token and retrying the request once.
 */
export async function fetchWithAuth(
  path: string,
  options: RequestInit = {}
): Promise<Response> {
  const accessToken = getAccessToken();

  const headers: Record<string, string> = {
    ...(options.headers as Record<string, string>),
  };

  if (accessToken) {
    headers["Authorization"] = `Bearer ${accessToken}`;
  }

  if (
    options.body &&
    typeof options.body === "string" &&
    !headers["Content-Type"]
  ) {
    headers["Content-Type"] = "application/json";
  }

  const url = path.startsWith("http") ? path : `${API_BASE_URL}${path}`;

  let response = await fetch(url, { ...options, headers });

  // If 401 and we have a refresh token, try refreshing
  if (response.status === 401 && !isRefreshing) {
    isRefreshing = true;
    const newToken = await refreshAccessToken();
    isRefreshing = false;

    if (newToken) {
      headers["Authorization"] = `Bearer ${newToken}`;
      response = await fetch(url, { ...options, headers });
    }
  }

  return response;
}

// =============================================================================
// SSE Stream Consumer
// =============================================================================

/**
 * Consume SSE events from the chat streaming endpoint.
 *
 * Sends a POST request to /api/chat and yields parsed SSE events
 * as they arrive. Handles the three event types: chunk, sources, done.
 */
export async function* consumeChatStream(
  request: ChatRequest
): AsyncGenerator<SSEEvent> {
  const accessToken = getAccessToken();
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  };

  if (accessToken) {
    headers["Authorization"] = `Bearer ${accessToken}`;
  }

  const response = await fetch(`${API_BASE_URL}/api/chat`, {
    method: "POST",
    headers,
    body: JSON.stringify(request),
  });

  if (!response.ok) {
    const errorText = await response.text();
    yield {
      type: "error" as const,
      message: `API error ${response.status}: ${errorText}`,
    };
    return;
  }

  const reader = response.body?.getReader();
  if (!reader) {
    yield { type: "error" as const, message: "No response body" };
    return;
  }

  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      // Process complete SSE messages (separated by double newlines)
      const lines = buffer.split("\n\n");
      // Keep the last potentially incomplete chunk in the buffer
      buffer = lines.pop() || "";

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith("data: ")) continue;

        const jsonStr = trimmed.slice(6);
        try {
          const event: SSEEvent = JSON.parse(jsonStr);
          yield event;
        } catch {
          // Skip malformed JSON
        }
      }
    }

    // Process any remaining data in buffer
    if (buffer.trim().startsWith("data: ")) {
      const jsonStr = buffer.trim().slice(6);
      try {
        const event: SSEEvent = JSON.parse(jsonStr);
        yield event;
      } catch {
        // Skip malformed JSON
      }
    }
  } finally {
    reader.releaseLock();
  }
}

// =============================================================================
// Auth API
// =============================================================================

/**
 * Login with Google OAuth ID token.
 */
export async function loginWithGoogle(
  idToken: string
): Promise<TokenResponse> {
  const response = await fetch(`${API_BASE_URL}/api/auth/google`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id_token: idToken }),
  });

  if (!response.ok) {
    throw new Error(`Login failed: ${response.status}`);
  }

  const data: TokenResponse = await response.json();
  setTokens(data.access_token, data.refresh_token);
  return data;
}

// =============================================================================
// Models API
// =============================================================================

/**
 * Fetch available LLM models from the server.
 */
export async function getModels(): Promise<ModelsResponse> {
  const response = await fetch(`${API_BASE_URL}/api/models`);
  if (!response.ok)
    throw new Error(`Failed to fetch models: ${response.status}`);
  return response.json();
}

// =============================================================================
// Chat API
// =============================================================================

/**
 * Fetch conversation history list.
 */
export async function getChatHistory(
  skip = 0,
  limit = 20
): Promise<ConversationListResponse> {
  const response = await fetchWithAuth(
    `/api/chat/history?skip=${skip}&limit=${limit}`
  );
  if (!response.ok) throw new Error(`Failed to fetch history: ${response.status}`);
  return response.json();
}

/**
 * Fetch a single conversation with all messages.
 */
export async function getConversation(
  id: string
): Promise<ConversationDetail> {
  const response = await fetchWithAuth(`/api/chat/history/${id}`);
  if (!response.ok) throw new Error(`Failed to fetch conversation: ${response.status}`);
  return response.json();
}

/**
 * Delete a conversation and all its messages.
 */
export async function deleteConversation(id: string): Promise<void> {
  const response = await fetchWithAuth(`/api/chat/history/${id}`, {
    method: "DELETE",
  });
  if (!response.ok)
    throw new Error(`Failed to delete conversation: ${response.status}`);
}

// =============================================================================
// Search API
// =============================================================================

/**
 * Search documents by query with optional source filter.
 */
export async function searchDocuments(
  query: string,
  source?: string,
  limit = 5
): Promise<SearchResponse> {
  const params = new URLSearchParams({ q: query, limit: String(limit) });
  if (source) params.set("source", source);

  const response = await fetchWithAuth(`/api/search?${params.toString()}`);
  if (!response.ok) throw new Error(`Search failed: ${response.status}`);
  return response.json();
}

// =============================================================================
// Sources API
// =============================================================================

/**
 * Fetch all data sources.
 */
export async function getSources(): Promise<Source[]> {
  const response = await fetchWithAuth("/api/sources");
  if (!response.ok) throw new Error(`Failed to fetch sources: ${response.status}`);
  return response.json();
}

/**
 * Trigger sync for a data source.
 */
export async function triggerSync(
  sourceId: string
): Promise<SyncTriggerResponse> {
  const response = await fetchWithAuth(`/api/sources/${sourceId}/sync`, {
    method: "POST",
  });
  if (!response.ok) throw new Error(`Sync trigger failed: ${response.status}`);
  return response.json();
}

// =============================================================================
// Admin API
// =============================================================================

/**
 * Fetch sync logs with optional source filter.
 */
export async function getSyncLogs(
  skip = 0,
  limit = 20,
  sourceId?: string
): Promise<SyncLogListResponse> {
  const params = new URLSearchParams({
    skip: String(skip),
    limit: String(limit),
  });
  if (sourceId) params.set("source_id", sourceId);

  const response = await fetchWithAuth(
    `/api/admin/sync-logs?${params.toString()}`
  );
  if (!response.ok) throw new Error(`Failed to fetch sync logs: ${response.status}`);
  return response.json();
}

/**
 * Fetch system statistics.
 */
export async function getStats(): Promise<Stats> {
  const response = await fetchWithAuth("/api/admin/stats");
  if (!response.ok) throw new Error(`Failed to fetch stats: ${response.status}`);
  return response.json();
}
