/**
 * TypeScript interfaces matching backend Pydantic schemas.
 *
 * These types mirror the backend API response models defined in
 * backend/app/api/schemas.py for type-safe frontend-backend communication.
 */

// =============================================================================
// Auth Types
// =============================================================================

export interface GoogleLoginRequest {
  id_token: string;
}

export interface TokenResponse {
  access_token: string;
  refresh_token: string;
  token_type: string;
}

export interface RefreshRequest {
  refresh_token: string;
}

// =============================================================================
// Chat Types
// =============================================================================

export interface ChatRequest {
  question: string;
  source_filter?: string | null;
  conversation_id?: string | null;
  model_id?: string | null;
}

export interface SourceReference {
  title: string;
  url: string;
  source_type: string;
  relevance_score: number;
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  metadata?: Record<string, unknown> | null;
  created_at: string;
}

export interface ChatResponse {
  conversation_id: string;
  message: Message;
  sources: SourceReference[];
}

export interface ConversationSummary {
  id: string;
  title: string | null;
  created_at: string;
  updated_at: string;
  message_count: number;
}

export interface ConversationListResponse {
  conversations: ConversationSummary[];
  total: number;
}

export interface ConversationDetail {
  id: string;
  title: string | null;
  created_at: string;
  updated_at: string;
  messages: Message[];
}

// =============================================================================
// SSE Event Types
// =============================================================================

export interface SSEChunkEvent {
  type: "chunk";
  content: string;
}

export interface SSESourcesEvent {
  type: "sources";
  sources: SourceReference[];
}

export interface SSEDoneEvent {
  type: "done";
  conversation_id: string;
  message_id: string;
  model?: string;
}

export interface SSEErrorEvent {
  type: "error";
  message: string;
}

export type SSEEvent =
  | SSEChunkEvent
  | SSESourcesEvent
  | SSEDoneEvent
  | SSEErrorEvent;

// =============================================================================
// Search Types
// =============================================================================

export interface SearchDocument {
  id: string;
  score: number;
  title: string;
  content: string;
  source_type: string;
  url: string;
  metadata: Record<string, unknown>;
}

export interface SearchResponse {
  query: string;
  documents: SearchDocument[];
  total: number;
}

// =============================================================================
// Source Types
// =============================================================================

export interface Source {
  id: string;
  name: string;
  source_type: string;
  config: Record<string, unknown>;
  enabled: boolean;
  last_synced_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface SourceCreate {
  name: string;
  source_type: string;
  config?: Record<string, unknown>;
  enabled?: boolean;
}

export interface SourceUpdate {
  name?: string;
  config?: Record<string, unknown>;
  enabled?: boolean;
}

export interface SyncTriggerResponse {
  message: string;
  source_id: string;
  sync_log_id: string;
}

// =============================================================================
// Admin Types
// =============================================================================

export interface SyncLog {
  id: string;
  source_id: string;
  source_name: string;
  status: "running" | "completed" | "failed";
  started_at: string;
  finished_at: string | null;
  documents_count: number;
  error: string | null;
  created_at: string;
}

export interface SyncLogListResponse {
  sync_logs: SyncLog[];
  total: number;
}

// =============================================================================
// Model Types
// =============================================================================

export interface ModelInfo {
  id: string;
  provider: string;
  display_name: string;
  available: boolean;
}

export interface ModelsResponse {
  models: ModelInfo[];
  default_model_id: string;
}

export interface Stats {
  total_users: number;
  total_conversations: number;
  total_messages: number;
  total_sources: number;
  total_sync_logs: number;
}
