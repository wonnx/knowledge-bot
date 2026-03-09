"use client";

/**
 * Admin dashboard page.
 *
 * Features:
 * - Basic stats cards (users, conversations, documents, sources)
 * - Data source list with status (enabled/disabled, last synced)
 * - Sync trigger button per source
 * - Sync history table
 */

import AuthGuard from "@/components/AuthGuard";
import Layout from "@/components/Layout";
import { getSources, getStats, getSyncLogs, triggerSync } from "@/lib/api";
import { getUserRole } from "@/lib/auth";
import type { Source, Stats, SyncLog } from "@/types";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";

export default function AdminPage() {
  const router = useRouter();
  const [stats, setStats] = useState<Stats | null>(null);
  const [sources, setSources] = useState<Source[]>([]);
  const [syncLogs, setSyncLogs] = useState<SyncLog[]>([]);
  const [loading, setLoading] = useState(true);
  const [syncingIds, setSyncingIds] = useState<Set<string>>(new Set());
  const [error, setError] = useState<string | null>(null);

  // Redirect non-admin users
  useEffect(() => {
    if (getUserRole() !== "admin") {
      router.replace("/chat");
    }
  }, [router]);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);

    try {
      const [statsData, sourcesData, logsData] = await Promise.all([
        getStats(),
        getSources(),
        getSyncLogs(0, 20),
      ]);
      setStats(statsData);
      setSources(sourcesData);
      setSyncLogs(logsData.sync_logs);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Failed to load admin data. Please try again."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  // Poll sync logs until no "running" logs remain for the given source
  const pollRef = useRef<Record<string, ReturnType<typeof setInterval>>>({});

  // Cleanup intervals on unmount
  useEffect(() => {
    return () => {
      Object.values(pollRef.current).forEach(clearInterval);
    };
  }, []);

  async function handleSync(sourceId: string) {
    setSyncingIds((prev) => new Set(prev).add(sourceId));

    try {
      await triggerSync(sourceId);
      // Refresh logs immediately
      const logsData = await getSyncLogs(0, 20);
      setSyncLogs(logsData.sync_logs);

      // Start polling every 3s until this source has no "running" logs
      if (pollRef.current[sourceId]) clearInterval(pollRef.current[sourceId]);
      pollRef.current[sourceId] = setInterval(async () => {
        try {
          const [logsRes, sourcesRes] = await Promise.all([
            getSyncLogs(0, 20),
            getSources(),
          ]);
          setSyncLogs(logsRes.sync_logs);
          setSources(sourcesRes);

          const stillRunning = logsRes.sync_logs.some(
            (log) => log.source_id === sourceId && log.status === "running"
          );
          if (!stillRunning) {
            clearInterval(pollRef.current[sourceId]);
            delete pollRef.current[sourceId];
            setSyncingIds((prev) => {
              const next = new Set(prev);
              next.delete(sourceId);
              return next;
            });
            // Refresh stats too
            try {
              const statsData = await getStats();
              setStats(statsData);
            } catch {
              // non-critical
            }
          }
        } catch {
          // Polling failure — stop polling
          clearInterval(pollRef.current[sourceId]);
          delete pollRef.current[sourceId];
          setSyncingIds((prev) => {
            const next = new Set(prev);
            next.delete(sourceId);
            return next;
          });
        }
      }, 3000);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Sync trigger failed."
      );
      setSyncingIds((prev) => {
        const next = new Set(prev);
        next.delete(sourceId);
        return next;
      });
    }
  }

  function formatDate(dateStr: string | null): string {
    if (!dateStr) return "Never";
    return new Date(dateStr).toLocaleString();
  }

  const STATUS_COLORS: Record<string, string> = {
    running: "bg-yellow-100 text-yellow-700",
    completed: "bg-green-100 text-green-700",
    failed: "bg-red-100 text-red-700",
  };

  return (
    <AuthGuard>
      <Layout>
        <div className="mx-auto max-w-6xl px-4 py-8">
          <h1 className="mb-6 text-2xl font-bold text-gray-900">
            Admin Dashboard
          </h1>

          {/* Error */}
          {error && (
            <div className="mb-6 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
              {error}
              <button
                onClick={loadData}
                className="ml-2 font-medium underline"
              >
                Retry
              </button>
            </div>
          )}

          {loading ? (
            <div className="flex items-center justify-center py-16">
              <div className="h-8 w-8 animate-spin rounded-full border-4 border-blue-600 border-t-transparent" />
            </div>
          ) : (
            <>
              {/* Stats Cards */}
              {stats && (
                <div className="mb-8 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
                  <StatsCard
                    label="Total Users"
                    value={stats.total_users}
                    icon="M12 4.354a4 4 0 110 5.292M15 21H3v-1a6 6 0 0112 0v1zm0 0h6v-1a6 6 0 00-9-5.197M13 7a4 4 0 11-8 0 4 4 0 018 0z"
                  />
                  <StatsCard
                    label="Conversations"
                    value={stats.total_conversations}
                    icon="M8 12h.01M12 12h.01M16 12h.01M21 12c0 4.418-4.03 8-9 8a9.863 9.863 0 01-4.255-.949L3 20l1.395-3.72C3.512 15.042 3 13.574 3 12c0-4.418 4.03-8 9-8s9 3.582 9 8z"
                  />
                  <StatsCard
                    label="Messages"
                    value={stats.total_messages}
                    icon="M3 8l7.89 5.26a2 2 0 002.22 0L21 8M5 19h14a2 2 0 002-2V7a2 2 0 00-2-2H5a2 2 0 00-2 2v10a2 2 0 002 2z"
                  />
                  <StatsCard
                    label="Sources"
                    value={stats.total_sources}
                    icon="M4 7v10c0 2.21 3.582 4 8 4s8-1.79 8-4V7M4 7c0 2.21 3.582 4 8 4s8-1.79 8-4M4 7c0-2.21 3.582-4 8-4s8 1.79 8 4"
                  />
                  <StatsCard
                    label="Sync Logs"
                    value={stats.total_sync_logs}
                    icon="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15"
                  />
                </div>
              )}

              {/* Data Sources */}
              <section className="mb-8">
                <h2 className="mb-4 text-lg font-semibold text-gray-900">
                  Data Sources
                </h2>
                {sources.length === 0 ? (
                  <div className="rounded-lg border border-gray-200 bg-white px-6 py-8 text-center text-sm text-gray-500">
                    No data sources configured yet.
                  </div>
                ) : (
                  <div className="overflow-hidden rounded-lg border border-gray-200 bg-white">
                    <table className="min-w-full divide-y divide-gray-200">
                      <thead className="bg-gray-50">
                        <tr>
                          <th className="px-4 py-3 text-left text-xs font-medium uppercase text-gray-500">
                            Name
                          </th>
                          <th className="px-4 py-3 text-left text-xs font-medium uppercase text-gray-500">
                            Type
                          </th>
                          <th className="px-4 py-3 text-left text-xs font-medium uppercase text-gray-500">
                            Status
                          </th>
                          <th className="px-4 py-3 text-left text-xs font-medium uppercase text-gray-500">
                            Last Synced
                          </th>
                          <th className="px-4 py-3 text-right text-xs font-medium uppercase text-gray-500">
                            Actions
                          </th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-gray-200">
                        {sources.map((source) => (
                          <tr key={source.id} className="hover:bg-gray-50">
                            <td className="px-4 py-3 text-sm font-medium text-gray-900">
                              {source.name}
                            </td>
                            <td className="px-4 py-3 text-sm text-gray-600">
                              {source.source_type}
                            </td>
                            <td className="px-4 py-3">
                              <span
                                className={`inline-flex rounded-full px-2 py-0.5 text-xs font-medium ${
                                  source.enabled
                                    ? "bg-green-100 text-green-700"
                                    : "bg-gray-100 text-gray-500"
                                }`}
                              >
                                {source.enabled ? "Enabled" : "Disabled"}
                              </span>
                            </td>
                            <td className="px-4 py-3 text-sm text-gray-500">
                              {formatDate(source.last_synced_at)}
                            </td>
                            <td className="px-4 py-3 text-right">
                              <button
                                onClick={() => handleSync(source.id)}
                                disabled={
                                  syncingIds.has(source.id) || !source.enabled
                                }
                                className="rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-medium text-white transition-colors hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-gray-300"
                              >
                                {syncingIds.has(source.id)
                                  ? "Syncing..."
                                  : "Sync Now"}
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </section>

              {/* Sync History */}
              <section>
                <h2 className="mb-4 text-lg font-semibold text-gray-900">
                  Sync History
                </h2>
                {syncLogs.length === 0 ? (
                  <div className="rounded-lg border border-gray-200 bg-white px-6 py-8 text-center text-sm text-gray-500">
                    No sync logs available.
                  </div>
                ) : (
                  <div className="overflow-hidden rounded-lg border border-gray-200 bg-white">
                    <table className="min-w-full divide-y divide-gray-200">
                      <thead className="bg-gray-50">
                        <tr>
                          <th className="px-4 py-3 text-left text-xs font-medium uppercase text-gray-500">
                            Source
                          </th>
                          <th className="px-4 py-3 text-left text-xs font-medium uppercase text-gray-500">
                            Status
                          </th>
                          <th className="px-4 py-3 text-left text-xs font-medium uppercase text-gray-500">
                            Documents
                          </th>
                          <th className="px-4 py-3 text-left text-xs font-medium uppercase text-gray-500">
                            Started
                          </th>
                          <th className="px-4 py-3 text-left text-xs font-medium uppercase text-gray-500">
                            Finished
                          </th>
                          <th className="px-4 py-3 text-left text-xs font-medium uppercase text-gray-500">
                            Error
                          </th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-gray-200">
                        {syncLogs.map((log) => (
                          <tr key={log.id} className="hover:bg-gray-50">
                            <td className="px-4 py-3 text-sm font-medium text-gray-900">
                              {log.source_name}
                            </td>
                            <td className="px-4 py-3">
                              <span
                                className={`inline-flex rounded-full px-2 py-0.5 text-xs font-medium ${
                                  STATUS_COLORS[log.status] ||
                                  "bg-gray-100 text-gray-600"
                                }`}
                              >
                                {log.status}
                              </span>
                            </td>
                            <td className="px-4 py-3 text-sm text-gray-600">
                              {log.documents_count}
                            </td>
                            <td className="px-4 py-3 text-sm text-gray-500">
                              {formatDate(log.started_at)}
                            </td>
                            <td className="px-4 py-3 text-sm text-gray-500">
                              {formatDate(log.finished_at)}
                            </td>
                            <td className="max-w-xs truncate px-4 py-3 text-sm text-red-600">
                              {log.error || "-"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </section>
            </>
          )}
        </div>
      </Layout>
    </AuthGuard>
  );
}

// =============================================================================
// Stats Card Sub-component
// =============================================================================

interface StatsCardProps {
  label: string;
  value: number;
  icon: string;
}

function StatsCard({ label, value, icon }: StatsCardProps) {
  return (
    <div className="rounded-lg border border-gray-200 bg-white p-4 shadow-sm">
      <div className="flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-blue-50">
          <svg
            className="h-5 w-5 text-blue-600"
            fill="none"
            viewBox="0 0 24 24"
            stroke="currentColor"
            strokeWidth={1.5}
          >
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              d={icon}
            />
          </svg>
        </div>
        <div>
          <p className="text-2xl font-bold text-gray-900">
            {value.toLocaleString()}
          </p>
          <p className="text-xs text-gray-500">{label}</p>
        </div>
      </div>
    </div>
  );
}
