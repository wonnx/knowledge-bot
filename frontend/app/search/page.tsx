"use client";

/**
 * Document search page.
 *
 * Features:
 * - Search input with source filter
 * - Results list with metadata (source, title, content, relevance score)
 * - Links to original documents
 */

import AuthGuard from "@/components/AuthGuard";
import Layout from "@/components/Layout";
import { searchDocuments } from "@/lib/api";
import type { SearchDocument } from "@/types";
import { useState } from "react";

const SOURCE_FILTERS = [
  { value: "", label: "All Sources" },
  { value: "confluence", label: "Confluence" },
  { value: "jira", label: "Jira" },
  { value: "slack", label: "Slack" },
  { value: "github", label: "GitHub" },
];

const SOURCE_COLORS: Record<string, string> = {
  confluence: "bg-blue-100 text-blue-700",
  jira: "bg-green-100 text-green-700",
  slack: "bg-purple-100 text-purple-700",
  github: "bg-gray-100 text-gray-700",
};

export default function SearchPage() {
  const [query, setQuery] = useState("");
  const [sourceFilter, setSourceFilter] = useState("");
  const [results, setResults] = useState<SearchDocument[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(false);
  const [searched, setSearched] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSearch(e: React.FormEvent) {
    e.preventDefault();
    if (!query.trim()) return;

    setLoading(true);
    setError(null);
    setSearched(true);

    try {
      const data = await searchDocuments(query, sourceFilter || undefined, 10);
      setResults(data.documents);
      setTotal(data.total);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Search failed. Please try again."
      );
      setResults([]);
      setTotal(0);
    } finally {
      setLoading(false);
    }
  }

  return (
    <AuthGuard>
      <Layout>
        <div className="mx-auto max-w-4xl px-4 py-8">
          <h1 className="mb-6 text-2xl font-bold text-gray-900">
            Document Search
          </h1>

          {/* Search Form */}
          <form onSubmit={handleSearch} className="mb-8">
            <div className="flex gap-3">
              <div className="relative flex-1">
                <svg
                  className="absolute left-3 top-1/2 h-5 w-5 -translate-y-1/2 text-gray-400"
                  fill="none"
                  viewBox="0 0 24 24"
                  stroke="currentColor"
                  strokeWidth={2}
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z"
                  />
                </svg>
                <input
                  type="text"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Search documents..."
                  className="w-full rounded-lg border border-gray-300 bg-white py-2.5 pl-10 pr-4 text-sm text-gray-900 placeholder-gray-400 focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
                />
              </div>
              <select
                value={sourceFilter}
                onChange={(e) => setSourceFilter(e.target.value)}
                className="rounded-lg border border-gray-300 bg-white px-3 py-2.5 text-sm text-gray-700 focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
              >
                {SOURCE_FILTERS.map((filter) => (
                  <option key={filter.value} value={filter.value}>
                    {filter.label}
                  </option>
                ))}
              </select>
              <button
                type="submit"
                disabled={loading || !query.trim()}
                className="rounded-lg bg-blue-600 px-6 py-2.5 text-sm font-medium text-white transition-colors hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-gray-300"
              >
                {loading ? "Searching..." : "Search"}
              </button>
            </div>
          </form>

          {/* Error */}
          {error && (
            <div className="mb-6 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
              {error}
            </div>
          )}

          {/* Results */}
          {searched && !loading && (
            <div>
              <p className="mb-4 text-sm text-gray-500">
                {total} result{total !== 1 ? "s" : ""} found
              </p>

              {results.length === 0 ? (
                <div className="rounded-lg border border-gray-200 bg-white px-6 py-12 text-center">
                  <svg
                    className="mx-auto h-12 w-12 text-gray-300"
                    fill="none"
                    viewBox="0 0 24 24"
                    stroke="currentColor"
                    strokeWidth={1}
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      d="M9.172 16.172a4 4 0 015.656 0M9 10h.01M15 10h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"
                    />
                  </svg>
                  <p className="mt-4 text-sm text-gray-500">
                    No documents found matching your query.
                  </p>
                </div>
              ) : (
                <div className="space-y-3">
                  {results.map((doc) => {
                    const badgeColor =
                      SOURCE_COLORS[doc.source_type.toLowerCase()] ||
                      "bg-gray-100 text-gray-700";

                    return (
                      <a
                        key={doc.id}
                        href={doc.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="block rounded-lg border border-gray-200 bg-white p-4 shadow-sm transition-colors hover:border-blue-300 hover:bg-blue-50/50"
                      >
                        <div className="flex items-start justify-between gap-3">
                          <div className="min-w-0 flex-1">
                            <h3 className="truncate text-sm font-semibold text-gray-900">
                              {doc.title || "Untitled Document"}
                            </h3>
                            <p className="mt-1 line-clamp-2 text-sm text-gray-600">
                              {doc.content}
                            </p>
                          </div>
                          <div className="flex shrink-0 items-center gap-2">
                            <span
                              className={`rounded-full px-2 py-0.5 text-xs font-medium ${badgeColor}`}
                            >
                              {doc.source_type}
                            </span>
                            <span className="text-xs font-medium text-gray-400">
                              {Math.round(doc.score * 100)}%
                            </span>
                          </div>
                        </div>

                        {/* Metadata row */}
                        <div className="mt-2 flex items-center gap-4 text-xs text-gray-400">
                          {"author" in doc.metadata && doc.metadata.author ? (
                            <span>By {String(doc.metadata.author)}</span>
                          ) : null}
                          {"updated_at" in doc.metadata &&
                          doc.metadata.updated_at ? (
                            <span>
                              Updated{" "}
                              {new Date(
                                String(doc.metadata.updated_at)
                              ).toLocaleDateString()}
                            </span>
                          ) : null}
                          {doc.url ? (
                            <span className="truncate">{doc.url}</span>
                          ) : null}
                        </div>
                      </a>
                    );
                  })}
                </div>
              )}
            </div>
          )}

          {/* Initial state */}
          {!searched && (
            <div className="rounded-lg border border-gray-200 bg-white px-6 py-16 text-center">
              <svg
                className="mx-auto h-16 w-16 text-gray-300"
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
                strokeWidth={1}
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z"
                />
              </svg>
              <h2 className="mt-4 text-lg font-semibold text-gray-900">
                Search your knowledge base
              </h2>
              <p className="mt-2 text-sm text-gray-500">
                Find documents across Confluence, Jira, Slack, and GitHub.
              </p>
            </div>
          )}
        </div>
      </Layout>
    </AuthGuard>
  );
}
