"use client";

/**
 * SourceCard component displays a source reference card with a link.
 *
 * Shows the document title, source type badge, relevance score,
 * and a clickable link to the original document.
 */

import type { SourceReference } from "@/types";

interface SourceCardProps {
  source: SourceReference;
}

const SOURCE_COLORS: Record<string, string> = {
  confluence: "bg-blue-100 text-blue-700",
  jira: "bg-green-100 text-green-700",
  slack: "bg-purple-100 text-purple-700",
  github: "bg-gray-100 text-gray-700",
};

export default function SourceCard({ source }: SourceCardProps) {
  const badgeColor =
    SOURCE_COLORS[source.source_type.toLowerCase()] ||
    "bg-gray-100 text-gray-700";

  return (
    <a
      href={source.url}
      target="_blank"
      rel="noopener noreferrer"
      className="flex items-center gap-2 rounded-lg border border-gray-200 bg-white px-3 py-2 text-sm transition-colors hover:border-blue-300 hover:bg-blue-50"
    >
      <svg
        className="h-4 w-4 shrink-0 text-gray-400"
        fill="none"
        viewBox="0 0 24 24"
        stroke="currentColor"
        strokeWidth={1.5}
      >
        <path
          strokeLinecap="round"
          strokeLinejoin="round"
          d="M13.19 8.688a4.5 4.5 0 011.242 7.244l-4.5 4.5a4.5 4.5 0 01-6.364-6.364l1.757-1.757m13.35-.622l1.757-1.757a4.5 4.5 0 00-6.364-6.364l-4.5 4.5a4.5 4.5 0 001.242 7.244"
        />
      </svg>
      <span className="min-w-0 flex-1 truncate font-medium text-gray-700">
        {source.title}
      </span>
      <span
        className={`shrink-0 rounded-full px-2 py-0.5 text-xs font-medium ${badgeColor}`}
      >
        {source.source_type}
      </span>
      <span className="shrink-0 text-xs text-gray-400">
        {Math.round(source.relevance_score * 100)}%
      </span>
    </a>
  );
}
