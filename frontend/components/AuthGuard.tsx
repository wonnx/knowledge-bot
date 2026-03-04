"use client";

/**
 * AuthGuard component that redirects unauthenticated users to the login page.
 *
 * Wraps protected pages and checks for a stored access token.
 * Shows a loading state on the initial render before hydration,
 * then either redirects or renders children.
 */

import { getAccessToken } from "@/lib/auth";
import { useRouter } from "next/navigation";
import { useEffect, useSyncExternalStore } from "react";

interface AuthGuardProps {
  children: React.ReactNode;
}

function subscribeToStorage(callback: () => void): () => void {
  window.addEventListener("storage", callback);
  return () => window.removeEventListener("storage", callback);
}

function getSnapshot(): boolean {
  return getAccessToken() !== null;
}

function getServerSnapshot(): boolean {
  // On the server, we cannot check localStorage; assume not authenticated
  return false;
}

export default function AuthGuard({ children }: AuthGuardProps) {
  const router = useRouter();
  const authenticated = useSyncExternalStore(
    subscribeToStorage,
    getSnapshot,
    getServerSnapshot
  );

  useEffect(() => {
    if (!authenticated) {
      router.replace("/login");
    }
  }, [authenticated, router]);

  if (!authenticated) {
    return (
      <div className="flex h-screen items-center justify-center">
        <div className="h-8 w-8 animate-spin rounded-full border-4 border-blue-600 border-t-transparent" />
      </div>
    );
  }

  return <>{children}</>;
}
