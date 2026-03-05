"use client";

/**
 * Login page with real Google OAuth Sign-In.
 *
 * Uses @react-oauth/google to render the Google Sign-In button
 * and obtain a real id_token for backend authentication.
 */

import { loginWithGoogle } from "@/lib/api";
import { isAuthenticated } from "@/lib/auth";
import { GoogleLogin, GoogleOAuthProvider } from "@react-oauth/google";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

const GOOGLE_CLIENT_ID = process.env.NEXT_PUBLIC_GOOGLE_CLIENT_ID || "";

function LoginContent() {
  const router = useRouter();
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (isAuthenticated()) {
      router.replace("/chat");
    }
  }, [router]);

  return (
    <div className="flex min-h-screen items-center justify-center bg-gray-50">
      <div className="w-full max-w-md rounded-2xl bg-white p-8 shadow-lg">
        {/* Logo / Title */}
        <div className="mb-8 text-center">
          <div className="mx-auto mb-4 flex h-14 w-14 items-center justify-center rounded-xl bg-blue-600">
            <svg
              className="h-8 w-8 text-white"
              fill="none"
              viewBox="0 0 24 24"
              stroke="currentColor"
              strokeWidth={2}
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z"
              />
            </svg>
          </div>
          <h1 className="text-2xl font-bold text-gray-900">Knowledge Bot</h1>
          <p className="mt-2 text-sm text-gray-500">
            Sign in with your company account to get started
          </p>
        </div>

        {/* Error message */}
        {error && (
          <div className="mb-4 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
            {error}
          </div>
        )}

        {/* Google Sign-In Button */}
        {GOOGLE_CLIENT_ID ? (
          <div className="flex justify-center">
            <GoogleLogin
              onSuccess={async (credentialResponse) => {
                setError(null);
                const idToken = credentialResponse.credential;
                if (!idToken) {
                  setError("No credential received from Google.");
                  return;
                }
                try {
                  await loginWithGoogle(idToken);
                  router.push("/chat");
                } catch (err) {
                  setError(
                    err instanceof Error
                      ? err.message
                      : "Login failed. Please try again."
                  );
                }
              }}
              onError={() => {
                setError("Google Sign-In failed. Please try again.");
              }}
              size="large"
              width="400"
              text="signin_with"
              shape="rectangular"
            />
          </div>
        ) : (
          <div className="rounded-lg border border-yellow-200 bg-yellow-50 px-4 py-3 text-center text-sm text-yellow-700">
            Google Client ID is not configured. Set
            NEXT_PUBLIC_GOOGLE_CLIENT_ID in your environment.
          </div>
        )}

        <p className="mt-6 text-center text-xs text-gray-400">
          By signing in, you agree to the company&apos;s internal usage
          policies.
        </p>
      </div>
    </div>
  );
}

export default function LoginPage() {
  if (!GOOGLE_CLIENT_ID) {
    return <LoginContent />;
  }

  return (
    <GoogleOAuthProvider clientId={GOOGLE_CLIENT_ID}>
      <LoginContent />
    </GoogleOAuthProvider>
  );
}
