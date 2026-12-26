/**
 * Runtime detection helpers for standalone Android APK (Capacitor WebView)
 * where there is no Express `/api/*` backend server running on localhost.
 */
export function isStandaloneCapacitorApp(): boolean {
  if (typeof window === 'undefined') return false;
  const win = window as unknown as {
    Capacitor?: {
      isNativePlatform?: () => boolean;
      getPlatform?: () => string;
    };
  };
  if (typeof win.Capacitor?.isNativePlatform === 'function') {
    try {
      if (win.Capacitor.isNativePlatform()) return true;
    } catch {
      // continue to heuristic check
    }
  }
  const proto = window.location?.protocol || '';
  if (proto === 'capacitor:' || proto === 'ionic:' || proto === 'file:') {
    return true;
  }
  // Capacitor serves Android assets from https://localhost (no port) in production builds
  if (
    window.location?.hostname === 'localhost' &&
    !window.location?.port &&
    typeof import.meta !== 'undefined' &&
    import.meta.env?.PROD
  ) {
    return true;
  }
  return false;
}

export function isEmbeddedIframe(): boolean {
  if (typeof window === 'undefined') return false;
  try {
    return window.self !== window.top;
  } catch {
    return true;
  }
}
