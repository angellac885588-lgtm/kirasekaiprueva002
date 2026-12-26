import { createRoot } from 'react-dom/client';
import { registerSW } from 'virtual:pwa-register';
import App from './App.tsx';
import { ErrorBoundary } from './components/ErrorBoundary.tsx';
import { isStandaloneCapacitorApp } from './lib/runtime.ts';
import './index.css';

// Inside a standalone Capacitor Android APK, assets are already bundled locally.
// Skipping the Workbox Service Worker avoids intercepting/blocking Hugging Face & ONNX downloads.
if (typeof window !== 'undefined' && !isStandaloneCapacitorApp()) {
  registerSW({ immediate: true });
}

createRoot(document.getElementById('root')!).render(
  <ErrorBoundary>
    <App />
  </ErrorBoundary>,
);
