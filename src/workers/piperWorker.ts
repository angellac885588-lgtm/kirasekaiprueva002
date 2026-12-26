/// <reference lib="webworker" />
import type { VoiceId } from '@diffusionstudio/vits-web';

// Ensure browser-expecting ONNX/vits-web helpers work safely inside a DedicatedWorkerGlobalScope
if (typeof (globalThis as { window?: unknown }).window === 'undefined') {
  (globalThis as { window?: unknown }).window = globalThis;
}

type PiperRequest = {
  id: number;
  text: string;
  voiceId: VoiceId;
};

let vitsPromise: Promise<typeof import('@diffusionstudio/vits-web')> | null = null;
let ortConfigured = false;

async function configureOrtSingleThread() {
  if (ortConfigured) return;
  ortConfigured = true;
  try {
    const ort = (await import('onnxruntime-web')) as unknown as {
      env?: { wasm?: Record<string, unknown> };
    };
    const wasm = ort?.env?.wasm;
    if (wasm) {
      wasm.proxy = false;
      wasm.simd = false;
      // vits-web overwrites numThreads = navigator.hardwareConcurrency inside predict().
      // Locking it to 1 prevents WebAssembly pthread crashes/hangs on Android WebView.
      try {
        Object.defineProperty(wasm, 'numThreads', {
          get: () => 1,
          set: () => {},
          configurable: true,
        });
      } catch {
        wasm.numThreads = 1;
      }
    }
  } catch {
    // vits-web will still use its bundled runtime defaults
  }
}

async function getVits() {
  if (!vitsPromise) {
    await configureOrtSingleThread();
    vitsPromise = import('@diffusionstudio/vits-web');
  }
  return vitsPromise;
}

function normalizeSpanishForNaturalTTS(raw: string): string {
  return raw
    .replace(/[*_~`#]/g, '')
    .replace(/…+/g, ', ')
    .replace(/\.{2,}/g, ', ')
    .replace(/\s+[—–-]\s+/g, ', ')
    .replace(/[¡¿]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

self.addEventListener('message', async (event: MessageEvent<PiperRequest>) => {
  const { id, text, voiceId } = event.data;
  try {
    const tts = await getVits();
    const cleaned = normalizeSpanishForNaturalTTS(text);
    if (!cleaned) {
      throw new Error('Texto vacío para voz local.');
    }
    const blob = await tts.predict({ text: cleaned, voiceId });
    const buffer = await blob.arrayBuffer();
    if (buffer.byteLength === 0) {
      throw new Error('La voz local devolvió un audio vacío.');
    }
    self.postMessage(
      { id, ok: true, buffer, type: blob.type || 'audio/wav' },
      { transfer: [buffer] },
    );
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    self.postMessage({ id, ok: false, error: message.slice(0, 240) });
  }
});

