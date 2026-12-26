import type { VoiceId } from '@diffusionstudio/vits-web';
import type { StoredAnimationMeta } from './animationStore';
import { COMPANIONS } from './companions';
import type { ChatMessage, CompanionId, CompanionMood, MemoryCategory, MemoryItem } from './types';
import type {
  FaceExpressionName,
  SkeletonActionName,
  VRMModelProfile,
} from '../three/loadVRMAvatar';
import {
  clearCachedModels,
  hasCompleteCachedLLM,
  hasCompleteCachedSTT,
  requestPersistentModelStorage,
  type Qwen3Dtype,
} from './modelCache';

export type LocalVoiceOptionId =
  | 'es_MX-claude-high'
  | 'es_ES-mls_9972-low'
  | 'es_ES-sharvard-medium';

export interface LocalVoiceOption {
  id: LocalVoiceOptionId;
  label: string;
  region: string;
  sizeLabel: string;
  description: string;
}

export const LOCAL_VOICE_OPTIONS: LocalVoiceOption[] = [
  {
    id: 'es_MX-claude-high',
    label: 'Claude (Español MX)',
    region: 'Alta calidad',
    sizeLabel: '~63 MB',
    description: 'Voz femenina clara y cálida; con tono juvenil suena muy cercana al estilo anime.',
  },
  {
    id: 'es_ES-mls_9972-low',
    label: 'MLS Femenina (Español ES)',
    region: 'Ligera',
    sizeLabel: '~28 MB',
    description: 'Descarga más rápida y menor consumo en teléfonos con poca memoria.',
  },
  {
    id: 'es_ES-sharvard-medium',
    label: 'Sharvard (Español ES)',
    region: 'Media',
    sizeLabel: '~60 MB',
    description: 'Buena claridad y ritmo natural para respuestas cotidianas.',
  },
];

export const LOCAL_LLM_MODEL_ID = 'onnx-community/Qwen3-0.6B-ONNX';
export const LOCAL_LLM_LABEL = 'Qwen3 0.6B';
const LEGACY_LLM_CACHE_KEYS = [
  'Qwen3-0.6B-ONNX',
  'Qwen2.5-1.5B-Instruct',
  'Qwen2.5-0.5B-Instruct',
];

const LOCAL_PREFS_KEY = 'kirasekai_local_ai_prefs_v1';

export interface LocalAIPrefs {
  voiceId: LocalVoiceOptionId;
  /** 0.96–1.18 playback pitch/formant lift. 1.09 gives a sweeter, younger anime feel. */
  voicePitch: number;
  /** 0–1 gentle high-frequency softness/warmth shaping. */
  voiceSoftness: number;
  llmCachedHint: boolean;
  llmCachedDtype?: Qwen3Dtype | null;
  sttCachedHint: boolean;
}

const DEFAULT_PREFS: LocalAIPrefs = {
  voiceId: 'es_MX-claude-high',
  voicePitch: 1.0,
  voiceSoftness: 0.45,
  llmCachedHint: false,
  llmCachedDtype: null,
  sttCachedHint: false,
};

export function loadLocalAIPrefs(): LocalAIPrefs {
  try {
    const raw = window.localStorage.getItem(LOCAL_PREFS_KEY);
    if (!raw) return DEFAULT_PREFS;
    const parsed = JSON.parse(raw) as Partial<LocalAIPrefs>;
    const validVoice = LOCAL_VOICE_OPTIONS.some((v) => v.id === parsed.voiceId)
      ? (parsed.voiceId as LocalVoiceOptionId)
      : DEFAULT_PREFS.voiceId;
    const voicePitch =
      typeof parsed.voicePitch === 'number' && Number.isFinite(parsed.voicePitch)
        ? Math.min(1.14, Math.max(0.94, parsed.voicePitch))
        : DEFAULT_PREFS.voicePitch;
    const voiceSoftness =
      typeof parsed.voiceSoftness === 'number' && Number.isFinite(parsed.voiceSoftness)
        ? Math.min(1, Math.max(0, parsed.voiceSoftness))
        : DEFAULT_PREFS.voiceSoftness;
    const validDtype =
      parsed.llmCachedDtype === 'q4f16' ||
      parsed.llmCachedDtype === 'q8' ||
      parsed.llmCachedDtype === 'uint8' ||
      parsed.llmCachedDtype === 'q4'
        ? parsed.llmCachedDtype
        : null;
    return {
      voiceId: validVoice,
      voicePitch,
      voiceSoftness,
      llmCachedHint: Boolean(parsed.llmCachedHint),
      llmCachedDtype: validDtype,
      sttCachedHint: Boolean(parsed.sttCachedHint),
    };
  } catch {
    return DEFAULT_PREFS;
  }
}

export function saveLocalAIPrefs(prefs: LocalAIPrefs): void {
  try {
    window.localStorage.setItem(LOCAL_PREFS_KEY, JSON.stringify(prefs));
  } catch {
    // ignore storage quota errors
  }
}

export interface ProgressState {
  percent: number;
  label: string;
}

// ---------- BACKGROUND WEB WORKER CLIENT (Prevents UI freeze on Android!) ----------

interface PendingCall {
  resolve: (value: Record<string, unknown>) => void;
  reject: (err: Error) => void;
  onProgress?: (p: ProgressState) => void;
  onToken?: (text: string) => void;
}

let workerInstance: Worker | null = null;
let nextCallId = 1;
const pendingCalls = new Map<number, PendingCall>();

let llmLoadedFlag = false;
let llmDeviceUsed: 'webgpu' | 'wasm' | null = null;
let llmLoadPromise: Promise<'webgpu' | 'wasm'> | null = null;
let sttLoadedFlag = false;

function getAIWorker(): Worker {
  if (!workerInstance) {
    workerInstance = new Worker(new URL('../workers/localAIWorker.ts', import.meta.url), {
      type: 'module',
    });
    workerInstance.onmessage = (event: MessageEvent) => {
      const data = event.data as {
        id: number;
        type: 'progress' | 'token' | 'done' | 'error';
        percent?: number;
        label?: string;
        text?: string;
        result?: Record<string, unknown>;
        error?: string;
      };
      const entry = pendingCalls.get(data.id);
      if (!entry) return;

      if (data.type === 'progress') {
        entry.onProgress?.({
          percent: data.percent ?? 0,
          label: data.label ?? 'Procesando…',
        });
      } else if (data.type === 'token') {
        if (data.text) entry.onToken?.(data.text);
      } else if (data.type === 'done') {
        pendingCalls.delete(data.id);
        entry.resolve(data.result ?? {});
      } else if (data.type === 'error') {
        pendingCalls.delete(data.id);
        entry.reject(new Error(data.error || 'Error en el motor local.'));
      }
    };
    workerInstance.onerror = (ev) => {
      const message = ev.message || 'El motor local dejó de responder.';
      for (const [, entry] of pendingCalls) {
        entry.reject(new Error(message));
      }
      pendingCalls.clear();
      llmLoadedFlag = false;
      sttLoadedFlag = false;
      workerInstance = null;
    };
  }
  return workerInstance;
}

export function abortAndResetLocalWorker(): void {
  if (workerInstance) {
    try {
      workerInstance.terminate();
    } catch {
      // ignore
    }
    workerInstance = null;
  }
  for (const [, entry] of pendingCalls) {
    entry.reject(new Error('Generación local cancelada para evitar bloqueo.'));
  }
  pendingCalls.clear();
  llmLoadedFlag = false;
  llmDeviceUsed = null;
  llmLoadPromise = null;
  sttLoadedFlag = false;
}

function callWorker(
  payload: Record<string, unknown>,
  callbacks?: {
    onProgress?: (p: ProgressState) => void;
    onToken?: (text: string) => void;
    transfer?: Transferable[];
    firstTokenTimeoutMs?: number;
    totalTimeoutMs?: number;
  },
): Promise<Record<string, unknown>> {
  const worker = getAIWorker();
  const id = nextCallId++;
  return new Promise((resolve, reject) => {
    let settled = false;
    let firstTokenSeen = false;
    let firstTokenTimer: number | null = null;
    let totalTimer: number | null = null;

    const clearTimers = () => {
      if (firstTokenTimer !== null) {
        window.clearTimeout(firstTokenTimer);
        firstTokenTimer = null;
      }
      if (totalTimer !== null) {
        window.clearTimeout(totalTimer);
        totalTimer = null;
      }
    };

    const triggerTimeout = (reason: string) => {
      if (settled) return;
      settled = true;
      clearTimers();
      pendingCalls.delete(id);
      // Terminate busy WASM worker immediately so Android CPU & VRM avatar recover right away.
      abortAndResetLocalWorker();
      reject(new Error(reason));
    };

    if (callbacks?.firstTokenTimeoutMs && callbacks.firstTokenTimeoutMs > 0) {
      firstTokenTimer = window.setTimeout(() => {
        if (!settled && !firstTokenSeen) {
          triggerTimeout('TIMEOUT_LOCAL_LLM');
        }
      }, callbacks.firstTokenTimeoutMs);
    }

    if (callbacks?.totalTimeoutMs && callbacks.totalTimeoutMs > 0) {
      totalTimer = window.setTimeout(() => {
        if (!settled) {
          triggerTimeout('TIMEOUT_LOCAL_TOTAL');
        }
      }, callbacks.totalTimeoutMs);
    }

    pendingCalls.set(id, {
      resolve: (val) => {
        if (settled) return;
        settled = true;
        clearTimers();
        resolve(val);
      },
      reject: (err) => {
        if (settled) return;
        settled = true;
        clearTimers();
        reject(err);
      },
      onProgress: callbacks?.onProgress,
      onToken: (text) => {
        if (!firstTokenSeen) {
          firstTokenSeen = true;
          if (firstTokenTimer !== null) {
            window.clearTimeout(firstTokenTimer);
            firstTokenTimer = null;
          }
        }
        callbacks?.onToken?.(text);
      },
    });

    try {
      worker.postMessage({ ...payload, id }, callbacks?.transfer ?? []);
    } catch (err) {
      settled = true;
      clearTimers();
      pendingCalls.delete(id);
      reject(err instanceof Error ? err : new Error('No se pudo enviar datos al motor local.'));
    }
  });
}

export function isLocalLLMLoaded(): boolean {
  return llmLoadedFlag;
}

export function getLocalLLMDevice(): 'webgpu' | 'wasm' | null {
  return llmDeviceUsed;
}

export function isLocalSTTLoaded(): boolean {
  return sttLoadedFlag;
}

// ---------- LOCAL NEURAL SPANISH VOICE (Piper / VITS-Web via OPFS + Worker/Main fallback) ----------

let vitsModulePromise: Promise<typeof import('@diffusionstudio/vits-web')> | null = null;
let mainOrtConfigured = false;
let piperWorkerDisabled = false;

async function ensureStoragePersistence(): Promise<void> {
  try {
    if (typeof navigator !== 'undefined' && navigator.storage?.persist) {
      await navigator.storage.persist().catch(() => undefined);
    }
  } catch {
    // ignore unsupported environments
  }
}

async function configureMainOrtSingleThread(): Promise<void> {
  if (mainOrtConfigured) return;
  mainOrtConfigured = true;
  try {
    const ort = (await import('onnxruntime-web')) as unknown as {
      env?: { wasm?: Record<string, unknown> };
    };
    const wasm = ort?.env?.wasm;
    if (wasm) {
      wasm.proxy = false;
      wasm.simd = false;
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
    // vits-web will use its defaults
  }
}

async function getVits() {
  if (!vitsModulePromise) {
    await configureMainOrtSingleThread();
    vitsModulePromise = import('@diffusionstudio/vits-web');
  }
  return vitsModulePromise;
}

export function pickDownloadedVoice(
  preferredId: LocalVoiceOptionId,
  storedIds: LocalVoiceOptionId[],
): LocalVoiceOptionId | null {
  if (storedIds.length === 0) return null;
  if (storedIds.includes(preferredId)) return preferredId;
  return storedIds[0];
}

export async function getStoredLocalVoices(): Promise<LocalVoiceOptionId[]> {
  try {
    const tts = await getVits();
    const list = await tts.stored();
    const allowed = new Set<string>(LOCAL_VOICE_OPTIONS.map((v) => v.id));
    return list.filter((id): id is LocalVoiceOptionId => allowed.has(id));
  } catch {
    return [];
  }
}

const PIPER_HF_BASE = 'https://huggingface.co/diffusionstudio/piper-voices/resolve/main';
const PIPER_VOICE_PATHS: Record<LocalVoiceOptionId, string> = {
  'es_MX-claude-high': 'es/es_MX/claude/high/es_MX-claude-high.onnx',
  'es_ES-mls_9972-low': 'es/es_ES/mls_9972/low/es_ES-mls_9972-low.onnx',
  'es_ES-sharvard-medium': 'es/es_ES/sharvard/medium/es_ES-sharvard-medium.onnx',
};

async function fetchVoiceFileBlob(
  url: string,
  onChunk?: (loaded: number, total: number) => void,
): Promise<Blob> {
  const res = await fetch(url, { mode: 'cors' });
  if (!res.ok) {
    throw new Error(`No se pudo descargar el archivo de voz (HTTP ${res.status}).`);
  }
  const total = Number(res.headers.get('Content-Length') ?? 0) || 0;
  const reader = res.body?.getReader?.();
  if (!reader) {
    const blob = await res.blob();
    if (blob.size === 0) throw new Error('El archivo de voz llegó vacío.');
    onChunk?.(blob.size, total || blob.size);
    return blob;
  }
  const chunks: ArrayBuffer[] = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value && value.byteLength > 0) {
      const copy = new Uint8Array(value.byteLength);
      copy.set(value);
      chunks.push(copy.buffer);
      loaded += value.byteLength;
      onChunk?.(loaded, total);
    }
  }
  const blob = new Blob(chunks, {
    type: res.headers.get('Content-Type') ?? 'application/octet-stream',
  });
  if (blob.size === 0) throw new Error('El archivo de voz llegó vacío.');
  return blob;
}

async function writePiperOpfsFile(url: string, blob: Blob): Promise<void> {
  const fileName = url.split('/').pop();
  if (!fileName) throw new Error('Nombre de archivo de voz inválido.');
  const root = await navigator.storage.getDirectory();
  const dir = await root.getDirectoryHandle('piper', { create: true });
  const handle = await dir.getFileHandle(fileName, { create: true });
  const writable = await handle.createWritable();
  await writable.write(blob);
  await writable.close();
}

export async function downloadLocalVoice(
  voiceId: LocalVoiceOptionId,
  onProgress: (p: ProgressState) => void,
): Promise<void> {
  await ensureStoragePersistence();
  const relPath = PIPER_VOICE_PATHS[voiceId];
  if (!relPath) {
    throw new Error('Voz local no válida.');
  }
  const modelUrl = `${PIPER_HF_BASE}/${relPath}`;
  const configUrl = `${PIPER_HF_BASE}/${relPath}.json`;

  onProgress({ percent: 2, label: 'Conectando con el repositorio de voz…' });
  try {
    if (typeof navigator !== 'undefined' && typeof navigator.storage?.getDirectory === 'function') {
      const configBlob = await fetchVoiceFileBlob(configUrl);
      await writePiperOpfsFile(configUrl, configBlob);
      const modelBlob = await fetchVoiceFileBlob(modelUrl, (loaded, total) => {
        const pct =
          total > 0
            ? Math.max(4, Math.min(96, Math.round((loaded / total) * 96)))
            : 20;
        const mb = (loaded / (1024 * 1024)).toFixed(1);
        const totalMb = total > 0 ? ` / ${(total / (1024 * 1024)).toFixed(0)} MB` : '';
        onProgress({ percent: pct, label: `Descargando voz · ${mb}${totalMb}` });
      });
      onProgress({ percent: 98, label: 'Guardando voz en el teléfono…' });
      await writePiperOpfsFile(modelUrl, modelBlob);
    } else {
      const tts = await getVits();
      await tts.download(voiceId as VoiceId, (progress) => {
        const pct =
          progress.total > 0
            ? Math.max(0, Math.min(100, Math.round((progress.loaded / progress.total) * 100)))
            : 10;
        const mb = (progress.loaded / (1024 * 1024)).toFixed(1);
        const totalMb =
          progress.total > 0 ? ` / ${(progress.total / (1024 * 1024)).toFixed(0)} MB` : '';
        onProgress({ percent: pct, label: `Descargando voz · ${mb}${totalMb}` });
      });
    }
    onProgress({ percent: 100, label: 'Voz guardada en tu teléfono' });
  } catch (err) {
    const raw = err instanceof Error ? err.message : String(err);
    const lower = raw.toLowerCase();
    if (
      lower.includes('failed to fetch') ||
      lower.includes('networkerror') ||
      lower.includes('load failed')
    ) {
      throw new Error(
        'No se pudo conectar para descargar la voz. Verifica tu internet en Android y vuelve a intentarlo.',
      );
    }
    throw err instanceof Error ? err : new Error(raw);
  }
}

export async function removeLocalVoice(voiceId: LocalVoiceOptionId): Promise<void> {
  const tts = await getVits();
  await tts.remove(voiceId as VoiceId);
}

let piperWorker: Worker | null = null;
let piperNextId = 1;
const piperPending = new Map<
  number,
  { resolve: (blob: Blob) => void; reject: (err: Error) => void; timer: number }
>();

export function abortPiperWorker(): void {
  if (piperWorker) {
    try {
      piperWorker.terminate();
    } catch {
      // ignore
    }
    piperWorker = null;
  }
  for (const [, entry] of piperPending) {
    window.clearTimeout(entry.timer);
    entry.reject(new Error('Voz neural cancelada.'));
  }
  piperPending.clear();
}

function getPiperWorker(): Worker {
  if (!piperWorker) {
    piperWorker = new Worker(new URL('../workers/piperWorker.ts', import.meta.url), {
      type: 'module',
    });
    piperWorker.onmessage = (event: MessageEvent) => {
      const data = event.data as {
        id: number;
        ok: boolean;
        buffer?: ArrayBuffer;
        type?: string;
        error?: string;
      };
      const entry = piperPending.get(data.id);
      if (!entry) return;
      piperPending.delete(data.id);
      window.clearTimeout(entry.timer);
      if (data.ok && data.buffer) {
        entry.resolve(new Blob([data.buffer], { type: data.type || 'audio/x-wav' }));
      } else {
        entry.reject(new Error(data.error || 'No se pudo sintetizar la voz neural local.'));
      }
    };
    piperWorker.onerror = (ev) => {
      const msg = ev.message || 'El sintetizador local dejó de responder.';
      for (const [, entry] of piperPending) {
        window.clearTimeout(entry.timer);
        entry.reject(new Error(msg));
      }
      piperPending.clear();
      piperWorker = null;
    };
  }
  return piperWorker;
}

const previewWavCache = new Map<string, Blob>();

export function getCachedPreviewWav(voiceId: LocalVoiceOptionId, companionId: CompanionId): Blob | null {
  return previewWavCache.get(`${voiceId}:${companionId}`) ?? null;
}

export function setCachedPreviewWav(voiceId: LocalVoiceOptionId, companionId: CompanionId, blob: Blob): void {
  if (previewWavCache.size > 6) {
    const firstKey = previewWavCache.keys().next().value;
    if (firstKey) previewWavCache.delete(firstKey);
  }
  previewWavCache.set(`${voiceId}:${companionId}`, blob);
}

export function clearPreviewWavCache(voiceId?: LocalVoiceOptionId): void {
  if (!voiceId) {
    previewWavCache.clear();
    return;
  }
  for (const key of Array.from(previewWavCache.keys())) {
    if (key.startsWith(`${voiceId}:`)) previewWavCache.delete(key);
  }
}

export async function synthesizeLocalVoiceWav(
  text: string,
  voiceId: LocalVoiceOptionId,
  timeoutMs = 40000,
): Promise<Blob> {
  const cleanText = text
    .replace(/[*_~`#]/g, '')
    .replace(/…+/g, ', ')
    .replace(/\.{2,}/g, ', ')
    .replace(/\s+[—–-]\s+/g, ', ')
    .replace(/[¡¿]/g, '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 260);
  if (!cleanText) {
    throw new Error('Texto vacío para voz local.');
  }

  const synthesizeOnMainThread = async (): Promise<Blob> => {
    const tts = await getVits();
    const blob = await tts.predict({ text: cleanText, voiceId: voiceId as VoiceId });
    if (!blob || blob.size === 0) {
      throw new Error('La voz local devolvió un audio vacío.');
    }
    return blob;
  };

  if (typeof Worker === 'undefined' || piperWorkerDisabled) {
    return synthesizeOnMainThread();
  }

  try {
    const blob = await new Promise<Blob>((resolve, reject) => {
      let worker: Worker;
      try {
        worker = getPiperWorker();
      } catch (initErr) {
        reject(initErr instanceof Error ? initErr : new Error('WORKER_INIT_FAILED'));
        return;
      }
      const id = piperNextId++;
      const timer = window.setTimeout(() => {
        if (!piperPending.has(id)) return;
        piperPending.delete(id);
        // Terminate stuck ONNX worker immediately so Android CPU & VRM rendering recover cleanly.
        abortPiperWorker();
        reject(new Error('TIMEOUT_PIPER_TTS'));
      }, timeoutMs);

      piperPending.set(id, { resolve, reject, timer });
      try {
        worker.postMessage({ id, text: cleanText, voiceId });
      } catch (err) {
        window.clearTimeout(timer);
        piperPending.delete(id);
        reject(err instanceof Error ? err : new Error('No se pudo iniciar la voz local.'));
      }
    });
    return blob;
  } catch (workerErr) {
    const msg = workerErr instanceof Error ? workerErr.message : '';
    if (msg === 'Voz neural cancelada.' || msg === 'TIMEOUT_PIPER_TTS') {
      throw workerErr;
    }
    // Capacitor WebView can fail module workers with ONNX/OPFS: fall back cleanly to main thread!
    console.warn('Piper worker failed, retrying on main thread:', workerErr);
    piperWorkerDisabled = true;
    abortPiperWorker();
    return synthesizeOnMainThread();
  }
}

function playWavViaHtmlAudio(
  blob: Blob,
  pitch: number,
  onLevel: (level: number) => void,
  onEnd: () => void,
): Promise<() => void> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const audio = new Audio(url);
    audio.playbackRate = Math.min(1.16, Math.max(0.92, pitch));
    let stopped = false;
    let rafId = 0;

    const cleanup = () => {
      if (stopped) return;
      stopped = true;
      window.cancelAnimationFrame(rafId);
      onLevel(0);
      audio.onended = null;
      audio.onerror = null;
      audio.pause();
      URL.revokeObjectURL(url);
    };

    const pump = () => {
      if (stopped || audio.paused || audio.ended) {
        onLevel(0);
        return;
      }
      onLevel(0.28 + Math.abs(Math.sin(performance.now() * 0.014)) * 0.52);
      rafId = window.requestAnimationFrame(pump);
    };

    audio.onended = () => {
      cleanup();
      onEnd();
    };
    audio.onerror = () => {
      cleanup();
      onEnd();
    };

    audio
      .play()
      .then(() => {
        rafId = window.requestAnimationFrame(pump);
        resolve(cleanup);
      })
      .catch((err) => {
        cleanup();
        reject(err);
      });
  });
}

/**
 * Plays a Piper WAV blob through Web Audio with warm, natural human timbre shaping
 * (removes metallic harshness while keeping chest warmth) and drives real-time lip-sync.
 * Falls back to HTML5 Audio automatically if WebView keeps AudioContext suspended.
 */
export async function playShapedLocalWav(params: {
  blob: Blob;
  audioCtx: AudioContext | null;
  pitch: number;
  softness: number;
  onLevel: (level: number) => void;
  onEnd: () => void;
}): Promise<() => void> {
  const { blob, audioCtx, pitch, softness, onLevel, onEnd } = params;
  if (!audioCtx) {
    return playWavViaHtmlAudio(blob, pitch, onLevel, onEnd);
  }
  if (audioCtx.state === 'suspended') {
    await audioCtx.resume().catch(() => undefined);
  }
  if (audioCtx.state !== 'running') {
    return playWavViaHtmlAudio(blob, pitch, onLevel, onEnd);
  }
  const arrayBuffer = await blob.arrayBuffer();
  let decoded: AudioBuffer;
  try {
    decoded = await audioCtx.decodeAudioData(arrayBuffer.slice(0));
  } catch {
    return playWavViaHtmlAudio(blob, pitch, onLevel, onEnd);
  }

  const clampedSoftness = Math.min(1, Math.max(0, softness));
  const source = audioCtx.createBufferSource();
  source.buffer = decoded;
  source.playbackRate.value = Math.min(1.16, Math.max(0.92, pitch));

  // Keep natural chest warmth instead of thinning voice into a tinny robot
  const highpass = audioCtx.createBiquadFilter();
  highpass.type = 'highpass';
  highpass.frequency.value = 85;
  highpass.Q.value = 0.6;

  // Subtle low-mid body warmth scaled by softness slider
  const warmth = audioCtx.createBiquadFilter();
  warmth.type = 'lowshelf';
  warmth.frequency.value = 230;
  warmth.gain.value = 0.5 + clampedSoftness * 2.4;

  // Very gentle vocal clarity without harsh synthetic peak
  const presence = audioCtx.createBiquadFilter();
  presence.type = 'peaking';
  presence.frequency.value = 2400;
  presence.Q.value = 0.9;
  presence.gain.value = 0.8 - clampedSoftness * 0.6;

  // Tame metallic high-frequency sibilance common in compact ONNX voices
  const shelf = audioCtx.createBiquadFilter();
  shelf.type = 'highshelf';
  shelf.frequency.value = 3600;
  shelf.gain.value = (0.35 - clampedSoftness) * 5.8;

  const compressor = audioCtx.createDynamicsCompressor();
  compressor.threshold.value = -18;
  compressor.knee.value = 18;
  compressor.ratio.value = 3;
  compressor.attack.value = 0.01;
  compressor.release.value = 0.16;

  const analyser = audioCtx.createAnalyser();
  analyser.fftSize = 256;
  const freqData = new Uint8Array(new ArrayBuffer(analyser.frequencyBinCount));

  source.connect(highpass);
  highpass.connect(warmth);
  warmth.connect(presence);
  presence.connect(shelf);
  shelf.connect(compressor);
  compressor.connect(analyser);
  analyser.connect(audioCtx.destination);

  let stopped = false;
  let rafId = 0;

  const stop = () => {
    if (stopped) return;
    stopped = true;
    window.cancelAnimationFrame(rafId);
    onLevel(0);
    try {
      source.stop();
    } catch {
      // already ended
    }
    try {
      source.disconnect();
      highpass.disconnect();
      warmth.disconnect();
      presence.disconnect();
      shelf.disconnect();
      compressor.disconnect();
      analyser.disconnect();
    } catch {
      // ignore
    }
  };

  const pumpLevel = () => {
    if (stopped) return;
    analyser.getByteFrequencyData(freqData);
    let sum = 0;
    for (let i = 2; i < Math.min(30, freqData.length); i++) sum += freqData[i];
    const level = Math.min(1, Math.max(0, sum / 28 / 140));
    onLevel(level);
    rafId = window.requestAnimationFrame(pumpLevel);
  };

  source.onended = () => {
    if (stopped) return;
    stop();
    onEnd();
  };

  source.start();
  rafId = window.requestAnimationFrame(pumpLevel);
  return stop;
}

// ---------- LOCAL ON-DEVICE LLM (Off-thread in Web Worker + Live Token Streaming) ----------

export async function hasCachedLocalLLM(): Promise<boolean> {
  try {
    const prefs = loadLocalAIPrefs();
    return await hasCompleteCachedLLM(prefs.llmCachedDtype);
  } catch {
    return false;
  }
}

export async function hasCachedLocalSTT(): Promise<boolean> {
  try {
    return await hasCompleteCachedSTT();
  } catch {
    return false;
  }
}

export async function downloadAndLoadLocalLLM(
  onProgress: (p: ProgressState) => void,
): Promise<'webgpu' | 'wasm'> {
  if (llmLoadedFlag && llmDeviceUsed) {
    onProgress({ percent: 100, label: `${LOCAL_LLM_LABEL} listo en memoria` });
    return llmDeviceUsed;
  }
  if (llmLoadPromise) {
    return llmLoadPromise;
  }
  llmLoadPromise = (async () => {
    try {
      await requestPersistentModelStorage();
      const prefs = loadLocalAIPrefs();
      const result = await callWorker(
        {
          type: 'load_llm',
          modelId: LOCAL_LLM_MODEL_ID,
          preferredDtype: prefs.llmCachedDtype ?? undefined,
        },
        { onProgress },
      );
      llmDeviceUsed = result.device === 'webgpu' ? 'webgpu' : 'wasm';
      const savedDtype =
        result.dtype === 'q4f16' ||
        result.dtype === 'q8' ||
        result.dtype === 'uint8' ||
        result.dtype === 'q4'
          ? result.dtype
          : null;
      saveLocalAIPrefs({
        ...loadLocalAIPrefs(),
        llmCachedHint: true,
        llmCachedDtype: savedDtype,
      });
      llmLoadedFlag = true;
      return llmDeviceUsed;
    } finally {
      llmLoadPromise = null;
    }
  })();
  return llmLoadPromise;
}

export async function unloadLocalLLM(): Promise<void> {
  if (workerInstance && llmLoadedFlag) {
    await callWorker({ type: 'unload_llm' }).catch(() => undefined);
  }
  llmLoadedFlag = false;
  llmDeviceUsed = null;
  llmLoadPromise = null;
}

export async function clearLocalLLMCache(): Promise<void> {
  await unloadLocalLLM();
  await clearCachedModels(LEGACY_LLM_CACHE_KEYS);
  saveLocalAIPrefs({
    ...loadLocalAIPrefs(),
    llmCachedHint: false,
    llmCachedDtype: null,
  });
}

function inferMoodFromReply(text: string): CompanionMood {
  const lower = text.toLowerCase();
  if (/\b(jaja|jeje|genial|encanta|feliz|alegr|bien|qué bien|que bien|super|súper|vamos)\b/.test(lower)) {
    return 'happy';
  }
  if (/\b(sonroj|tonto|boba|ay\b|verguenza|vergüenza|lindo|linda|cariño|tiern)\b/.test(lower)) {
    return 'shy';
  }
  if (/\b(broma|picar|pícar|guiñ|molest)\b/.test(lower)) {
    return 'teasing';
  }
  if (/\b(mmm|curios|enserio|en serio|seguro|a ver|\?)\b/.test(lower)) {
    return 'curious';
  }
  if (/\b(siento|tranquil|descansa|calma|pesado|triste|respir)\b/.test(lower)) {
    return 'thoughtful';
  }
  return 'neutral';
}

function inferPoseFromConversation(
  userMessage: string,
  reply: string,
): 'standing' | 'sitting' | 'walking' | 'waving' | 'curious' | undefined {
  const norm = userMessage
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '');
  if (/\b(sientate|sentada|sentarte|silla|descansa un rato)\b/.test(norm)) return 'sitting';
  if (/\b(camina|caminando|pasea|paseo|da una vuelta|acercate)\b/.test(norm)) return 'walking';
  if (/\b(saluda|hola|buenos dias|buenas tardes|adios|nos vemos|chao)\b/.test(norm)) return 'waving';
  if (/\b(de pie|levantate|parate|vuelve normal)\b/.test(norm)) return 'standing';
  if (/\b(mira|curios|que ves|ves esto)\b/.test(norm)) return 'curious';

  const replyNorm = reply
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '');
  if (/\b(te saludo|saludito|hola)\b/.test(replyNorm)) return 'waving';
  if (/\b(me siento)\b/.test(replyNorm)) return 'sitting';
  return undefined;
}

const VALID_SKELETON_ACTIONS = new Set<SkeletonActionName>([
  'wave', 'nod', 'shake_head', 'tilt_left', 'tilt_right', 'arms_up', 'arms_open',
  'bow', 'look_left', 'look_right', 'turn_left', 'turn_right', 'spin', 'jump',
  'hand_on_hip', 'think', 'shy_pose', 'reset',
]);

const VALID_FACE_EXPRESSIONS = new Set<FaceExpressionName>([
  'neutral', 'happy', 'relaxed', 'surprised', 'sad', 'angry', 'wink_left', 'wink_right', 'shy',
]);

export function inferSkeletonAction(userMessage: string, reply = ''): SkeletonActionName | undefined {
  const norm = `${userMessage} ${reply}`
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '');
  if (/\b(da una vuelta|gira 360|spin|giro completo)\b/.test(norm)) return 'spin';
  if (/\b(gira.*izquierda|voltea.*izquierda|mira.*izquierda)\b/.test(norm)) {
    return /gira|voltea/.test(norm) ? 'turn_left' : 'look_left';
  }
  if (/\b(gira.*derecha|voltea.*derecha|mira.*derecha)\b/.test(norm)) {
    return /gira|voltea/.test(norm) ? 'turn_right' : 'look_right';
  }
  if (/\b(salta|brinca|brinco|salto)\b/.test(norm)) return 'jump';
  if (/\b(reverencia|inclinate|inclinarte)\b/.test(norm)) return 'bow';
  if (/\b(levanta los brazos|brazos arriba|manos arriba|estirate)\b/.test(norm)) return 'arms_up';
  if (/\b(abre los brazos|brazos abiertos|abrazame|abrazo)\b/.test(norm)) return 'arms_open';
  if (/\b(asiente|di que si|mueve la cabeza si)\b/.test(norm)) return 'nod';
  if (/\b(niega|di que no|mueve la cabeza no)\b/.test(norm)) return 'shake_head';
  if (/\b(inclina la cabeza|ladea la cabeza)\b/.test(norm)) return 'tilt_right';
  if (/\b(mano en la cintura|cadera|pose de modelo|posa)\b/.test(norm)) return 'hand_on_hip';
  if (/\b(piensa|pensativa|pose pensativa)\b/.test(norm)) return 'think';
  if (/\b(timida|pena|sonroja|verg[uü]enza)\b/.test(norm)) return 'shy_pose';
  if (/\b(saluda|hola|adios|chao|nos vemos|mueve la mano)\b/.test(norm)) return 'wave';
  if (/\b(pose normal|reinicia pose|descansa brazos)\b/.test(norm)) return 'reset';
  return undefined;
}

export function inferFaceExpression(userMessage: string, reply = ''): FaceExpressionName | undefined {
  const norm = `${userMessage} ${reply}`
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '');
  if (/\b(guina|guino|guiñ|wink)\b/.test(norm)) return 'wink_right';
  if (/\b(sonrie|feliz|alegre|contenta|carita feliz|jaja|jeje)\b/.test(norm)) return 'happy';
  if (/\b(sorprend|asombr|wow|cara de sorpresa)\b/.test(norm)) return 'surprised';
  if (/\b(enoj|molest|enfad|brava|puchero)\b/.test(norm)) return 'angry';
  if (/\b(triste|llora|pena|cabizbaja)\b/.test(norm)) return 'sad';
  if (/\b(relaj|tranquil|suave|calma)\b/.test(norm)) return 'relaxed';
  if (/\b(sonroj|timida|lindo|linda)\b/.test(norm)) return 'shy';
  return undefined;
}

export function describeVRMProfileSpanish(
  profile: VRMModelProfile | null | undefined,
  animations: StoredAnimationMeta[] = [],
  companionName = 'Aoi',
): string {
  if (!profile) {
    return `Ahora uso mi avatar 3D anime integrado de ${companionName} (1.58 m), con control completo de cabeza, brazos, manos, piernas y expresiones faciales.`;
  }
  const colorText = profile.dominantColors.length
    ? `tonos predominantes ${profile.dominantColors.join(', ')}`
    : 'colores variados';
  const partsText = profile.partsSummary.length
    ? `, con ${profile.partsSummary.slice(0, 6).join(', ')}`
    : '';
  const animText =
    animations.length > 0
      ? ` Tengo ${animations.length} animaciones cargadas listas para usar.`
      : ' Puedo mover mi esqueleto y rostro en tiempo real.';
  return `Ahora llevo el modelo «${profile.title}» (${profile.heightMeters} m, ${colorText}${partsText}). Tengo ${profile.boneCount} huesos activos y ${profile.expressions.length} expresiones faciales.${animText}`;
}

export async function generateLocalLLMReply(
  params: {
    companionId: CompanionId;
    userName: string;
    message: string;
    history: ChatMessage[];
    memories: MemoryItem[];
    vrmProfile?: VRMModelProfile | null;
    animations?: StoredAnimationMeta[];
  },
  onToken?: (partialText: string) => void,
): Promise<{
  reply: string;
  mood: CompanionMood;
  suggestedPose?: 'standing' | 'sitting' | 'walking' | 'waving' | 'curious';
  skeletonAction?: SkeletonActionName;
  faceExpression?: FaceExpressionName;
  newMemories: Array<{ title: string; detail: string; category: MemoryCategory }>;
}> {
  if (!llmLoadedFlag) {
    throw new Error('El cerebro local no está cargado todavía.');
  }

  const persona = COMPANIONS[params.companionId] || COMPANIONS.aoi;
  const safeName = params.userName.trim() || 'tú';
  const vrm = params.vrmProfile ?? null;
  const animList = params.animations ?? [];
  const isWasm = llmDeviceUsed !== 'webgpu';

  const msgNorm = params.message
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '');
  const needsModelContext =
    /\b(modelo|avatar|cuerpo|ropa|vestido|falda|pelo|cabello|color|hueso|esqueleto|expresion|cara|rostro|animacion|baile|baila|saluda|gira|vuelta|salta|brinca|reverencia|pose|brazo|mano|cabeza|como te ves|gui[nñ]|sonrie|sorprend|enoj)\b/.test(
      msgNorm,
    );

  const shortPersona =
    params.companionId === 'haru'
      ? `Eres Haru, amiga anime serena, cálida y humana.`
      : params.companionId === 'nori'
        ? `Eres Nori, amiga anime alegre, curiosa y espontánea.`
        : `Eres Aoi, amiga anime dulce, ingeniosa y cariñosa.`;

  const topMemories = params.memories
    .slice(0, 2)
    .map((m) => m.title.slice(0, 36))
    .join('; ');
  const memoryHint = topMemories ? ` Recuerdas: ${topMemories}.` : '';

  const vrmHint = vrm
    ? needsModelContext
      ? ` Cuerpo VRM: "${vrm.title}" (${vrm.heightMeters}m, colores: ${vrm.dominantColors.join(', ') || 'variados'}, partes: ${vrm.partsSummary.slice(0, 5).join(', ') || 'avatar'}, ${vrm.boneCount} huesos, expresiones: ${vrm.expressions.slice(0, 8).join(', ') || 'básicas'}).`
      : ` Avatar VRM activo: "${vrm.title}".`
    : ` Avatar anime de ${persona.name}.`;

  const animHint =
    needsModelContext && animList.length > 0
      ? ` Animaciones: ${animList.slice(0, 6).map((a) => a.label).join(', ')}.`
      : '';

  const controlHint = needsModelContext
    ? ' Puedes cerrar con [ACT:wave|nod|shake_head|arms_up|bow|spin|jump|think|shy_pose] y [FACE:happy|relaxed|surprised|sad|angry|wink_right|shy].'
    : ' Responde con naturalidad y sigue la charla haciendo una pregunta breve si aplica.';

  const systemContent = `${shortPersona}${vrmHint}${animHint}${memoryHint} Hablas con ${safeName} en español cercano (tú), en 1 o 2 frases cortas, sin listas ni emojis.${controlHint}`;

  // Shorter history window on CPU/WASM avoids slow prefill timeouts while keeping conversation continuity
  const maxTurns = isWasm ? 4 : 6;
  const maxTurnLen = isWasm ? 110 : 160;
  const recentTurns = params.history
    .slice(-maxTurns)
    .filter((m) => m.text && m.text.trim().length > 0)
    .map((m) => ({
      role: m.role === 'user' ? 'user' : 'assistant',
      content: m.text.trim().slice(0, maxTurnLen),
    }));

  const messages: Array<{ role: string; content: string }> = [
    { role: 'system', content: systemContent },
    ...recentTurns,
    { role: 'user', content: params.message.slice(0, 220) },
  ];

  const historyText = recentTurns
    .map((t) => `${t.role === 'user' ? safeName : persona.name}: ${t.content}`)
    .join('\n');
  const fallbackPrompt = `${systemContent}\n${historyText ? `${historyText}\n` : ''}${safeName}: ${params.message.slice(0, 220)}\n${persona.name}:`;

  const result = await callWorker(
    {
      type: 'generate_llm',
      messages,
      fallbackPrompt,
      maxNewTokens: isWasm ? 72 : 104,
      temperature: 0.72,
      topP: 0.9,
      repetitionPenalty: 1.12,
      doSample: true,
    },
    {
      onToken: onToken
        ? (partial) => {
            const visible = partial.replace(/\[(?:ACT|FACE):[^\]]*\]?/gi, '').trim();
            if (visible) onToken(visible);
          }
        : undefined,
      // Realistic prefill window on Android CPU/WASM so Qwen3 isn't terminated right before token #1
      firstTokenTimeoutMs: isWasm ? 90000 : 32000,
      totalTimeoutMs: isWasm ? 135000 : 65000,
    },
  );

  const rawText = String(result.text || '').trim();
  const actMatch = rawText.match(/\[ACT:([a-z_]+)\]/i);
  const faceMatch = rawText.match(/\[FACE:([a-z_]+)\]/i);
  const taggedAct = actMatch?.[1]?.toLowerCase() as SkeletonActionName | undefined;
  const taggedFace = faceMatch?.[1]?.toLowerCase() as FaceExpressionName | undefined;

  let cleaned = rawText
    .replace(/\[(?:ACT|FACE):[^\]]*\]/gi, '')
    .replace(/\s+/g, ' ')
    .trim();

  const skeletonAction =
    (taggedAct && VALID_SKELETON_ACTIONS.has(taggedAct) ? taggedAct : undefined) ??
    inferSkeletonAction(params.message, cleaned);
  const faceExpression =
    (taggedFace && VALID_FACE_EXPRESSIONS.has(taggedFace) ? taggedFace : undefined) ??
    inferFaceExpression(params.message, cleaned);

  if (!cleaned) {
    if (skeletonAction || faceExpression) {
      cleaned = '¡Claro! Ahí te va.';
    } else {
      throw new Error('No se generó respuesta local.');
    }
  }

  return {
    reply: cleaned,
    mood: inferMoodFromReply(cleaned),
    suggestedPose: inferPoseFromConversation(params.message, cleaned),
    skeletonAction,
    faceExpression,
    newMemories: [],
  };
}

// ---------- LOCAL ON-DEVICE STT (Off-thread in Web Worker) ----------

export async function downloadAndLoadLocalSTT(
  onProgress: (p: ProgressState) => void,
): Promise<void> {
  if (sttLoadedFlag) {
    onProgress({ percent: 100, label: 'Whisper local listo' });
    return;
  }
  await callWorker({ type: 'load_stt' }, { onProgress });
  sttLoadedFlag = true;
}

export async function clearLocalSTTCache(): Promise<void> {
  if (workerInstance && sttLoadedFlag) {
    await callWorker({ type: 'unload_stt' }).catch(() => undefined);
  }
  sttLoadedFlag = false;
  await clearCachedModels(['whisper-base', 'whisper-tiny']);
  saveLocalAIPrefs({
    ...loadLocalAIPrefs(),
    sttCachedHint: false,
  });
}

async function decodeBlobTo16kMono(blob: Blob): Promise<Float32Array> {
  const arrBuf = await blob.arrayBuffer();
  const tempCtx = new AudioContext();
  try {
    const decoded = await tempCtx.decodeAudioData(arrBuf.slice(0));
    const targetRate = 16000;
    const frameCount = Math.max(1, Math.ceil(decoded.duration * targetRate));
    const offline = new OfflineAudioContext(1, frameCount, targetRate);
    const src = offline.createBufferSource();
    src.buffer = decoded;
    src.connect(offline.destination);
    src.start(0);
    const rendered = await offline.startRendering();
    return rendered.getChannelData(0);
  } finally {
    await tempCtx.close().catch(() => undefined);
  }
}

export async function transcribeLocalAudioBlob(blob: Blob): Promise<string> {
  if (!sttLoadedFlag) {
    throw new Error('Whisper local no está cargado todavía.');
  }
  const pcm = await decodeBlobTo16kMono(blob);
  const transferCopy = new Float32Array(pcm);
  const result = await callWorker(
    { type: 'transcribe_stt', audio: transferCopy },
    { transfer: [transferCopy.buffer], totalTimeoutMs: 22000 },
  );
  return String(result.text || '').trim();
}
