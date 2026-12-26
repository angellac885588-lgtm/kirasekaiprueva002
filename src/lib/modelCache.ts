export type Qwen3Dtype = 'q4f16' | 'q8' | 'uint8' | 'q4';

const OPFS_DIR_NAME = 'kirasekai-models';
const TRANSFORMERS_CACHE_NAME = 'transformers-cache';

const MIN_LLM_ONNX_BYTES = 100 * 1024 * 1024; // 100 MB minimum to ignore partial/config files
const MIN_STT_ONNX_BYTES = 5 * 1024 * 1024; // 5 MB minimum for whisper encoder/decoder

interface CacheMeta {
  url: string;
  contentType: string;
  size: number;
  savedAt: number;
}

function hashString(input: string): string {
  let h = 2166136261;
  for (let i = 0; i < input.length; i++) {
    h ^= input.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0).toString(16).padStart(8, '0');
}

function urlToSafeKey(rawUrl: string): string {
  const cleanTail = rawUrl
    .split('?')[0]
    .replace(/^https?:\/\/[^/]+\//i, '')
    .replace(/[^a-zA-Z0-9._-]/g, '_')
    .slice(-80);
  return `${hashString(rawUrl)}__${cleanTail || 'file'}`;
}

async function getOpfsModelDir(create: boolean): Promise<FileSystemDirectoryHandle | null> {
  try {
    if (typeof navigator === 'undefined' || typeof navigator.storage?.getDirectory !== 'function') {
      return null;
    }
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle(OPFS_DIR_NAME, { create });
  } catch {
    return null;
  }
}

export async function requestPersistentModelStorage(): Promise<boolean> {
  try {
    if (typeof navigator === 'undefined' || !navigator.storage?.persist) return false;
    return await navigator.storage.persist();
  } catch {
    return false;
  }
}

export async function getAvailableStorageBytes(): Promise<number | null> {
  try {
    if (typeof navigator === 'undefined' || !navigator.storage?.estimate) return null;
    const est = await navigator.storage.estimate();
    if (typeof est.quota === 'number' && typeof est.usage === 'number') {
      return Math.max(0, est.quota - est.usage);
    }
    return null;
  } catch {
    return null;
  }
}

async function readOpfsMeta(
  dir: FileSystemDirectoryHandle,
  baseKey: string,
): Promise<CacheMeta | null> {
  try {
    const metaHandle = await dir.getFileHandle(`${baseKey}.meta.json`, { create: false });
    const file = await metaHandle.getFile();
    const parsed = JSON.parse(await file.text()) as Partial<CacheMeta>;
    if (typeof parsed.url !== 'string' || typeof parsed.size !== 'number' || parsed.size <= 0) {
      return null;
    }
    return {
      url: parsed.url,
      contentType: typeof parsed.contentType === 'string' ? parsed.contentType : 'application/octet-stream',
      size: parsed.size,
      savedAt: typeof parsed.savedAt === 'number' ? parsed.savedAt : Date.now(),
    };
  } catch {
    return null;
  }
}

async function safeRemoveOpfsPair(dir: FileSystemDirectoryHandle, baseKey: string): Promise<void> {
  try {
    await dir.removeEntry(`${baseKey}.bin`);
  } catch {
    // ignore
  }
  try {
    await dir.removeEntry(`${baseKey}.meta.json`);
  } catch {
    // ignore
  }
}

async function matchFromOpfs(rawUrl: string): Promise<Response | undefined> {
  const dir = await getOpfsModelDir(false);
  if (!dir) return undefined;
  const baseKey = urlToSafeKey(rawUrl);
  const meta = await readOpfsMeta(dir, baseKey);
  if (!meta) return undefined;
  try {
    const binHandle = await dir.getFileHandle(`${baseKey}.bin`, { create: false });
    const file = await binHandle.getFile();
    // Strict size check ensures truncated/interrupted downloads are NEVER treated as valid cache
    if (file.size <= 0 || file.size !== meta.size) {
      await safeRemoveOpfsPair(dir, baseKey);
      return undefined;
    }
    const headers = new Headers();
    headers.set('Content-Type', meta.contentType);
    headers.set('Content-Length', String(file.size));
    return new Response(file, { status: 200, statusText: 'OK', headers });
  } catch {
    return undefined;
  }
}

async function putIntoOpfs(rawUrl: string, response: Response): Promise<boolean> {
  const dir = await getOpfsModelDir(true);
  if (!dir) return false;
  const baseKey = urlToSafeKey(rawUrl);
  const contentType = response.headers.get('Content-Type') || 'application/octet-stream';
  let writtenSize = 0;

  try {
    const binHandle = await dir.getFileHandle(`${baseKey}.bin`, { create: true });
    const writable = await binHandle.createWritable();
    try {
      if (response.body && typeof response.body.getReader === 'function') {
        const reader = response.body.getReader();
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value && value.byteLength > 0) {
            await writable.write(value);
            writtenSize += value.byteLength;
          }
        }
      } else {
        const buf = await response.arrayBuffer();
        writtenSize = buf.byteLength;
        await writable.write(buf);
      }
      await writable.close();
    } catch (writeErr) {
      await writable.abort?.().catch(() => undefined);
      throw writeErr;
    }

    if (writtenSize <= 0) {
      await safeRemoveOpfsPair(dir, baseKey);
      return false;
    }

    const meta: CacheMeta = {
      url: rawUrl,
      contentType,
      size: writtenSize,
      savedAt: Date.now(),
    };
    const metaHandle = await dir.getFileHandle(`${baseKey}.meta.json`, { create: true });
    const metaWriter = await metaHandle.createWritable();
    await metaWriter.write(JSON.stringify(meta));
    await metaWriter.close();
    return true;
  } catch (err) {
    console.warn('OPFS permanent model save failed, falling back to Cache API:', err);
    await safeRemoveOpfsPair(dir, baseKey);
    return false;
  }
}

function getRequestUrl(req: Request | string): string {
  return typeof req === 'string' ? req : req.url;
}

/**
 * Permanent model cache for @huggingface/transformers (`env.customCache`).
 * 1) Persists files to OPFS on disk (survives reloads & works 100% offline in Chrome/Android APK)
 *    without duplicating 590 MB buffers in RAM during Cache.put().
 * 2) Reads legacy files already stored in `caches.open('transformers-cache')` so nothing is re-downloaded.
 * 3) Falls back to Cache API only if OPFS is unavailable or restricted.
 */
export const persistentModelCache = {
  async match(req: Request | string): Promise<Response | undefined> {
    const url = getRequestUrl(req);
    const fromOpfs = await matchFromOpfs(url);
    if (fromOpfs) return fromOpfs;

    if (typeof caches !== 'undefined') {
      try {
        const legacy = await caches.open(TRANSFORMERS_CACHE_NAME);
        const hit = await legacy.match(req);
        if (hit && hit.status === 200) return hit;
      } catch {
        // ignore restricted cache storage
      }
    }
    return undefined;
  },

  async put(req: Request | string, response: Response): Promise<void> {
    if (!response || response.status !== 200) return;
    const url = getRequestUrl(req);
    await requestPersistentModelStorage();

    // Try OPFS first (disk-backed permanent storage)
    const savedToOpfs = await putIntoOpfs(url, response.clone());
    if (savedToOpfs) return;

    // Fallback: Cache API if OPFS is unavailable in this environment
    if (typeof caches !== 'undefined') {
      try {
        const legacy = await caches.open(TRANSFORMERS_CACHE_NAME);
        await legacy.put(req, response);
      } catch (err) {
        console.warn('Fallback Cache API put failed:', err);
      }
    }
  },
};

function detectDtypeFromUrl(url: string): Qwen3Dtype | null {
  if (!url.includes('Qwen3-0.6B-ONNX') || !url.endsWith('.onnx')) return null;
  if (url.includes('model_q4f16.onnx')) return 'q4f16';
  if (url.includes('model_quantized.onnx') || url.includes('model_int8.onnx')) return 'q8';
  if (url.includes('model_uint8.onnx')) return 'uint8';
  if (url.includes('model_q4.onnx')) return 'q4';
  return null;
}

async function listCompleteStoredEntries(): Promise<Array<{ url: string; size: number }>> {
  const entries: Array<{ url: string; size: number }> = [];

  // 1. Scan OPFS (strict size check against .meta.json)
  const dir = await getOpfsModelDir(false);
  if (dir) {
    try {
      const iter = (dir as unknown as {
        entries?: () => AsyncIterable<[string, FileSystemHandle]>;
      }).entries?.();
      if (iter) {
        for await (const [name] of iter) {
          if (!name.endsWith('.meta.json')) continue;
          const baseKey = name.slice(0, -'.meta.json'.length);
          const meta = await readOpfsMeta(dir, baseKey);
          if (!meta) continue;
          try {
            const binHandle = await dir.getFileHandle(`${baseKey}.bin`, { create: false });
            const file = await binHandle.getFile();
            if (file.size > 0 && file.size === meta.size) {
              entries.push({ url: meta.url, size: file.size });
            }
          } catch {
            // partial or missing binary file
          }
        }
      }
    } catch {
      // ignore OPFS enumeration issues
    }
  }

  // 2. Scan legacy `transformers-cache` (verify Content-Length or blob size for .onnx files)
  if (typeof caches !== 'undefined') {
    try {
      const legacy = await caches.open(TRANSFORMERS_CACHE_NAME);
      const reqs = await legacy.keys();
      for (const req of reqs) {
        if (!req.url.endsWith('.onnx')) continue;
        try {
          const res = await legacy.match(req);
          if (!res || res.status !== 200) continue;
          const cl = Number(res.headers.get('Content-Length') || 0);
          let size = Number.isFinite(cl) && cl > 0 ? cl : 0;
          if (size === 0) {
            const blob = await res.clone().blob();
            size = blob.size;
          }
          if (size > 0) {
            entries.push({ url: req.url, size });
          }
        } catch {
          // skip unreadable cache entry
        }
      }
    } catch {
      // ignore restricted cache storage
    }
  }

  return entries;
}

/**
 * Detects which complete Qwen3-0.6B-ONNX quantization is already stored on disk (>= 100 MB).
 * Ignores tiny config.json/tokenizer.json or interrupted partial downloads!
 */
export async function getCachedQwen3Dtype(
  preferredDtype?: Qwen3Dtype | null,
): Promise<Qwen3Dtype | null> {
  const entries = await listCompleteStoredEntries();
  const found = new Set<Qwen3Dtype>();
  for (const entry of entries) {
    if (entry.size < MIN_LLM_ONNX_BYTES) continue;
    const dtype = detectDtypeFromUrl(entry.url);
    if (dtype) found.add(dtype);
  }
  if (found.size === 0) return null;
  if (preferredDtype && found.has(preferredDtype)) return preferredDtype;
  const order: Qwen3Dtype[] = ['q4f16', 'q8', 'uint8', 'q4'];
  for (const dt of order) {
    if (found.has(dt)) return dt;
  }
  return null;
}

export async function hasCompleteCachedLLM(preferredDtype?: Qwen3Dtype | null): Promise<boolean> {
  return Boolean(await getCachedQwen3Dtype(preferredDtype));
}

/**
 * Detects whether a complete Whisper Base or Whisper Tiny ONNX model is actually stored (>= 5 MB).
 */
export async function hasCompleteCachedSTT(): Promise<boolean> {
  const entries = await listCompleteStoredEntries();
  return entries.some(
    (e) =>
      e.size >= MIN_STT_ONNX_BYTES &&
      (e.url.includes('whisper-base') || e.url.includes('whisper-tiny')),
  );
}

export async function clearCachedModels(urlSubstrings: string[]): Promise<void> {
  // 1. Remove from OPFS
  const dir = await getOpfsModelDir(false);
  if (dir) {
    try {
      const iter = (dir as unknown as {
        entries?: () => AsyncIterable<[string, FileSystemHandle]>;
      }).entries?.();
      if (iter) {
        const toDelete: string[] = [];
        for await (const [name] of iter) {
          if (!name.endsWith('.meta.json')) continue;
          const baseKey = name.slice(0, -'.meta.json'.length);
          const meta = await readOpfsMeta(dir, baseKey);
          if (meta && urlSubstrings.some((sub) => meta.url.includes(sub))) {
            toDelete.push(baseKey);
          }
        }
        for (const baseKey of toDelete) {
          await safeRemoveOpfsPair(dir, baseKey);
        }
      }
    } catch {
      // ignore
    }
  }

  // 2. Remove from legacy Cache API
  if (typeof caches !== 'undefined') {
    try {
      const names = await caches.keys();
      for (const name of names) {
        const cache = await caches.open(name);
        const reqs = await cache.keys();
        for (const req of reqs) {
          if (urlSubstrings.some((sub) => req.url.includes(sub))) {
            await cache.delete(req);
          }
        }
      }
    } catch {
      // ignore
    }
  }
}
