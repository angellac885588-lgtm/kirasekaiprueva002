/// <reference lib="webworker" />
import { env, pipeline, TextStreamer } from '@huggingface/transformers';
import {
  getAvailableStorageBytes,
  getCachedQwen3Dtype,
  persistentModelCache,
  requestPersistentModelStorage,
  type Qwen3Dtype,
} from '../lib/modelCache';

env.allowLocalModels = false;
env.allowRemoteModels = true;
env.useBrowserCache = true;
env.customCache = persistentModelCache as unknown as typeof env.customCache;
if (env.backends?.onnx?.wasm) {
  // Single-threaded WASM inside a dedicated Web Worker keeps the UI 100% responsive
  // without requiring SharedArrayBuffer / COOP-COEP headers.
  env.backends.onnx.wasm.proxy = false;
  env.backends.onnx.wasm.numThreads = 1;
}

const DEFAULT_LLM_MODEL_ID = 'onnx-community/Qwen3-0.6B-ONNX';
const PRIMARY_STT_MODEL_ID = 'onnx-community/whisper-base';
const FALLBACK_STT_MODEL_ID = 'onnx-community/whisper-tiny';

interface TextGenPipeline {
  (
    prompt: string,
    options?: {
      max_new_tokens?: number;
      temperature?: number;
      top_p?: number;
      do_sample?: boolean;
      repetition_penalty?: number;
      return_full_text?: boolean;
      streamer?: TextStreamer;
    },
  ): Promise<Array<{ generated_text?: string }>>;
  tokenizer?: {
    apply_chat_template: (
      messages: Array<{ role: string; content: string }>,
      options: {
        tokenize: false;
        add_generation_prompt: true;
        enable_thinking?: boolean;
      },
    ) => string;
  };
  dispose?: () => Promise<void>;
}

interface AsrPipeline {
  (
    audio: Float32Array,
    options?: {
      language?: string;
      task?: string;
      chunk_length_s?: number;
      stride_length_s?: number;
    },
  ): Promise<{ text?: string }>;
  dispose?: () => Promise<void>;
}

type WorkerRequest =
  | { id: number; type: 'load_llm'; modelId?: string; preferredDtype?: Qwen3Dtype }
  | {
      id: number;
      type: 'generate_llm';
      messages: Array<{ role: string; content: string }>;
      fallbackPrompt: string;
      maxNewTokens?: number;
      temperature?: number;
      topP?: number;
      repetitionPenalty?: number;
      doSample?: boolean;
    }
  | { id: number; type: 'unload_llm' }
  | { id: number; type: 'load_stt' }
  | { id: number; type: 'transcribe_stt'; audio: Float32Array }
  | { id: number; type: 'unload_stt' };

let llmInstance: TextGenPipeline | null = null;
let llmDeviceUsed: 'webgpu' | 'wasm' | null = null;
let llmDtypeUsed: Qwen3Dtype | null = null;
let llmModelLoadedId: string | null = null;
let sttInstance: AsrPipeline | null = null;
let sttModelLoadedId: string | null = null;

function postProgress(
  id: number,
  info: { status?: string; progress?: number; file?: string },
  fallbackLabel: string,
) {
  let percent = 5;
  let label = fallbackLabel;
  if (typeof info.progress === 'number' && Number.isFinite(info.progress)) {
    percent = Math.max(0, Math.min(100, Math.round(info.progress)));
    const fileName = info.file ? info.file.split('/').pop() : '';
    label = fileName ? `${fallbackLabel} · ${fileName}` : fallbackLabel;
  } else if (info.status === 'initiate' && info.file) {
    label = `Preparando ${info.file.split('/').pop()}…`;
  }
  self.postMessage({ id, type: 'progress', percent, label });
}

async function detectWebGPU(): Promise<{ supported: boolean; hasF16: boolean }> {
  try {
    const nav = self.navigator as Navigator & {
      gpu?: {
        requestAdapter: () => Promise<{ features?: { has: (name: string) => boolean } } | null>;
      };
    };
    if (!nav.gpu) return { supported: false, hasF16: false };
    const adapter = await nav.gpu.requestAdapter();
    if (!adapter) return { supported: false, hasF16: false };
    return { supported: true, hasF16: Boolean(adapter.features?.has('shader-f16')) };
  } catch {
    return { supported: false, hasF16: false };
  }
}

function cleanGeneratedText(raw: string): string {
  return raw
    // Strip any Qwen3 reasoning blocks (closed, unclosed, or stray closing tag)
    .replace(/<think>[\s\S]*?(?:<\/think>|$)/gi, '')
    .replace(/<\/think>/gi, '')
    .replace(/<\|im_end\|>.*$/s, '')
    .replace(/<\|endoftext\|>.*$/s, '')
    .replace(/<\|im_start\|>.*$/s, '')
    .replace(/^(?:aoi|haru|nori|asistente|assistant)\s*:\s*/i, '')
    .replace(/[*_~`#]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

function getShortModelName(modelId: string): string {
  if (modelId.includes('Qwen3-0.6B')) return 'Qwen3 0.6B';
  return modelId.split('/').pop() || 'Qwen3 0.6B';
}

self.addEventListener('message', async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;

  try {
    if (msg.type === 'load_llm') {
      const targetModelId = msg.modelId || DEFAULT_LLM_MODEL_ID;
      if (llmInstance && llmDeviceUsed && llmModelLoadedId === targetModelId) {
        self.postMessage({
          id: msg.id,
          type: 'done',
          result: {
            device: llmDeviceUsed,
            modelId: llmModelLoadedId,
            dtype: llmDtypeUsed,
          },
        });
        return;
      }

      if (llmInstance?.dispose) {
        await llmInstance.dispose().catch(() => undefined);
      }
      llmInstance = null;
      llmDeviceUsed = null;
      llmDtypeUsed = null;
      llmModelLoadedId = null;

      await requestPersistentModelStorage();
      const shortName = getShortModelName(targetModelId);
      const cachedDtype = await getCachedQwen3Dtype(msg.preferredDtype);

      self.postMessage({
        id: msg.id,
        type: 'progress',
        percent: 2,
        label: cachedDtype
          ? `Cargando ${shortName} guardado (${cachedDtype.toUpperCase()})…`
          : `Iniciando ${shortName}…`,
      });

      const gpu = await detectWebGPU();
      const isQwen3 = targetModelId.toLowerCase().includes('qwen3');

      if (!cachedDtype) {
        const freeBytes = await getAvailableStorageBytes();
        if (freeBytes !== null && freeBytes < 640 * 1024 * 1024) {
          throw new Error(
            'Espacio insuficiente en el navegador/dispositivo para guardar Qwen3 0.6B (~590 MB). Libera espacio e inténtalo de nuevo.',
          );
        }
      }

      const tryLoad = async (
        device: 'webgpu' | 'wasm',
        dtype: Qwen3Dtype,
        fromCache: boolean,
      ) => {
        const pipe = await pipeline('text-generation', targetModelId, {
          dtype,
          device,
          progress_callback: (info: { status?: string; progress?: number; file?: string }) =>
            postProgress(
              msg.id,
              info,
              fromCache
                ? `Cargando ${shortName} guardado (${dtype.toUpperCase()})`
                : device === 'webgpu'
                  ? `Descargando ${shortName} (WebGPU)`
                  : `Descargando ${shortName} (${dtype.toUpperCase()})`,
            ),
        });
        return pipe as unknown as TextGenPipeline;
      };

      const loadWasmCandidates = async (candidates: Qwen3Dtype[], cachedOnly?: Qwen3Dtype) => {
        let lastErr: unknown;
        for (const dtype of candidates) {
          try {
            const pipe = await tryLoad('wasm', dtype, cachedOnly === dtype);
            return { pipe, dtype };
          } catch (err) {
            lastErr = err;
            self.postMessage({
              id: msg.id,
              type: 'progress',
              percent: 12,
              label: `Probando formato compatible para ${shortName}…`,
            });
          }
        }
        throw lastErr instanceof Error ? lastErr : new Error(`No se pudo cargar ${shortName}.`);
      };

      // 1. Always load the ALREADY-SAVED complete .onnx file first (0 bytes downloaded!)
      if (cachedDtype) {
        if (cachedDtype === 'q4f16' && gpu.supported && gpu.hasF16) {
          try {
            llmInstance = await tryLoad('webgpu', 'q4f16', true);
            llmDeviceUsed = 'webgpu';
            llmDtypeUsed = 'q4f16';
          } catch {
            const fallback = await loadWasmCandidates(['q8', 'uint8']);
            llmInstance = fallback.pipe;
            llmDeviceUsed = 'wasm';
            llmDtypeUsed = fallback.dtype;
          }
        } else {
          const wasmOrder: Qwen3Dtype[] = [
            cachedDtype,
            ...(['q8', 'uint8'] as Qwen3Dtype[]).filter((d) => d !== cachedDtype),
          ];
          const res = await loadWasmCandidates(wasmOrder, cachedDtype);
          llmInstance = res.pipe;
          llmDeviceUsed = 'wasm';
          llmDtypeUsed = res.dtype;
        }
      } else if (gpu.supported && gpu.hasF16) {
        // 2. First-time download with WebGPU f16: q4f16 (543 MB), fallback to compact WASM q8/uint8 (589 MB)
        try {
          llmInstance = await tryLoad('webgpu', 'q4f16', false);
          llmDeviceUsed = 'webgpu';
          llmDtypeUsed = 'q4f16';
        } catch {
          self.postMessage({
            id: msg.id,
            type: 'progress',
            percent: 10,
            label: `Cambiando ${shortName} a modo compatible WASM…`,
          });
          const res = await loadWasmCandidates(isQwen3 ? ['q8', 'uint8'] : ['q4', 'uint8', 'q8']);
          llmInstance = res.pipe;
          llmDeviceUsed = 'wasm';
          llmDtypeUsed = res.dtype;
        }
      } else {
        // 3. First-time download on WASM: NEVER jump into 876 MB model_q4.onnx automatically!
        const res = await loadWasmCandidates(isQwen3 ? ['q8', 'uint8'] : ['q4', 'uint8', 'q8']);
        llmInstance = res.pipe;
        llmDeviceUsed = 'wasm';
        llmDtypeUsed = res.dtype;
      }

      llmModelLoadedId = targetModelId;
      self.postMessage({
        id: msg.id,
        type: 'progress',
        percent: 100,
        label: `${shortName} listo (${llmDeviceUsed})`,
      });
      self.postMessage({
        id: msg.id,
        type: 'done',
        result: { device: llmDeviceUsed, modelId: llmModelLoadedId, dtype: llmDtypeUsed },
      });
      return;
    }

    if (msg.type === 'generate_llm') {
      if (!llmInstance) {
        throw new Error('El cerebro local no está cargado.');
      }

      const isQwen3 = Boolean(llmModelLoadedId?.toLowerCase().includes('qwen3'));
      let prompt = msg.fallbackPrompt;
      if (llmInstance.tokenizer?.apply_chat_template) {
        try {
          prompt = llmInstance.tokenizer.apply_chat_template(
            msg.messages,
            isQwen3
              ? { tokenize: false, add_generation_prompt: true, enable_thinking: false }
              : { tokenize: false, add_generation_prompt: true },
          );
        } catch {
          prompt = msg.fallbackPrompt;
        }
      }

      let accumulated = '';
      const streamer = llmInstance.tokenizer
        ? new TextStreamer(llmInstance.tokenizer as never, {
            skip_prompt: true,
            skip_special_tokens: true,
            callback_function: (chunk: string) => {
              accumulated += chunk;
              const cleaned = cleanGeneratedText(accumulated);
              if (cleaned) {
                self.postMessage({ id: msg.id, type: 'token', text: cleaned });
              }
            },
          })
        : undefined;

      const useSampling = msg.doSample ?? true;
      const output = await llmInstance(prompt, {
        max_new_tokens: msg.maxNewTokens ?? 84,
        do_sample: useSampling,
        ...(useSampling
          ? {
              temperature: msg.temperature ?? 0.72,
              top_p: msg.topP ?? 0.9,
            }
          : {}),
        repetition_penalty: msg.repetitionPenalty ?? 1.12,
        return_full_text: false,
        streamer,
      });

      const rawOut = output?.[0]?.generated_text;
      const finalRaw = typeof rawOut === 'string' && rawOut.trim() ? rawOut : accumulated;
      const cleaned = cleanGeneratedText(finalRaw).slice(0, 360);
      if (!cleaned) {
        throw new Error('No se generó texto local.');
      }
      self.postMessage({ id: msg.id, type: 'done', result: { text: cleaned } });
      return;
    }

    if (msg.type === 'unload_llm') {
      if (llmInstance?.dispose) {
        await llmInstance.dispose().catch(() => undefined);
      }
      llmInstance = null;
      llmDeviceUsed = null;
      llmDtypeUsed = null;
      llmModelLoadedId = null;
      self.postMessage({ id: msg.id, type: 'done', result: {} });
      return;
    }

    if (msg.type === 'load_stt') {
      if (sttInstance && sttModelLoadedId) {
        self.postMessage({ id: msg.id, type: 'done', result: { modelId: sttModelLoadedId } });
        return;
      }
      self.postMessage({
        id: msg.id,
        type: 'progress',
        percent: 2,
        label: 'Iniciando oído local Whisper Base…',
      });
      try {
        const pipe = await pipeline('automatic-speech-recognition', PRIMARY_STT_MODEL_ID, {
          dtype: 'q8',
          device: 'wasm',
          progress_callback: (info: { status?: string; progress?: number; file?: string }) =>
            postProgress(msg.id, info, 'Descargando Whisper Base'),
        });
        sttInstance = pipe as unknown as AsrPipeline;
        sttModelLoadedId = PRIMARY_STT_MODEL_ID;
      } catch {
        self.postMessage({
          id: msg.id,
          type: 'progress',
          percent: 10,
          label: 'Cambiando a Whisper Tiny ligero…',
        });
        const pipe = await pipeline('automatic-speech-recognition', FALLBACK_STT_MODEL_ID, {
          dtype: 'q8',
          device: 'wasm',
          progress_callback: (info: { status?: string; progress?: number; file?: string }) =>
            postProgress(msg.id, info, 'Descargando Whisper Tiny'),
        });
        sttInstance = pipe as unknown as AsrPipeline;
        sttModelLoadedId = FALLBACK_STT_MODEL_ID;
      }
      self.postMessage({
        id: msg.id,
        type: 'progress',
        percent: 100,
        label:
          sttModelLoadedId === PRIMARY_STT_MODEL_ID
            ? 'Whisper Base listo'
            : 'Whisper Tiny listo',
      });
      self.postMessage({ id: msg.id, type: 'done', result: { modelId: sttModelLoadedId } });
      return;
    }

    if (msg.type === 'transcribe_stt') {
      if (!sttInstance) {
        throw new Error('Whisper local no está cargado.');
      }
      const res = await sttInstance(msg.audio, {
        language: 'spanish',
        task: 'transcribe',
        chunk_length_s: 20,
        stride_length_s: 4,
      });
      self.postMessage({
        id: msg.id,
        type: 'done',
        result: { text: (res?.text ?? '').trim() },
      });
      return;
    }

    if (msg.type === 'unload_stt') {
      if (sttInstance?.dispose) {
        await sttInstance.dispose().catch(() => undefined);
      }
      sttInstance = null;
      sttModelLoadedId = null;
      self.postMessage({ id: msg.id, type: 'done', result: {} });
    }
  } catch (err) {
    const raw = err instanceof Error ? err.message : String(err);
    const lower = raw.toLowerCase();
    let friendly = raw.slice(0, 180);
    if (
      lower.includes('failed to fetch') ||
      lower.includes('networkerror') ||
      lower.includes('load failed') ||
      lower.includes('network')
    ) {
      friendly =
        'No se pudo descargar el modelo desde Hugging Face. Revisa tu conexión a internet en el teléfono e inténtalo de nuevo.';
    } else if (lower.includes('out of memory') || lower.includes('oom') || lower.includes('abort')) {
      friendly =
        'Memoria RAM insuficiente en el dispositivo para cargar Qwen3 0.6B. Cierra otras apps e inténtalo de nuevo.';
    }
    self.postMessage({ id: msg.id, type: 'error', error: friendly });
  }
});
