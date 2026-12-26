import React, { useEffect, useRef, useState } from 'react';
import { Square } from 'lucide-react';

interface LiveVoiceHUDProps {
  companionName: string;
  isRecording: boolean;
  isTranscribing: boolean;
  isThinking: boolean;
  isAnalyzingVision: boolean;
  isSpeaking: boolean;
  micLevelRef: React.MutableRefObject<number>;
  speakingLevelRef: React.MutableRefObject<number>;
  onStopSpeaking: () => void;
  onStopRecording: () => void;
}

const BAR_COUNT = 17;
// Symmetrical Gaussian-like envelope so center bars move higher than outer bars
const BAR_WEIGHTS = Array.from({ length: BAR_COUNT }, (_, i) => {
  const center = (BAR_COUNT - 1) / 2;
  const dist = Math.abs(i - center) / center;
  return Math.max(0.28, 1 - dist * dist * 0.72);
});

function formatElapsed(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${m}:${String(s).padStart(2, '0')}`;
}

export const LiveVoiceHUD: React.FC<LiveVoiceHUDProps> = ({
  companionName,
  isRecording,
  isTranscribing,
  isThinking,
  isAnalyzingVision,
  isSpeaking,
  micLevelRef,
  speakingLevelRef,
  onStopSpeaking,
  onStopRecording,
}) => {
  const barRefs = useRef<Array<HTMLSpanElement | null>>([]);
  const [recSec, setRecSec] = useState(0);

  const active = isRecording || isTranscribing || isThinking || isAnalyzingVision || isSpeaking;

  useEffect(() => {
    if (!isRecording) {
      setRecSec(0);
      return;
    }
    const startedAt = Date.now();
    const id = window.setInterval(() => {
      setRecSec(Math.floor((Date.now() - startedAt) / 1000));
    }, 500);
    return () => window.clearInterval(id);
  }, [isRecording]);

  useEffect(() => {
    if (!active) return;
    let rafId = 0;
    let smoothLevel = 0;
    const heights = new Float32Array(BAR_COUNT);

    const frame = (now: number) => {
      const t = now * 0.001;
      let target = 0;
      if (isRecording) {
        // Real live microphone energy (boosted gently for crisp visual response)
        const rawMic = Math.min(1, micLevelRef.current * 4.2);
        target = rawMic > 0.04 ? rawMic : 0.14 + Math.sin(t * 5.2) * 0.05;
      } else if (isSpeaking) {
        target = Math.max(0.16, Math.min(1, speakingLevelRef.current * 1.25));
      } else if (isThinking || isTranscribing || isAnalyzingVision) {
        target = 0.24 + (Math.sin(t * 3.8) * 0.5 + 0.5) * 0.16;
      }

      smoothLevel += (target - smoothLevel) * 0.28;

      for (let i = 0; i < BAR_COUNT; i++) {
        const el = barRefs.current[i];
        if (!el) continue;
        const w = BAR_WEIGHTS[i];
        const wave =
          isThinking || isTranscribing || isAnalyzingVision
            ? 0.45 + 0.55 * (Math.sin(t * 4.4 - i * 0.48) * 0.5 + 0.5)
            : 0.42 +
              0.58 *
                Math.abs(
                  Math.sin(t * (isRecording ? 11.5 : 8.2) + i * 0.72) *
                    Math.cos(t * 3.1 - i * 0.31),
                );
        const targetH = Math.max(4, Math.min(26, 4 + smoothLevel * w * wave * 23));
        heights[i] += (targetH - heights[i]) * 0.38;
        el.style.height = `${heights[i].toFixed(1)}px`;
        el.style.opacity = String(0.55 + Math.min(0.45, smoothLevel * 0.55));
      }

      rafId = window.requestAnimationFrame(frame);
    };

    rafId = window.requestAnimationFrame(frame);
    return () => window.cancelAnimationFrame(rafId);
  }, [
    active,
    isAnalyzingVision,
    isRecording,
    isSpeaking,
    isThinking,
    isTranscribing,
    micLevelRef,
    speakingLevelRef,
  ]);

  if (!active) return null;

  const statusLabel = isRecording
    ? `Escuchando · ${formatElapsed(recSec)}`
    : isTranscribing
      ? 'Entendiendo tu voz…'
      : isAnalyzingVision
        ? `${companionName} está mirando…`
        : isThinking
          ? `${companionName} está pensando…`
          : `${companionName} está hablando`;

  const barColorClass = isRecording
    ? 'bg-[#6CE588]'
    : isSpeaking
      ? 'bg-[#F5C6D0]'
      : 'bg-white/75';

  const dotColorClass = isRecording
    ? 'bg-[#6CE588]'
    : isSpeaking
      ? 'bg-[#E87A90]'
      : 'bg-white/80';

  return (
    <div
      className="flex items-center justify-center gap-3 px-3.5 py-2 rounded-full bg-black/58 backdrop-blur-md border border-white/18 shadow-[0_8px_28px_rgba(0,0,0,0.45)] max-w-full"
      aria-live="polite"
    >
      <div className="flex items-center gap-2 shrink-0">
        <span className={`w-2 h-2 rounded-full animate-pulse ${dotColorClass}`} />
        <span className="text-[11px] font-semibold text-white/95 whitespace-nowrap tracking-wide tabular-nums">
          {statusLabel}
        </span>
      </div>

      <div className="flex items-center justify-center gap-[3px] h-7 min-w-[82px]" aria-hidden="true">
        {BAR_WEIGHTS.map((_, idx) => (
          <span
            key={idx}
            ref={(node) => {
              barRefs.current[idx] = node;
            }}
            style={{ height: '4px' }}
            className={`w-[2.5px] rounded-full transition-colors duration-200 ${barColorClass}`}
          />
        ))}
      </div>

      {(isSpeaking || isRecording) && (
        <button
          type="button"
          onClick={isRecording ? onStopRecording : onStopSpeaking}
          aria-label={isRecording ? 'Terminar de hablar' : 'Detener voz'}
          className="min-h-[28px] min-w-[28px] rounded-full bg-white/14 hover:bg-white/24 text-white flex items-center justify-center active:scale-95 transition shrink-0 cursor-pointer"
        >
          <Square className="w-2.5 h-2.5 fill-current" />
        </button>
      )}
    </div>
  );
};
