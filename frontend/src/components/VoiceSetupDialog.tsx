"use client";

import { useEffect, useState } from 'react';
import { listen } from '@tauri-apps/api/event';
import { toast } from 'sonner';
import { CheckCircle2, Download, Loader2, Mic } from 'lucide-react';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Progress } from '@/components/ui/progress';
import { useRecordingState } from '@/contexts/RecordingStateContext';
import { SpeakerModelStatus, speakerService } from '@/lib/speakers';

const RECORD_SECONDS = 15;

const READING_TEXT =
  'Ciao, questa è la mia voce. La registro una volta sola, così Meetily mi riconosce ' +
  'nelle prossime riunioni. Oggi parlerò di progetti, scadenze e idee, con il mio tono ' +
  'di sempre, senza fretta e con calma, come farei durante una normale chiamata di lavoro.';

type Phase = 'intro' | 'recording' | 'processing' | 'done';

interface VoiceSetupDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onDone?: () => void;
}

/** Record the user's voice once so they are recognised in every meeting. */
export function VoiceSetupDialog({ open, onOpenChange, onDone }: VoiceSetupDialogProps) {
  const { isRecording } = useRecordingState();
  const [phase, setPhase] = useState<Phase>('intro');
  const [name, setName] = useState('');
  const [model, setModel] = useState<SpeakerModelStatus | null>(null);
  const [downloadPercent, setDownloadPercent] = useState<number | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const [level, setLevel] = useState(0);

  useEffect(() => {
    if (!open) return;
    setPhase('intro');
    setElapsed(0);
    speakerService.modelStatus().then(setModel).catch(() => setModel(null));
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const unlisteners = [
      listen<{ elapsed: number; level: number }>('speaker-enroll-progress', e => {
        setElapsed(e.payload.elapsed);
        setLevel(e.payload.level);
      }),
      listen<{ percent: number }>('speaker-model-download-progress', e =>
        setDownloadPercent(e.payload.percent)
      ),
    ];
    return () => {
      unlisteners.forEach(p => p.then(unlisten => unlisten()));
    };
  }, [open]);

  const downloadModel = async () => {
    setDownloadPercent(0);
    try {
      await speakerService.downloadModel();
      setModel(await speakerService.modelStatus());
    } catch (error) {
      toast.error('Voice model download failed', { description: String(error) });
    } finally {
      setDownloadPercent(null);
    }
  };

  const record = async () => {
    setPhase('recording');
    setElapsed(0);
    try {
      const promise = speakerService.enrollSelf(name, RECORD_SECONDS);
      // Processing starts once the recording window has elapsed.
      const timer = setTimeout(() => setPhase('processing'), RECORD_SECONDS * 1000);
      await promise;
      clearTimeout(timer);
      setPhase('done');
      onDone?.();
    } catch (error) {
      setPhase('intro');
      toast.error('Voice setup failed', { description: String(error) });
    }
  };

  const busy = phase === 'recording' || phase === 'processing' || downloadPercent !== null;

  return (
    <Dialog open={open} onOpenChange={next => !busy && onOpenChange(next)}>
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>Set up your voice</DialogTitle>
          <DialogDescription>
            Read a short text aloud once so Meetily recognises you in every meeting. Your voice
            print is stored only on this device.
          </DialogDescription>
        </DialogHeader>

        {model && !model.downloaded ? (
          <div className="space-y-3 text-sm text-gray-700">
            <p>
              First, install the voice model ({Math.round(model.size_bytes / 1_000_000)} MB). It
              runs locally and also tells the other participants apart.
            </p>
            <Button onClick={downloadModel} disabled={busy}>
              {downloadPercent !== null ? (
                <><Loader2 className="mr-2 h-4 w-4 animate-spin" />Downloading {downloadPercent}%</>
              ) : (
                <><Download className="mr-2 h-4 w-4" />Download voice model</>
              )}
            </Button>
          </div>
        ) : phase === 'done' ? (
          <div className="flex items-center gap-3 py-4 text-sm text-gray-700">
            <CheckCircle2 className="h-6 w-6 text-green-600" />
            <p>Done. Your lines will be labelled {name.trim() ? <b>{name.trim()}</b> : 'as you'} from the next recording.</p>
          </div>
        ) : (
          <div className="space-y-4">
            {phase === 'intro' && (
              <Input
                value={name}
                onChange={e => setName(e.target.value)}
                placeholder="Your name (optional)"
              />
            )}
            <div className="rounded-md border bg-gray-50 p-3">
              <p className="mb-1 text-xs font-medium text-gray-500">
                {phase === 'intro'
                  ? 'Press Start, then read this aloud in your normal voice (any language works):'
                  : 'Read aloud:'}
              </p>
              <p className="text-base leading-relaxed text-gray-800">{READING_TEXT}</p>
            </div>
            {phase !== 'intro' && (
              <div className="space-y-2">
                <Progress value={Math.min(100, (elapsed / RECORD_SECONDS) * 100)} />
                <div className="flex items-center gap-2 text-xs text-gray-500">
                  <Mic className="h-4 w-4" />
                  <div className="h-2 flex-1 overflow-hidden rounded bg-gray-200">
                    <div
                      className="h-full bg-green-500 transition-all duration-100"
                      style={{ width: `${Math.round(level * 100)}%` }}
                    />
                  </div>
                  <span className="w-28 text-right">
                    {phase === 'processing' ? 'Analysing…' : `${Math.ceil(RECORD_SECONDS - elapsed)} s left`}
                  </span>
                </div>
              </div>
            )}
          </div>
        )}

        <DialogFooter>
          {phase === 'done' ? (
            <Button onClick={() => onOpenChange(false)}>Close</Button>
          ) : (
            <>
              <Button variant="ghost" onClick={() => onOpenChange(false)} disabled={busy}>
                Later
              </Button>
              <Button
                onClick={record}
                disabled={busy || !model?.downloaded || isRecording}
                title={isRecording ? 'Stop the recording first' : undefined}
              >
                {phase === 'recording' || phase === 'processing' ? (
                  <><Loader2 className="mr-2 h-4 w-4 animate-spin" />{phase === 'recording' ? 'Listening…' : 'Analysing…'}</>
                ) : (
                  <><Mic className="mr-2 h-4 w-4" />Start</>
                )}
              </Button>
            </>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

const PROMPT_DISMISSED_KEY = 'meetily.voiceSetupPromptDismissed';

/**
 * Asks once, on the home screen, to set up the user's voice when it is not
 * known yet. "Later" is remembered; the setup stays available from Speakers.
 */
export function VoiceSetupPrompt() {
  const { isRecording } = useRecordingState();
  const [open, setOpen] = useState(false);

  useEffect(() => {
    if (isRecording || localStorage.getItem(PROMPT_DISMISSED_KEY)) return;
    let cancelled = false;
    speakerService
      .hasSelfVoice()
      .then(hasVoice => {
        if (!cancelled && !hasVoice) setOpen(true);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [isRecording]);

  return (
    <VoiceSetupDialog
      open={open}
      onOpenChange={next => {
        setOpen(next);
        if (!next) localStorage.setItem(PROMPT_DISMISSED_KEY, '1');
      }}
    />
  );
}
