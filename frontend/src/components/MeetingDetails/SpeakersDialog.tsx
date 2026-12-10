"use client";

import { useCallback, useEffect, useRef, useState } from 'react';
import { listen } from '@tauri-apps/api/event';
import { toast } from 'sonner';
import { Download, Loader2, Mic, Play, ScanFace, Sparkles, Square, Trash2, UserCheck } from 'lucide-react';
import { VoiceSetupDialog } from '@/components/VoiceSetupDialog';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import {
  MeetingSpeaker,
  NameSuggestionResult,
  SpeakerModelStatus,
  speakerColorClass,
  speakerService,
} from '@/lib/speakers';

interface SpeakersDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  meetingId: string;
  hasRecording: boolean;
  onSpeakersChanged?: () => Promise<void>;
}

/** Name the speakers of a meeting and (re)identify them from the recording. */
export function SpeakersDialog({
  open,
  onOpenChange,
  meetingId,
  hasRecording,
  onSpeakersChanged,
}: SpeakersDialogProps) {
  const [speakers, setSpeakers] = useState<MeetingSpeaker[]>([]);
  const [names, setNames] = useState<Record<string, string>>({});
  const [model, setModel] = useState<SpeakerModelStatus | null>(null);
  const [downloadPercent, setDownloadPercent] = useState<number | null>(null);
  const [identifyPercent, setIdentifyPercent] = useState<number | null>(null);
  const [playingId, setPlayingId] = useState<string | null>(null);
  const [voiceSetupOpen, setVoiceSetupOpen] = useState(false);
  const [suggesting, setSuggesting] = useState(false);
  const [suggestions, setSuggestions] = useState<NameSuggestionResult | null>(null);

  useEffect(() => {
    if (!open) setSuggestions(null);
  }, [open]);

  const suggestNames = async () => {
    setSuggesting(true);
    try {
      const result = await speakerService.suggestNames(meetingId);
      setSuggestions(result);
      if (result.suggestions.length === 0) {
        toast.info('No names found in the transcript', {
          description: result.ai_used
            ? 'Nobody introduces themselves or is called by name.'
            : 'Only self-introductions were checked: configure a summary model for better suggestions.',
        });
      }
    } catch (error) {
      toast.error('Could not suggest names', { description: String(error) });
    } finally {
      setSuggesting(false);
    }
  };

  const acceptSuggestion = async (speaker: MeetingSpeaker, name: string) => {
    try {
      await speakerService.rename(speaker.speaker_id, name);
      setSuggestions(prev =>
        prev && { ...prev, suggestions: prev.suggestions.filter(s => s.speaker_id !== speaker.speaker_id) }
      );
      await changed();
    } catch (error) {
      toast.error('Could not rename speaker', { description: String(error) });
    }
  };
  const hasSelf = speakers.some(s => s.is_self);
  const audioRef = useRef<{ audio: HTMLAudioElement; url: string } | null>(null);

  const stopPlayback = useCallback(() => {
    if (audioRef.current) {
      audioRef.current.audio.pause();
      URL.revokeObjectURL(audioRef.current.url);
      audioRef.current = null;
    }
    setPlayingId(null);
  }, []);

  useEffect(() => {
    if (!open) stopPlayback();
    return stopPlayback;
  }, [open, stopPlayback]);

  const play = async (speaker: MeetingSpeaker) => {
    if (playingId === speaker.speaker_id) {
      stopPlayback();
      return;
    }
    stopPlayback();
    if (speaker.sample_start == null || speaker.sample_end == null) return;
    setPlayingId(speaker.speaker_id);
    try {
      const wav = await speakerService.getClip(meetingId, speaker.sample_start, speaker.sample_end);
      const url = URL.createObjectURL(new Blob([wav], { type: 'audio/wav' }));
      const audio = new Audio(url);
      audio.onended = stopPlayback;
      audioRef.current = { audio, url };
      await audio.play();
    } catch (error) {
      stopPlayback();
      toast.error('Could not play this sample', { description: String(error) });
    }
  };

  const load = useCallback(async () => {
    try {
      const [list, status] = await Promise.all([
        speakerService.meetingSpeakers(meetingId),
        speakerService.modelStatus(),
      ]);
      setSpeakers(list);
      setNames(Object.fromEntries(list.map(s => [s.speaker_id, s.name ?? ''])));
      setModel(status);
    } catch (error) {
      toast.error('Could not load speakers', { description: String(error) });
    }
  }, [meetingId]);

  useEffect(() => {
    if (open) load();
  }, [open, load]);

  useEffect(() => {
    if (!open) return;
    const unlisteners = [
      listen<{ percent: number }>('speaker-model-download-progress', e =>
        setDownloadPercent(e.payload.percent)
      ),
      listen<{ meeting_id: string; percent: number }>('speaker-identification-progress', e => {
        if (e.payload.meeting_id === meetingId) setIdentifyPercent(e.payload.percent);
      }),
    ];
    return () => {
      unlisteners.forEach(p => p.then(unlisten => unlisten()));
    };
  }, [open, meetingId]);

  const changed = useCallback(async () => {
    await load();
    await onSpeakersChanged?.();
  }, [load, onSpeakersChanged]);

  const downloadModel = async () => {
    setDownloadPercent(0);
    try {
      await speakerService.downloadModel();
      toast.success('Voice model installed');
      await load();
    } catch (error) {
      toast.error('Voice model download failed', { description: String(error) });
    } finally {
      setDownloadPercent(null);
    }
  };

  const identify = async () => {
    setIdentifyPercent(0);
    try {
      const result = await speakerService.identifyMeeting(meetingId);
      toast.success(`Found ${result.length} speaker${result.length === 1 ? '' : 's'}`);
      await changed();
    } catch (error) {
      toast.error('Speaker identification failed', { description: String(error) });
    } finally {
      setIdentifyPercent(null);
    }
  };

  const saveName = async (speaker: MeetingSpeaker) => {
    const name = (names[speaker.speaker_id] ?? '').trim();
    if (name === (speaker.name ?? '')) return;
    try {
      await speakerService.rename(speaker.speaker_id, name);
      await changed();
    } catch (error) {
      toast.error('Could not rename speaker', { description: String(error) });
    }
  };

  const forget = async (speaker: MeetingSpeaker) => {
    const confirmed = window.confirm(
      `Forget the voice "${speaker.label}"? Its lines in all meetings lose the speaker name.`
    );
    if (!confirmed) return;
    try {
      await speakerService.deleteProfile(speaker.speaker_id);
      await changed();
    } catch (error) {
      toast.error('Could not delete voice profile', { description: String(error) });
    }
  };

  const markSelf = async (speaker: MeetingSpeaker) => {
    try {
      await speakerService.setSelf(speaker.speaker_id);
      await changed();
    } catch (error) {
      toast.error('Could not update speaker', { description: String(error) });
    }
  };

  const busy = downloadPercent !== null || identifyPercent !== null;

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>Speakers</DialogTitle>
          <DialogDescription>
            Press ▶ to hear each voice, then name it once: Meetily recognises it in future
            meetings. Mark your own voice with the person icon. Voice prints stay on this device;
            giving two voices the same name merges them.
          </DialogDescription>
        </DialogHeader>

        {model && !model.downloaded && (
          <div className="rounded-md border border-blue-200 bg-blue-50 p-3 text-sm text-gray-700">
            <p className="mb-2">
              Install the voice model ({Math.round(model.size_bytes / 1_000_000)} MB) to tell
              speakers apart and recognise people across meetings. Without it, the transcript
              only separates you (microphone) from others (system audio).
            </p>
            <Button size="sm" onClick={downloadModel} disabled={busy}>
              {downloadPercent !== null ? (
                <><Loader2 className="mr-2 h-4 w-4 animate-spin" />Downloading {downloadPercent}%</>
              ) : (
                <><Download className="mr-2 h-4 w-4" />Download voice model</>
              )}
            </Button>
          </div>
        )}

        <div className="space-y-2 max-h-96 overflow-y-auto">
          {speakers.length === 0 ? (
            <p className="text-sm text-gray-500">
              No speakers identified in this meeting yet.
              {model?.downloaded && hasRecording && ' Run identification to find them.'}
            </p>
          ) : (
            speakers.map(speaker => (
              <div key={speaker.speaker_id} className="rounded-md border border-gray-100 p-2">
                <div className="flex items-center gap-2">
                  <Button
                    size="sm"
                    variant="outline"
                    className="h-8 w-8 shrink-0 p-0"
                    title={playingId === speaker.speaker_id ? 'Stop' : 'Listen to this speaker'}
                    disabled={!hasRecording || speaker.sample_start == null}
                    onClick={() => play(speaker)}
                  >
                    {playingId === speaker.speaker_id ? <Square className="h-3 w-3" /> : <Play className="h-3 w-3" />}
                  </Button>
                  <span className={`w-24 shrink-0 truncate text-xs font-semibold ${speakerColorClass(speaker.speaker_id)}`}>
                    {speaker.label}
                  </span>
                  <Input
                    value={names[speaker.speaker_id] ?? ''}
                    placeholder={speaker.is_self ? 'Your name' : 'Name this speaker'}
                    onChange={e => setNames(prev => ({ ...prev, [speaker.speaker_id]: e.target.value }))}
                    onBlur={() => saveName(speaker)}
                    onKeyDown={e => {
                      if (e.key === 'Enter') (e.target as HTMLInputElement).blur();
                    }}
                    className="h-8"
                  />
                  <Button
                    size="sm"
                    variant={speaker.is_self ? 'secondary' : 'ghost'}
                    className="h-8 shrink-0 px-2"
                    title={speaker.is_self ? 'This is you' : 'This is me'}
                    disabled={speaker.is_self || !speaker.has_profile}
                    onClick={() => markSelf(speaker)}
                  >
                    <UserCheck className="h-4 w-4" />
                  </Button>
                  <Button
                    size="sm"
                    variant="ghost"
                    className="h-8 shrink-0 px-2 text-gray-400 hover:text-red-600"
                    title="Forget this voice"
                    onClick={() => forget(speaker)}
                  >
                    <Trash2 className="h-4 w-4" />
                  </Button>
                </div>
                {(() => {
                  const suggestion = !speaker.name
                    ? suggestions?.suggestions.find(s => s.speaker_id === speaker.speaker_id)
                    : undefined;
                  if (!suggestion) return null;
                  return (
                    <div className="mt-2 ml-10 flex items-start gap-2 rounded bg-amber-50 px-2 py-1.5 text-xs text-gray-700">
                      <Sparkles className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600" />
                      <div className="flex-1">
                        Probably <b>{suggestion.name}</b>
                        <span className="text-gray-500"> ({suggestion.confidence})</span>
                        {suggestion.evidence && (
                          <span className="block italic text-gray-500">“{suggestion.evidence}”</span>
                        )}
                      </div>
                      <Button size="sm" variant="outline" className="h-6 px-2 text-xs" onClick={() => acceptSuggestion(speaker, suggestion.name)}>
                        Accept
                      </Button>
                    </div>
                  );
                })()}
                {speaker.sample_text && (
                  <p className="mt-1 pl-10 text-xs italic text-gray-500 line-clamp-2">
                    “{speaker.sample_text}” · {speaker.segment_count} line{speaker.segment_count === 1 ? '' : 's'}
                  </p>
                )}
              </div>
            ))
          )}
        </div>

        {speakers.some(s => !s.name && !s.is_self) && (
          <div className="flex items-center justify-between border-t pt-3">
            <p className="text-xs text-gray-500 pr-4">
              Find names people say in the meeting (“sono Giulia”, “Marco, tu cosa ne pensi?”).
              Uses your summary model, so the transcript is sent wherever it runs.
              {suggestions && !suggestions.ai_used && ' Summary model unavailable: only self-introductions were checked.'}
            </p>
            <Button size="sm" variant="outline" onClick={suggestNames} disabled={busy || suggesting}>
              {suggesting ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : <Sparkles className="mr-2 h-4 w-4" />}
              Suggest names
            </Button>
          </div>
        )}

        {model?.downloaded && (
          <div className="flex items-center justify-between border-t pt-3">
            <p className="text-xs text-gray-500 pr-4">
              {hasSelf
                ? 'Re-record your voice if Meetily confuses you with someone else.'
                : 'Record your voice once so Meetily always recognises you.'}
            </p>
            <Button size="sm" variant="outline" onClick={() => setVoiceSetupOpen(true)} disabled={busy}>
              <Mic className="mr-2 h-4 w-4" />
              {hasSelf ? 'Re-record my voice' : 'Set up my voice'}
            </Button>
          </div>
        )}

        {model?.downloaded && hasRecording && (
          <div className="flex items-center justify-between border-t pt-3">
            <p className="text-xs text-gray-500 pr-4">
              Re-analyse the recording to identify or correct speakers.
            </p>
            <Button size="sm" variant="outline" onClick={identify} disabled={busy}>
              {identifyPercent !== null ? (
                <><Loader2 className="mr-2 h-4 w-4 animate-spin" />{identifyPercent}%</>
              ) : (
                <><ScanFace className="mr-2 h-4 w-4" />Identify speakers</>
              )}
            </Button>
          </div>
        )}
      </DialogContent>
      <VoiceSetupDialog open={voiceSetupOpen} onOpenChange={setVoiceSetupOpen} onDone={load} />
    </Dialog>
  );
}
