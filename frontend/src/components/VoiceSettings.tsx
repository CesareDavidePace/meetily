"use client";

import { useCallback, useEffect, useState } from 'react';
import { listen } from '@tauri-apps/api/event';
import { toast } from 'sonner';
import { Download, Loader2, Mic, Trash2, UserCheck } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Switch } from '@/components/ui/switch';
import { VoiceSetupDialog } from '@/components/VoiceSetupDialog';
import {
  SpeakerModelStatus,
  SpeakerPreferences,
  VoiceProfile,
  speakerColorClass,
  speakerService,
} from '@/lib/speakers';

/** Settings tab: voice model, the user's voice, privacy and the voice library. */
export function VoiceSettings() {
  const [model, setModel] = useState<SpeakerModelStatus | null>(null);
  const [preferences, setPreferences] = useState<SpeakerPreferences | null>(null);
  const [profiles, setProfiles] = useState<VoiceProfile[]>([]);
  const [names, setNames] = useState<Record<string, string>>({});
  const [downloadPercent, setDownloadPercent] = useState<number | null>(null);
  const [voiceSetupOpen, setVoiceSetupOpen] = useState(false);

  const load = useCallback(async () => {
    try {
      const [status, prefs, list] = await Promise.all([
        speakerService.modelStatus(),
        speakerService.getPreferences(),
        speakerService.listProfiles(),
      ]);
      setModel(status);
      setPreferences(prefs);
      setProfiles(list);
      setNames(Object.fromEntries(list.map(p => [p.id, p.name ?? ''])));
    } catch (error) {
      toast.error('Could not load voice settings', { description: String(error) });
    }
  }, []);

  useEffect(() => {
    load();
    const unlisten = listen<{ percent: number }>('speaker-model-download-progress', e =>
      setDownloadPercent(e.payload.percent)
    );
    return () => {
      unlisten.then(u => u());
    };
  }, [load]);

  const run = async (action: () => Promise<unknown>, failure: string) => {
    try {
      await action();
    } catch (error) {
      toast.error(failure, { description: String(error) });
    }
    await load();
  };

  const downloadModel = async () => {
    setDownloadPercent(0);
    await run(speakerService.downloadModel, 'Voice model download failed');
    setDownloadPercent(null);
  };

  const deleteModel = () => {
    if (!window.confirm('Remove the voice model? Speakers will no longer be identified until you download it again.')) return;
    run(speakerService.deleteModel, 'Could not remove the voice model');
  };

  const toggleUnnamed = (value: boolean) => {
    if (!preferences) return;
    const next = { ...preferences, recognise_unnamed_voices: value };
    setPreferences(next);
    run(() => speakerService.setPreferences(next), 'Could not save preferences');
  };

  const forgetUnnamed = () => {
    if (!window.confirm('Forget the voices of everyone you have not named? Their lines stay grouped, but they will no longer be recognised.')) return;
    run(async () => {
      const count = await speakerService.forgetUnnamed();
      toast.success(`Forgot ${count} unnamed voice${count === 1 ? '' : 's'}`);
    }, 'Could not forget unnamed voices');
  };

  const deleteAll = () => {
    if (!window.confirm('Delete all voice data, including your own voice and every name? Transcripts are kept.')) return;
    run(async () => {
      await speakerService.deleteAllVoiceData();
      toast.success('All voice data deleted');
    }, 'Could not delete voice data');
  };

  const saveName = (profile: VoiceProfile) => {
    const name = (names[profile.id] ?? '').trim();
    if (name === (profile.name ?? '')) return;
    run(() => speakerService.rename(profile.id, name), 'Could not rename voice');
  };

  const named = profiles.filter(p => p.name || p.is_self);
  const unnamedCount = profiles.length - named.length;
  const hasSelf = profiles.some(p => p.is_self && p.has_voice_print);

  return (
    <div className="space-y-6">
      <div>
        <h3 className="text-lg font-semibold mb-4">Voices</h3>
        <p className="text-sm text-gray-600 mb-6">
          Meetily can tell speakers apart and recognise people you have named in later meetings.
          Voice prints are biometric data: they are computed and stored only on this device.
        </p>
      </div>

      {/* Voice model */}
      <div className="flex items-center justify-between p-4 border rounded-lg">
        <div className="flex-1 pr-4">
          <div className="font-medium">Voice model</div>
          <div className="text-sm text-gray-600">
            {model?.downloaded
              ? 'Installed. Speakers are identified on this device.'
              : `Not installed (${Math.round((model?.size_bytes ?? 0) / 1_000_000)} MB). Without it, transcripts only separate your microphone from system audio.`}
          </div>
        </div>
        {model?.downloaded ? (
          <Button variant="outline" size="sm" onClick={deleteModel}>Remove</Button>
        ) : (
          <Button size="sm" onClick={downloadModel} disabled={downloadPercent !== null}>
            {downloadPercent !== null ? (
              <><Loader2 className="mr-2 h-4 w-4 animate-spin" />{downloadPercent}%</>
            ) : (
              <><Download className="mr-2 h-4 w-4" />Download</>
            )}
          </Button>
        )}
      </div>

      {/* The user's own voice */}
      <div className="flex items-center justify-between p-4 border rounded-lg">
        <div className="flex-1 pr-4">
          <div className="font-medium">Your voice</div>
          <div className="text-sm text-gray-600">
            {hasSelf
              ? 'Set up. You are recognised in every meeting.'
              : 'Read a short text once so Meetily recognises you from the first meeting.'}
          </div>
        </div>
        <Button variant="outline" size="sm" onClick={() => setVoiceSetupOpen(true)} disabled={!model?.downloaded}>
          <Mic className="mr-2 h-4 w-4" />
          {hasSelf ? 'Re-record' : 'Set up'}
        </Button>
      </div>

      {/* Privacy */}
      <div className="p-4 border rounded-lg space-y-4">
        <div className="flex items-center justify-between">
          <div className="flex-1 pr-4">
            <div className="font-medium">Recognise unnamed voices across meetings</div>
            <div className="text-sm text-gray-600">
              Off: only people you have named (and you) are recognised in later meetings; other
              voices are only told apart within their meeting.
            </div>
          </div>
          <Switch
            checked={preferences?.recognise_unnamed_voices ?? false}
            onCheckedChange={toggleUnnamed}
            disabled={!preferences}
          />
        </div>
        <div className="flex flex-wrap gap-2 border-t pt-4">
          <Button variant="outline" size="sm" onClick={forgetUnnamed} disabled={unnamedCount === 0}>
            Forget unnamed voices{unnamedCount > 0 ? ` (${unnamedCount})` : ''}
          </Button>
          <Button variant="outline" size="sm" className="text-red-600 hover:text-red-700" onClick={deleteAll} disabled={profiles.length === 0}>
            <Trash2 className="mr-2 h-4 w-4" />
            Delete all voice data
          </Button>
        </div>
      </div>

      {/* Voice library */}
      <div className="p-4 border rounded-lg">
        <div className="font-medium mb-1">Voice library</div>
        <div className="text-sm text-gray-600 mb-4">
          People Meetily recognises. Giving two voices the same name merges them.
          {unnamedCount > 0 && ` Plus ${unnamedCount} unnamed voice${unnamedCount === 1 ? '' : 's'} you can name from a meeting's Speakers panel.`}
        </div>
        {named.length === 0 ? (
          <p className="text-sm text-gray-500">No named voices yet.</p>
        ) : (
          <div className="space-y-2">
            {named.map(profile => (
              <div key={profile.id} className="flex items-center gap-2">
                <span className={`w-2 h-2 rounded-full shrink-0 bg-current ${speakerColorClass(profile.id)}`} />
                <Input
                  className="h-8 max-w-xs"
                  value={names[profile.id] ?? ''}
                  placeholder={profile.is_self ? 'Your name' : 'Name'}
                  onChange={e => setNames(prev => ({ ...prev, [profile.id]: e.target.value }))}
                  onBlur={() => saveName(profile)}
                  onKeyDown={e => {
                    if (e.key === 'Enter') (e.target as HTMLInputElement).blur();
                  }}
                />
                <span className="text-xs text-gray-500 w-32 shrink-0">
                  {profile.is_self ? 'You · ' : ''}
                  {profile.meeting_count} meeting{profile.meeting_count === 1 ? '' : 's'}
                  {!profile.has_voice_print && ' · no voice print'}
                </span>
                <Button
                  size="sm"
                  variant={profile.is_self ? 'secondary' : 'ghost'}
                  className="h-8 px-2"
                  title={profile.is_self ? 'This is you' : 'This is me'}
                  disabled={profile.is_self || !profile.has_voice_print}
                  onClick={() => run(() => speakerService.setSelf(profile.id), 'Could not update voice')}
                >
                  <UserCheck className="h-4 w-4" />
                </Button>
                <Button
                  size="sm"
                  variant="ghost"
                  className="h-8 px-2 text-gray-400 hover:text-red-600"
                  title="Forget this voice"
                  onClick={() => {
                    if (window.confirm(`Forget ${profile.name ?? 'this voice'}? Their lines in all meetings lose the name.`)) {
                      run(() => speakerService.deleteProfile(profile.id), 'Could not delete voice');
                    }
                  }}
                >
                  <Trash2 className="h-4 w-4" />
                </Button>
              </div>
            ))}
          </div>
        )}
      </div>

      <VoiceSetupDialog open={voiceSetupOpen} onOpenChange={setVoiceSetupOpen} onDone={load} />
    </div>
  );
}
