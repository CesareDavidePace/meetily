"use client";

import { Transcript, TranscriptSegmentData } from '@/types';
import { TranscriptView } from '@/components/TranscriptView';
import { VirtualizedTranscriptView } from '@/components/VirtualizedTranscriptView';
import { TranscriptButtonGroup } from './TranscriptButtonGroup';
import { useCallback, useEffect, useMemo, useState } from 'react';
import { toast } from 'sonner';
import { speakerLabelOf, speakerService } from '@/lib/speakers';
import { SpeakerOption } from '@/components/SpeakerPicker';

interface TranscriptPanelProps {
  transcripts: Transcript[];
  customPrompt: string;
  onPromptChange: (value: string) => void;
  onCopyTranscript: () => void;
  onOpenMeetingFolder: () => Promise<void>;
  isRecording: boolean;
  disableAutoScroll?: boolean;

  // Optional pagination props (when using virtualization)
  usePagination?: boolean;
  segments?: TranscriptSegmentData[];
  hasMore?: boolean;
  isLoadingMore?: boolean;
  totalCount?: number;
  loadedCount?: number;
  onLoadMore?: () => void;

  // Retranscription props
  meetingId?: string;
  meetingFolderPath?: string | null;
  onRefetchTranscripts?: () => Promise<void>;
}

export function TranscriptPanel({
  transcripts,
  customPrompt,
  onPromptChange,
  onCopyTranscript,
  onOpenMeetingFolder,
  isRecording,
  disableAutoScroll = false,
  usePagination = false,
  segments,
  hasMore,
  isLoadingMore,
  totalCount,
  loadedCount,
  onLoadMore,
  meetingId,
  meetingFolderPath,
  onRefetchTranscripts,
}: TranscriptPanelProps) {
  // Speakers offered when correcting who said a line: this meeting's speakers
  // first, then named voices from the library.
  const [speakerOptions, setSpeakerOptions] = useState<SpeakerOption[] | undefined>();
  // Local corrections, applied on top of the loaded segments until they reload.
  const [speakerOverrides, setSpeakerOverrides] = useState<Record<string, SpeakerOption | null>>({});

  // Convert transcripts to segments if pagination is not used but we want virtualization
  const baseSegments = useMemo(() => {
    if (usePagination && segments) {
      return segments;
    }
    // Convert transcripts to segments for virtualization
    return transcripts.map(t => ({
      id: t.id,
      timestamp: t.audio_start_time ?? 0,
      endTime: t.audio_end_time,
      text: t.text,
      confidence: t.confidence,
      speakerId: t.speaker_id ?? t.speaker,
      speakerLabel: speakerLabelOf(t),
    }));
  }, [transcripts, usePagination, segments]);

  useEffect(() => {
    setSpeakerOverrides({});
  }, [baseSegments]);

  useEffect(() => {
    if (!meetingId || isRecording) return;
    let cancelled = false;
    Promise.all([speakerService.meetingSpeakers(meetingId), speakerService.listProfiles()])
      .then(([meetingSpeakers, profiles]) => {
        if (cancelled) return;
        const inMeeting = new Set(meetingSpeakers.map(s => s.speaker_id));
        setSpeakerOptions([
          ...meetingSpeakers.map(s => ({ id: s.speaker_id, label: s.label, inMeeting: true })),
          ...profiles
            .filter(p => !inMeeting.has(p.id) && (p.name || p.is_self))
            .map(p => ({ id: p.id, label: p.name ?? 'Me', inMeeting: false })),
        ]);
      })
      .catch(() => setSpeakerOptions(undefined));
    return () => {
      cancelled = true;
    };
  }, [meetingId, isRecording, baseSegments]);

  const convertedSegments = useMemo(
    () =>
      baseSegments.map(segment => {
        if (!(segment.id in speakerOverrides)) return segment;
        const override = speakerOverrides[segment.id];
        return { ...segment, speakerId: override?.id, speakerLabel: override?.label };
      }),
    [baseSegments, speakerOverrides]
  );

  const changeSpeaker = useCallback(async (segmentId: string, speaker: SpeakerOption | null) => {
    setSpeakerOverrides(prev => ({ ...prev, [segmentId]: speaker }));
    try {
      await speakerService.setSegmentSpeaker(segmentId, speaker?.id ?? null);
    } catch (error) {
      setSpeakerOverrides(prev => {
        const { [segmentId]: _, ...rest } = prev;
        return rest;
      });
      toast.error('Could not change the speaker', { description: String(error) });
    }
  }, []);

  return (
    <div className="flex h-full min-w-0 w-full bg-white flex-col relative @container">
      {/* Title area */}
      <div className="p-4 border-b border-gray-200">
        <TranscriptButtonGroup
          transcriptCount={usePagination ? (totalCount ?? convertedSegments.length) : (transcripts?.length || 0)}
          onCopyTranscript={onCopyTranscript}
          onOpenMeetingFolder={onOpenMeetingFolder}
          meetingId={meetingId}
          meetingFolderPath={meetingFolderPath}
          onRefetchTranscripts={onRefetchTranscripts}
        />
      </div>

      {/* Transcript content - use virtualized view for better performance */}
      <div className="flex-1 overflow-hidden pb-4">
        <VirtualizedTranscriptView
          segments={convertedSegments}
          isRecording={isRecording}
          isPaused={false}
          isProcessing={false}
          isStopping={false}
          enableStreaming={false}
          showConfidence={true}
          disableAutoScroll={disableAutoScroll}
          hasMore={hasMore}
          isLoadingMore={isLoadingMore}
          totalCount={totalCount}
          loadedCount={loadedCount}
          onLoadMore={onLoadMore}
          speakerOptions={meetingId && !isRecording ? speakerOptions : undefined}
          onChangeSpeaker={meetingId && !isRecording ? changeSpeaker : undefined}
        />
      </div>

      {/* Custom prompt input at bottom of transcript section */}
      {!isRecording && convertedSegments.length > 0 && (
        <div className="p-1 border-t border-gray-200">
          <textarea
            placeholder="Add context for AI summary. For example people involved, meeting overview, objective etc..."
            className="w-full px-3 py-2 border border-gray-200 rounded-md text-sm focus:outline-none focus:ring-1 focus:ring-blue-500 focus:border-blue-500 bg-white shadow-sm min-h-[80px] resize-y"
            value={customPrompt}
            onChange={(e) => onPromptChange(e.target.value)}
          />
        </div>
      )}
    </div>
  );
}
