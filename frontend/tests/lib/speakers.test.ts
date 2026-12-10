import { describe, expect, test } from 'bun:test';
import { speakerColorClass, speakerLabelOf, withSpeakerPrefix } from '../../src/lib/speakers';

describe('speaker labels', () => {
  test('prefers the identified speaker label', () => {
    expect(speakerLabelOf({ speaker: 'system', speaker_label: 'Marco' })).toBe('Marco');
  });

  test('falls back to the audio source', () => {
    expect(speakerLabelOf({ speaker: 'mic' })).toBe('Me');
    expect(speakerLabelOf({ speaker: 'system' })).toBe('Others');
    expect(speakerLabelOf({})).toBeUndefined();
  });

  test('prefixes transcript lines only when a speaker is known', () => {
    expect(withSpeakerPrefix({ text: 'Ciao', speaker_label: 'Speaker 2' })).toBe('Speaker 2: Ciao');
    expect(withSpeakerPrefix({ text: 'Ciao' })).toBe('Ciao');
  });

  test('assigns stable colors per speaker', () => {
    expect(speakerColorClass('speaker-a')).toBe(speakerColorClass('speaker-a'));
    expect(speakerColorClass(undefined)).toBe('text-gray-600');
  });
});
