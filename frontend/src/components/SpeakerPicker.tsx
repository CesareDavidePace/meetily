"use client";

import { ReactNode } from 'react';
import { Check } from 'lucide-react';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import { speakerColorClass } from '@/lib/speakers';

export interface SpeakerOption {
  id: string;
  label: string;
  /** Heard in this meeting (listed first) or only in the voice library. */
  inMeeting: boolean;
}

interface SpeakerPickerProps {
  options: SpeakerOption[];
  currentId?: string;
  onSelect: (option: SpeakerOption | null) => void;
  children: ReactNode;
}

/** Menu to correct who said a transcript line. */
export function SpeakerPicker({ options, currentId, onSelect, children }: SpeakerPickerProps) {
  const inMeeting = options.filter(o => o.inMeeting);
  const library = options.filter(o => !o.inMeeting);

  const item = (option: SpeakerOption) => (
    <DropdownMenuItem key={option.id} onSelect={() => onSelect(option)}>
      <span className={`flex-1 ${speakerColorClass(option.id)}`}>{option.label}</span>
      {option.id === currentId && <Check className="h-4 w-4" />}
    </DropdownMenuItem>
  );

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>{children}</DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="max-h-80 overflow-y-auto">
        <DropdownMenuLabel className="text-xs text-gray-500">Who said this?</DropdownMenuLabel>
        {inMeeting.map(item)}
        {library.length > 0 && (
          <>
            <DropdownMenuSeparator />
            <DropdownMenuLabel className="text-xs text-gray-500">Other known voices</DropdownMenuLabel>
            {library.map(item)}
          </>
        )}
        <DropdownMenuSeparator />
        <DropdownMenuItem onSelect={() => onSelect(null)} className="text-gray-500">
          Unknown speaker
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
