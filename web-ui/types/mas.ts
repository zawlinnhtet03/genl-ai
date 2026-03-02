export type TechnicalLevel = "beginner" | "intermediate" | "expert";
export type NewsletterLength = "short" | "medium" | "long";
export type CitationMode = "per_sentence" | "per_item";
export type Tone = "professional" | "informal";

export interface NewsletterFormInput {
  email: string;
  role: string;
  industry: string;
  topic: string;
  dateStart: string;
  dateEnd: string;
  length: NewsletterLength;
  technicalLevel: TechnicalLevel;
  tone: Tone;
  citationMode: CitationMode;
  preferredSources: string[];
  extraInstructions: string;
}

export interface NewsletterProfilePayload {
  email: string;
  technical_level: TechnicalLevel;
  preferred_sources: string[];
  detailed_request: string;
}

export interface MasSubmissionPayload {
  profile: NewsletterProfilePayload;
  detailed_request: string;
  current_date: string;
}
