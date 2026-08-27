"""Extraction via the Gemini Developer API free tier (ai.google.dev) — no GCP billing
account required, unlike Cloud STT/Vertex. Structured JSON output constrains the
model to the F2/F3/F4 shape instead of parsing free text.
"""

import json

from google import genai
from google.genai import types

from app.config import settings
from app.extraction.base import ExtractionProvider
from app.extraction.wire import WireExtractionResult, format_transcript, resolve_timestamp
from app.schemas import ExtractionResult, NextStep, Objection, TranscriptSegment

EXTRACTION_PROMPT = """You are analyzing a sales call transcript for a real-estate \
brokerage sales manager. Extract exactly three things:

1. summary: under 150 words. What the customer wants, budget signals, timeline, \
   and current state of the deal.
2. next_steps: what the rep committed to and by when. Only include commitments \
   actually stated on the call — do not infer ones that weren't said. If the rep \
   states a commitment and the customer separately acknowledges or restates it \
   (e.g. rep says "I'll send the offer letter tomorrow", customer says "I'll look \
   out for it"), that is ONE next step, not two — extract it once, attributed to \
   whoever owns the action.
3. objections: only from these three categories: price, timing, competitor. Quote \
   the customer's own words, don't paraphrase. Skip anything that doesn't clearly \
   fit one of the three categories. If the customer raises the same underlying \
   concern more than once in the call, even in different words (e.g. restating a \
   price concern after first mentioning it), that is ONE objection, not two — pick \
   the clearest quote and extract it once.

Before finalizing, check your own next_steps and objections lists: if two entries \
describe the same underlying commitment or the same underlying concern, merge them \
into one. A manager reviewing this expects each real thing that happened on the \
call to appear exactly once, not fragmented across near-duplicate entries.

For every next step and objection, set source_segment_index to the index of the \
transcript segment (shown in brackets below) it came from. Use null if you can't \
tie it to one segment.

Transcript:
{transcript}
"""


class GeminiExtractor(ExtractionProvider):
    def __init__(self) -> None:
        if not settings.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Get a free key at https://ai.google.dev "
                "and put it in server/.env (see .env.example)."
            )
        self._client = genai.Client(api_key=settings.gemini_api_key)

    def extract(self, transcript: list[TranscriptSegment]) -> ExtractionResult:
        prompt = EXTRACTION_PROMPT.format(transcript=format_transcript(transcript))
        response = self._client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=WireExtractionResult,
            ),
        )

        wire = response.parsed
        if wire is None:
            wire = WireExtractionResult.model_validate(json.loads(response.text))

        return ExtractionResult(
            summary=wire.summary,
            next_steps=[
                NextStep(
                    description=ns.description,
                    owner=ns.owner,
                    due=ns.due,
                    source_timestamp=resolve_timestamp(ns.source_segment_index, transcript),
                    confidence=ns.confidence,
                )
                for ns in wire.next_steps
            ],
            objections=[
                Objection(
                    category=obj.category,
                    quote=obj.quote,
                    source_timestamp=resolve_timestamp(obj.source_segment_index, transcript),
                    confidence=obj.confidence,
                )
                for obj in wire.objections
            ],
        )
