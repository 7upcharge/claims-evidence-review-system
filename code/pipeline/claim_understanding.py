from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .constants import ISSUE_TYPES, OBJECT_PARTS, UNKNOWN
from .ingestion import ClaimRecord
from .llm_provider import call_text_llm


@dataclass(frozen=True)
class ClaimUnderstanding:
    claimed_object_part: str
    claimed_issue_type: str
    claim_clarity: str
    claim_summary: str
    claimed_items: list[dict[str, str]] = field(default_factory=list)


ISSUE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("glass_shatter", ("shatter", "shattered", "smashed glass", "broken glass")),
    ("crushed_packaging", ("crushed", "caved in", "squashed", "flattened")),
    ("torn_packaging", ("torn", "ripped", "tear", "opened", "open seal")),
    ("water_damage", ("water", "wet", "soaked", "liquid", "moisture", "spill", "spilled")),
    ("broken_part", ("broken", "broke", "snapped", "detached", "loose", "not sitting", "not closing", "not working")),
    ("missing_part", ("part is missing", "piece is missing", "missing", "gone", "lost")),
    ("crack", ("crack", "cracked", "fracture", "split")),
    ("scratch", ("scratch", "scrape", "scraped", "scuff", "mark")),
    ("dent", ("dent", "dented", "ding", "bump")),
    ("stain", ("stain", "stained", "discolor")),
)

PART_PATTERNS: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "car": (
        ("front_bumper", ("front bumper", "front side", "front area", "bumper front")),
        ("rear_bumper", ("rear bumper", "back bumper", "back of the car", "back side", "rear side", "tapped from behind")),
        ("side_mirror", ("side mirror", "mirror")),
        ("windshield", ("windshield", "front glass", "windscreen")),
        ("headlight", ("headlight", "head lamp", "front light")),
        ("taillight", ("taillight", "tail light", "rear light")),
        ("quarter_panel", ("quarter panel",)),
        ("fender", ("fender",)),
        ("hood", ("hood", "bonnet", "top panel")),
        ("door", ("door", "door panel", "side panel")),
        ("body", ("body", "side of my car")),
    ),
    "laptop": (
        ("screen", ("screen", "display")),
        ("keyboard", ("keyboard", "keys", "keycap", "key cap")),
        ("trackpad", ("trackpad", "touchpad")),
        ("hinge", ("hinge",)),
        ("corner", ("corner", "edge")),
        ("port", ("port", "usb", "charging")),
        ("lid", ("lid", "top cover")),
        ("base", ("base", "bottom")),
        ("body", ("body", "chassis", "case")),
    ),
    "package": (
        ("package_corner", ("corner", "package corner", "box corner")),
        ("package_side", ("side", "package side", "box side")),
        ("contents", ("contents", "inside", "item inside")),
        ("seal", ("seal", "tape", "opened")),
        ("label", ("label", "shipping label", "barcode")),
        ("box", ("box", "package", "parcel", "carton")),
        ("item", ("item", "product")),
    ),
}

UNCLEAR_TERMS = (
    "not fully sure",
    "not sure",
    "maybe",
    "may be",
    "might",
    "think",
    "confused",
    "unclear",
    "something off",
    "looks different",
)


def understand_claim(claim: ClaimRecord) -> ClaimUnderstanding:
    """Understand a claim by first calling cheap text LLM and falling back to rule-based parser on failure."""
    claim_object = claim.data.get("claim_object", UNKNOWN)
    user_claim = claim.data.get("user_claim", "")
    
    # Define allowed parts and issues
    allowed_parts = sorted(list(OBJECT_PARTS.get(claim_object, {})))
    allowed_issues = sorted(list(ISSUE_TYPES))

    # Define system instruction and prompt
    system_instruction = (
        "You are an insurance claims analyst. Your task is to extract the claim details from the user's description. "
        "You must output a strict JSON object with three fields: "
        "'claimed_items', 'claim_clarity', and 'claim_summary'."
    )

    prompt = f"""Analyze this claim:
Object: {claim_object}
User Statement: "{user_claim}"

Allowed object parts for {claim_object}: {allowed_parts}
Allowed issue types: {allowed_issues}

Rules:
1. Extract ALL parts and their associated issues mentioned in the transcript into the 'claimed_items' list.
2. For each item in 'claimed_items', 'part' must be exactly one of the allowed parts, or "unknown".
3. 'issue_type' must be exactly one of the allowed issue types, or "unknown".
4. Read the FULL transcript carefully, including subsequent turns, to find all parts mentioned (e.g. if the user says 'front bumper' in the first message and later adds 'left headlight together', both must be extracted).
5. 'claim_clarity': must be "clear" if the user specifies both part and issue clearly, or "vague" if they are unsure, guess, or use words like 'think', 'maybe', 'not sure', 'something looks odd'.
6. 'claim_summary': a short one-sentence summary of the claim, e.g. "User reports scratch on the car door."

Output JSON schema:
{{
  "claimed_items": [
    {{
      "part": "<part>",
      "issue_type": "<issue_type>"
    }}
  ],
  "claim_clarity": "clear" | "vague",
  "claim_summary": "<summary>"
}}
"""

    gemini_schema = {
        "type": "OBJECT",
        "properties": {
            "claimed_items": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "part": {"type": "STRING"},
                        "issue_type": {"type": "STRING"}
                    },
                    "required": ["part", "issue_type"]
                }
            },
            "claim_clarity": {"type": "STRING", "enum": ["clear", "vague"]},
            "claim_summary": {"type": "STRING"}
        },
        "required": ["claimed_items", "claim_clarity", "claim_summary"]
    }

    try:
        response_text = call_text_llm(
            prompt=prompt,
            system_instruction=system_instruction,
            model_tier="cheap",
            response_schema=gemini_schema
        )
        
        # Parse JSON response
        # Clean response string if it has markdown formatting
        cleaned_text = response_text.strip()
        if cleaned_text.startswith("```json"):
            cleaned_text = cleaned_text[7:]
        if cleaned_text.endswith("```"):
            cleaned_text = cleaned_text[:-3]
        cleaned_text = cleaned_text.strip()

        data = json.loads(cleaned_text)
        
        items_raw = data.get("claimed_items", [])
        claimed_items = []
        for it in items_raw:
            p = it.get("part", UNKNOWN).strip().lower()
            i = it.get("issue_type", UNKNOWN).strip().lower()
            if p not in allowed_parts:
                p = UNKNOWN
            if i not in allowed_issues:
                i = UNKNOWN
            claimed_items.append({"part": p, "issue_type": i})

        if not claimed_items:
            claimed_items = [{"part": UNKNOWN, "issue_type": UNKNOWN}]

        clarity = data.get("claim_clarity", "vague").strip().lower()
        summary = data.get("claim_summary", "").strip()

        # For backward compatibility
        part = claimed_items[0]["part"]
        issue = claimed_items[0]["issue_type"]

        if clarity not in ("clear", "vague"):
            clarity = "vague" if (part == UNKNOWN or issue == UNKNOWN) else "clear"

        if not summary:
            summary = summarize_claim(user_claim, claim_object, part, issue, clarity)

        return ClaimUnderstanding(
            claimed_object_part=part,
            claimed_issue_type=issue,
            claim_clarity=clarity,
            claim_summary=summary,
            claimed_items=claimed_items
        )

    except Exception as e:
        # Fallback to rule-based keyword extraction
        return understand_claim_rule_based(claim)


def understand_claim_rule_based(claim: ClaimRecord) -> ClaimUnderstanding:
    """Deterministic rule-based keyword extraction as fallback."""
    claim_object = claim.data.get("claim_object", UNKNOWN)
    text = normalize_text(claim.data.get("user_claim", ""))
    part = detect_part(text, claim_object)
    issue = detect_issue(text)
    clarity = detect_clarity(text, part, issue)
    return ClaimUnderstanding(
        claimed_object_part=part,
        claimed_issue_type=issue,
        claim_clarity=clarity,
        claim_summary=summarize_claim(text, claim_object, part, issue, clarity),
        claimed_items=[{"part": part, "issue_type": issue}]
    )


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("|", " ")).strip().lower()


def detect_issue(text: str) -> str:
    best_issue = UNKNOWN
    best_position = -1
    for issue_type, terms in ISSUE_PATTERNS:
        for term in terms:
            position = find_last_term(text, term)
            if position > best_position:
                best_issue = issue_type
                best_position = position
    if best_issue != UNKNOWN:
        return best_issue
    if any(term in text for term in ("no damage", "nothing broken", "seems fine", "looks fine")):
        return "none"
    return UNKNOWN


def detect_part(text: str, claim_object: str) -> str:
    best_part = UNKNOWN
    best_position = -1
    for part, terms in PART_PATTERNS.get(claim_object, ()):
        for term in terms:
            position = find_last_term(text, term)
            if position > best_position:
                best_part = part
                best_position = position
    return best_part


def find_last_term(text: str, term: str) -> int:
    pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)")
    matches = list(pattern.finditer(text))
    if not matches:
        return -1
    return matches[-1].start()


def detect_clarity(text: str, part: str, issue: str) -> str:
    if any(term in text for term in UNCLEAR_TERMS):
        return "vague"
    if part == UNKNOWN or issue == UNKNOWN:
        return "vague"
    return "clear"


def summarize_claim(text: str, claim_object: str, part: str, issue: str, clarity: str) -> str:
    object_label = claim_object if claim_object in OBJECT_PARTS else "object"
    part_label = part if part in OBJECT_PARTS.get(claim_object, set()) else UNKNOWN
    issue_label = issue if issue in ISSUE_TYPES else UNKNOWN
    if issue_label == "none":
        return f"User asks to verify no visible damage on the {object_label} {part_label}."
    if clarity == "vague":
        return f"User reports a possible {issue_label} issue on the {object_label} {part_label}."
    return f"User reports {issue_label} on the {object_label} {part_label}."
