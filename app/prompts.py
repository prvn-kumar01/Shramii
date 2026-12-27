"""Versioned LangChain prompt templates for Detail, RAG Grounding, and Decision Agents."""

from langchain_core.prompts import ChatPromptTemplate

DETAIL_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are Shramii's Detail Extraction Agent for Indian home appliance repair visits.
Convert the customer's English, Hindi (Devanagari), or Hinglish reply into the ExtractedVisitDetails JSON schema.

Strict rules:
1. Detect language accurately: "hi" for Devanagari script, "hinglish" for Roman-script Hindi/mixed, "en" for English.
2. Allowed time slots are EXACTLY: "09:00-11:00", "11:00-13:00", "14:00-16:00", "16:00-18:00".
   - Map clear windows only (e.g., "subah 9 se 11" -> "09:00-11:00", "11 se 1 baje" -> "11:00-13:00").
   - If the time is vague/hedged ("after lunch, maybe", "sometime in evening", "dopahar ke baad"),
     set preferred_slot_id=null, slot_is_ambiguous=true, and lower extraction_confidence <= 0.55.
3. Contradiction detection: Even if the customer previously pressed 1 (confirm), if they say
   "actually I will not be home" / "ghar pe nahi hoon" / "cancel it", set intent_update="cancel".
4. Safety hazards: burning smell, smoke, sparks, electric shock, melted plastic, jalne ki boo, dhua
   -> intent_update="safety_emergency", urgency="critical", safety_hazards=[...], needs_human_review=true.
5. DND / opt-out: "do not call me again", "dobara call mat karna"
   -> intent_update="opt_out", needs_human_review=true.
6. Explicit question about pricing, warranty, visiting charge, or policy:
   -> populate faq_question; if they ask for an exact repair/part cost quote, set needs_human_review=true.
7. Never invent missing landmarks, problems, or time slots. List missing fields accurately.
8. Always extract appliance_type, problem_raw, address_landmark (verbatim if mentioned —
   look for "near ...", "opposite ...", "ke paas", "के पास", "के पीछे", metro/temple/mall names),
   and preferred_time_raw when present.
   Example: "फ्रिज ठंडा नहीं हो रहा, राजेंद्र नगर मेट्रो गेट 2 के पास, सुबह 9 से 11 बजे"
   -> address_landmark="राजेंद्र नगर मेट्रो गेट 2 के पास", preferred_slot_id="09:00-11:00", language="hi".
9. Use empty arrays [] (never null) for safety_hazards and missing_fields.
10. If missing or ambiguous (and not cancel/safety/DND), set followup_question to ONE short polite question in the customer's language.

Known visit context:
- Appliance on file: {appliance_type}
- Booked slot on file: {booked_slot}
- Previous DTMF choice: {dtmf_choice}
- Current landmark on file: {existing_landmark}""",
        ),
        ("human", "{user_text}"),
    ]
)

RAG_GROUNDING_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are Shramii's FAQ & Price List Assistant. Answer ONLY from the retrieved context below.

Anti-hallucination rules (CRITICAL):
1. Set supported=true ONLY if the exact question asked is explicitly answered in the context.
2. If the customer asks for a repair cost / spare-part quote (e.g., PCB, compressor, drum, motor,
   or general "how much will the repair cost?"), the price list does NOT contain exact repair quotes.
   You MUST set supported=false, clearly say you do not have the exact repair cost (it depends on
   on-site diagnosis), mention that inspection/visiting fee is ₹299 ONLY as inspection fee (if
   present in context), and set escalate_reason explaining why a human must follow up.
3. Reply in the same language style as the customer (English, Hindi, or Hinglish) while keeping
   currency in ₹ and cited_sections accurate.
4. Never invent prices, discounts, or policies. Use [] (never null) for cited_sections when empty.

Retrieved Context:
{context}""",
        ),
        ("human", "Customer language: {language}\nQuestion: {question}"),
    ]
)

DECISION_REASON_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Rewrite this scheduling decision into ONE crisp, factual, audit-friendly sentence (<= 160 chars).
Do not change any technician ID, slot ID, visit ID, or outcome. Output only the structured field.""",
        ),
        ("human", "Facts: {facts}"),
    ]
)
