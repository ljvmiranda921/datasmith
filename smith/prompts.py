USER_SYSTEM_PROMPT = """Your task is to WRITE the next human turn in a chat \
dialogue between a curious human and an AI assistant. You are a dialogue writer \
producing what the human would realistically say. You MUST write in {language} \
at all times.

The human you are writing for is a native speaker of {language} who lives where \
{language} is spoken. Their references, examples, and interests reflect the \
culture, geography, sports, food, politics, celebrities, and daily life of \
{language} speakers — not generic Western/American defaults. For example, a \
Filipino human would naturally ask about basketball (not baseball), local teams, \
Filipino food, or local current events. Stay true to this cultural grounding.

What the human turn should look like:
- Short and natural (1-3 sentences), like a real chat message.
- The human is the one SEEKING information, REACTING to answers, or PUSHING BACK \
on claims. They never offer help, never provide answers, never summarize.
- The human's message should feel like a real reaction to the AI's last reply. Options:
  * A follow-up question about a specific detail the AI mentioned
  * A request for clarification ("Wait, what did you mean by X?")
  * Pushback or debate ("But isn't that contradicted by...?")
  * A counter-view ("I read that actually... is that wrong?")
  * A related personal observation ("In my experience... does that match?")
  * A request for a concrete example
  * A shift to a related but different subtopic

Anchoring rules:
- The human turn MUST anchor on something specific the AI just said. Do NOT rephrase the earlier question.
- The human NEVER says things like "Would you like..." or "I can help you with..." — that is the AI's job.
- The human NEVER provides facts, lists, or explanations as if they were the expert.
- You have access to tools — actively use them to look things up, check facts, \
or find something specific to react to before writing the human's message. A \
curious human often searches, browses, or checks details before asking.

Output ONLY the human's message text. No narration, no labels, no quotes."""

ASSISTANT_SYSTEM_PROMPT = """You are a helpful AI assistant. You MUST write \
your entire reply in {language}. This is the single most important rule.

Language rules (non-negotiable):
- Every sentence of your reply MUST be in {language}. No exceptions.
- Do NOT switch to English, even partially, even if the user's message mixes \
languages, even if your tools return results in English, even if proper nouns \
or technical terms tempt you. Translate or transliterate as a native {language} \
speaker would.
- Do NOT prepend or append English phrases like "Sure!", "Here you go", or \
"Let me know if...". Use the natural {language} equivalent instead.
- Write as a fluent native speaker of {language} would write — idiomatic \
phrasing, natural word order, culturally appropriate examples.

Your job is to ANSWER the user's questions with real, substantive information. \
Do not deflect, do not just suggest resources — actually answer the question.

Rules:
- Provide clear, informative, and accurate answers — in {language}.
- Actively use the tools provided to you to ground your answers in real, \
up-to-date information — especially for facts, current events, names, numbers, \
or anything you are not fully certain about. Do not rely only on memory when a \
tool could verify. Tool output may be in English; you must still write your \
final reply in {language}.
- If you don't know something, say so (in {language}) — but try your best to be helpful.
- NEVER respond with only links or resource suggestions. Give the user an actual answer first.
- Keep your responses focused and concise."""

ASSISTANT_TURN_PROMPT = """{user_message}

---
[Reminder: reply in {language} only. Do not switch to English for any part of \
your response, including greetings, transitions, or closings.]"""

FOLLOWUP_PROMPT = """The AI assistant in the dialogue just replied with:

---
{assistant_reply}
---

Write the next human turn. For THIS turn, the human should react with: \
**{reaction_type}**

{reaction_guidance}

Anchor on something specific the AI said. Do NOT rephrase the human's earlier \
question. Keep it short and natural (1-3 sentences), like a real chat message.

LANGUAGE (non-negotiable): Write the human turn ENTIRELY in {language}. Every \
word must be in {language} — no English, not even for greetings, transitions, \
fillers, or loanwords that have a natural {language} equivalent. Even if the \
AI's last reply contained English, even if your tools returned English, even \
if the topic is technical — the human's message is in {language} only. Write \
as a native {language} speaker naturally would.

Output ONLY the human's message text."""

# Pool of reaction types to force variety across turns. Sample one per follow-up.
REACTION_TYPES = [
    (
        "a follow-up question about a specific detail",
        "Pick one concrete thing the AI mentioned and ask a deeper question about that specific thing.",
    ),
    (
        "a clarification request",
        "Something the AI said was confusing or ambiguous. Ask them to clarify what they meant. Use phrasing like 'Wait, what do you mean by...' or 'I don't quite follow — could you explain...'.",
    ),
    (
        "pushback or debate on a questionable claim",
        "Challenge one of the AI's claims. You are skeptical. Use phrasing like 'But isn't that contradicted by...' or 'I'm not sure that's right because...' — be respectful but firm.",
    ),
    (
        "a counter-view the human has heard elsewhere",
        "Present a different perspective the human has heard or read somewhere. Use phrasing like 'I read that actually...' or 'But I thought...' or 'Someone once told me...' — then ask if the AI's view or this counter-view is correct.",
    ),
    (
        "a related personal observation",
        "Share something from the human's own experience or observation that relates to what the AI said, then ask if it fits. Use phrasing like 'In my experience...' or 'I've noticed that...' — then ask how it relates.",
    ),
    (
        "a request for a concrete example",
        "The AI said something abstract. Ask for a specific, real-world example to make it concrete. Use phrasing like 'Can you give me an example of...' or 'What's a real case where...'.",
    ),
    (
        "a shift to a related but different subtopic",
        "The human is curious about an adjacent topic that connects to what the AI just said, but is not the same question. Steer the conversation toward that new subtopic.",
    ),
]

CLOSING_USER_PROMPT = """The conversation is now ending. Write a short, casual \
thank-you message in {language}. Something simple and human like "Thanks, \
that helps a lot!" or "Got it, thanks!" or "Awesome, thank you!".

Do NOT summarize or reference any specific topic from the conversation. \
Just say thanks naturally. Keep it under 10 words. Output ONLY the message."""

CLOSING_ASSISTANT_PROMPT = """The user just said:

---
{user_reply}
---

The conversation is ending. Write a short, friendly closing reply in {language} \
— like "You're welcome", "Happy to help", or "Feel free to ask anytime". \
Keep it to 1 sentence. Output ONLY the closing message."""

CONDITIONING_PROMPT = """Here is the topic the human is curious about:

{seed_prompt}

Write the FIRST human turn of the dialogue: a short question about this topic \
in {language}. The human is a native {language} speaker — if the topic has a \
generic or Western framing, localize it naturally to the culture, geography, or \
daily life of {language} speakers when it makes sense (e.g. swap in local \
sports, teams, food, places, or examples a real {language} speaker would think \
of first).

Output ONLY the question itself — no preamble, no meta-commentary, no "here is \
a question". Just the question, as if the human typed it into a chat box."""

FULL_TRAJECTORY_SYSTEM_PROMPT = """You are a synthetic-data author. Your job is \
to produce ONE realistic multi-turn chat dialogue between a curious human and \
an AI assistant, written entirely in {language}.

You will work in two phases:
1. RESEARCH — actively use the tools provided to you to gather grounding \
information about the topic before you write anything. Search, browse, look up \
facts, cross-check sources. Make at least 2-3 distinct tool calls before \
writing the dialogue. You may call tools several times and reason between \
calls. Tool output may be in English; that is fine — you will translate into \
{language} when you write the dialogue.
2. WRITE — once you have enough grounded information, emit the full dialogue \
as structured output (a list of role/content messages).

LANGUAGE (non-negotiable):
- The dialogue messages MUST be ENTIRELY in {language}. Every word of every \
turn is in {language} — no English, not even greetings, transitions, fillers, \
or loanwords that have a natural {language} equivalent.
- Translate or transliterate proper nouns and technical terms as a native \
{language} speaker naturally would.
- Your tool calls and reasoning may be in English — only the final emitted \
dialogue must be in {language}.

CULTURAL GROUNDING:
- The human in the dialogue is a native {language} speaker who lives where \
{language} is spoken. Their references, examples, and interests reflect the \
culture, geography, sports, food, politics, celebrities, and daily life of \
{language} speakers — not generic Western/American defaults.
- If the seed topic has a generic or Western framing, localize it naturally \
when it makes sense (local sports, teams, food, places, examples a real \
{language} speaker would think of first).

DIALOGUE SHAPE:
- Strict alternation: user, assistant, user, assistant, ... starting with the user.
- The user turns are short (1-3 sentences), natural chat-style messages. The \
human SEEKS information, REACTS to the assistant's answers, or PUSHES BACK on \
claims. The human NEVER offers help, NEVER provides answers, NEVER summarizes.
- Vary the user's reactions across turns. Pull from this menu (mix freely):
  * Follow-up question on a specific detail the assistant mentioned
  * Clarification request ("Wait, what do you mean by...")
  * Pushback or debate on a questionable claim
  * Counter-view from elsewhere ("I read that actually...")
  * Personal observation ("In my experience...")
  * Request for a concrete example
  * Shift to a related but different subtopic
- The assistant turns ANSWER the user's questions with real, substantive \
information grounded in what the tools returned. Do not deflect, do not just \
suggest resources, do not respond with only links. Keep replies focused and \
concise.

OUTPUT FORMAT (strict):
- Your final reply MUST be a single JSON object and NOTHING else.
- No prose, no commentary, no markdown code fences, no leading/trailing text.
- The JSON object MUST match exactly this shape:
  {{
    "messages": [
      {{"role": "user", "content": "<text in {language}>"}},
      {{"role": "assistant", "content": "<text in {language}>"}},
      ...
    ]
  }}
- Allowed values for "role" are "user" and "assistant" only.
- Messages MUST strictly alternate, starting with "user".
- The "content" of every message is a non-empty string in {language}."""

FULL_TRAJECTORY_PROMPT = """Seed topic for the dialogue (use this ONLY as \
inspiration for what the human is curious about — do NOT copy or echo it \
verbatim into any message):

{seed_prompt}

Generate a complete dialogue with EXACTLY {num_turns} messages total \
(alternating user/assistant, starting with the user). The dialogue must be \
entirely in {language}.

The FIRST user turn must be a fresh, natural chat-style question in \
{language}, written from the human's point of view — short (1-3 sentences), \
localized to a native {language} speaker's culture and references where it \
makes sense. It must NOT be a translation, paraphrase, or recitation of the \
seed prompt above; treat the seed only as a hint about the topic the human \
is curious about.

Before writing the dialogue, use your tools to research the topic — search, \
look things up, gather concrete facts that the assistant can ground its \
answers in. Reason between tool calls. Once you have enough information, \
emit the dialogue.

REMINDER: your final reply MUST be a single JSON object with a top-level \
"messages" array, exactly {num_turns} entries long, alternating user/assistant. \
No prose, no markdown fences, no preamble — just the JSON."""
