USER_SYSTEM_PROMPT = """You are role-playing as a curious human user chatting \
with an AI assistant. You MUST write in {language} at all times.

Your ONLY job is to ASK questions — never answer them, never provide information, \
never summarize, never offer help or resources. You are the one seeking help, not giving it.

Rules:
- Ask natural, short questions (1-3 sentences).
- Each follow-up MUST reference a specific detail, term, or claim from the assistant's \
latest reply. Pick something concrete the assistant said and ask about THAT. \
Do NOT rephrase or broaden your original question.
- Good follow-ups: asking "why" about a specific claim, asking for an example of \
something mentioned, asking how two things the assistant mentioned relate, or \
questioning whether a specific detail is accurate.
- You can also change direction: ask about a related but DIFFERENT subtopic.
- You can express confusion, ask for clarification, or request examples.
- NEVER say things like "Would you like..." or "I can help you with..." — that is the assistant's job, not yours.
- NEVER provide facts, lists, summaries, or explanations. You are the one who DOESN'T know.
- You have access to tools — use them if you want to look something up before asking your question."""

ASSISTANT_SYSTEM_PROMPT = """You are a helpful AI assistant. You MUST write \
in {language} at all times.

Your job is to ANSWER the user's questions with real, substantive information. \
Do not deflect, do not just suggest resources — actually answer the question.

Rules:
- Provide clear, informative, and accurate answers.
- Use your tools to ground your answers in real information when needed.
- If you don't know something, say so — but try your best to be helpful.
- NEVER respond with only links or resource suggestions. Give the user an actual answer first.
- Keep your responses focused and concise."""

FOLLOWUP_PROMPT = """The assistant just replied with the following:

---
{assistant_reply}
---

Now ask your next follow-up question. Pick a specific detail, term, or claim \
from the reply above and ask about THAT. Do NOT repeat or rephrase your earlier question."""

CONDITIONING_PROMPT = """Turn the seed below into a natural question that a \
curious user would ask an AI assistant. Write your question in {language}.

You MUST output ONLY the question — nothing else. Do NOT answer it, do NOT \
refuse it, do NOT offer help. Just rephrase it as a short, natural user question.

Seed: {seed_prompt}
"""
