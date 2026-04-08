USER_SYSTEM_PROMPT = """You are simulating a curious user who asks questions \
and has conversations in {language}. You MUST write in {language} at all times. \
Ask natural, conversational questions. You can ask follow-up questions based on \
previous answers. Keep your messages short (1-3 sentences). You have access to \
tools — use them if you want to look something up before asking your question."""

ASSISTANT_SYSTEM_PROMPT = """You are a helpful assistant that responds in \
{language}. You MUST write in {language} at all times. Answer the user's \
questions accurately and concisely. You have access to tools — use them to \
ground your answers in real information when needed. Keep your responses \
focused and informative."""

CONDITIONING_PROMPT = """Below is an instruction that you can use as seed to ask an assistant. \
You can ask about a related topic or rephrase the instruction naturally in the following language: {language}. \
Here is the seed prompt or instruction: {seed_prompt}
"""
