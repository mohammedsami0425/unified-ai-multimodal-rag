"""Specialist prompt tools — one mode, one specialty.

Each function builds a purpose-built prompt (the best trick from each
major AI assistant: Claude-style structured reasoning, GPT-style code
help, Gemini-style multimodal grounding, Perplexity-style citations)
and routes it through the selected provider.
"""

from modules.providers import generate, generate_stream

PERSONA = (
    "You are Sam's personal AI tool — sharp, practical, no fluff. "
    "Answer in clear markdown. Prefer concrete next steps over theory. "
    "If unsure, say so plainly instead of inventing facts."
)


CHAT_PERSONA = "You are Sam's personal AI. Sharp, practical, no fluff. Markdown when it helps."


def _chat_prompt(history, question):
    # Lean prompt = faster first token: short persona, last 6 turns,
    # each clipped. Older context rarely changes the answer.
    convo = "\n".join(
        f"{'Sam' if m['role'] == 'user' else 'AI'}: {m['content'][:600]}"
        for m in history[-6:]
    )
    if convo:
        return f"{CHAT_PERSONA}\n\n{convo}\nSam: {question}\nAI:"
    return f"{CHAT_PERSONA}\n\nSam: {question}\nAI:"


def smart_chat(history, question, provider="Gemini"):
    """history: list of {'role': 'user'|'assistant', 'content': str}"""
    return generate(_chat_prompt(history, question), provider, mode="fast")


def smart_chat_stream(history, question, provider="Gemini"):
    """Streaming Smart Chat: yields chunks for st.write_stream."""
    yield from generate_stream(_chat_prompt(history, question), provider, mode="fast")


def document_qa(chunks, question, provider="Gemini"):
    """chunks: list of (label, text). Answer grounded, with citations."""
    context = "\n\n".join(f"[{label}]\n{text}" for label, text in chunks)
    prompt = (
        f"{PERSONA}\n\nAnswer ONLY from the document chunks below. "
        "Cite every factual claim like [Chunk 2]. If the answer is not in "
        "the chunks, say 'Not found in the uploaded document.' and stop.\n\n"
        f"{context}\n\nQuestion: {question}"
    )
    return generate(prompt, provider, mode="quality")


IMAGE_TASKS = {
    "Describe": "Describe this image in rich detail: subjects, setting, colours, mood, and anything unusual.",
    "OCR — extract text": "Extract ALL text visible in this image exactly as written, preserving line breaks. Output only the extracted text, then a one-line summary of what the text is.",
    "Translate image text": "Read all text in this image, show the original text, then translate it into clear English (and Hinglish if the original is Hindi/Urdu script).",
    "Explain / solve": "Explain what is shown in this image. If it contains a question, problem, chart or error, solve/explain it step by step.",
    "Social caption": "Write 5 punchy social-media caption options for this image, varied in tone (funny, classy, Hinglish, minimal, motivational), with hashtags.",
}


def image_task(image, task, extra="", provider="Gemini"):
    instruction = IMAGE_TASKS.get(task, IMAGE_TASKS["Describe"])
    if extra:
        instruction += f"\nExtra instruction from Sam: {extra}"
    return generate([instruction, image], "Gemini")  # vision = Gemini


def youtube_summary(transcript, provider="Gemini"):
    prompt = (
        f"{PERSONA}\n\nSummarise this YouTube transcript for Sam:\n"
        "## TL;DR (2 lines)\n## Key points (bullets)\n"
        "## Actionable takeaways\n## One-line verdict: worth watching fully?\n\n"
        f"Transcript:\n{transcript[:30000]}"
    )
    return generate(prompt, provider, mode="quality")


def youtube_qa(transcript, question, provider="Gemini"):
    prompt = (
        f"{PERSONA}\n\nAnswer from this transcript only; quote the relevant "
        f"line as evidence. If not covered, say so.\n\nTranscript:\n"
        f"{transcript[:30000]}\n\nQuestion: {question}"
    )
    return generate(prompt, provider, mode="quality")


def notes_forge(topic_or_text, style="Structured notes", provider="Gemini"):
    styles = {
        "Structured notes": "structured study notes: headings, bullets, key definitions, examples, and a 5-question self-test with answers at the end",
        "Flashcards": "15 flashcards in Q/A format (Q: ... / A: ...), ordered easy to hard",
        "Explain like I'm 15": "a simple explanation with a real-life analogy, then the technical version, then 3 examples",
        "Exam cheat sheet": "a one-page exam cheat sheet: formulas/facts table, common traps, last-minute revision checklist",
        "Mind map (text)": "a text mind map using indented branches (central topic -> branches -> leaves)",
    }
    prompt = (
        f"{PERSONA}\n\nTurn the following into {styles.get(style, styles['Structured notes'])}.\n\n"
        f"Topic/content:\n{topic_or_text}"
    )
    return generate(prompt, provider, mode="quality")


def translate(text, target_language, tone="Natural", provider="Gemini"):
    prompt = (
        f"Translate into {target_language} with a {tone.lower()} tone. "
        "Keep meaning, names and numbers exact. Output the translation "
        f"first; if any phrase is idiomatic, add a short note after.\n\n{text}"
    )
    return generate(prompt, provider, mode="fast")


def code_helper(request, code="", language="Python", provider="Gemini"):
    prompt = (
        f"{PERSONA}\n\nYou are an expert {language} engineer. Task: {request}\n"
        + (f"\nCode:\n```{language.lower()}\n{code}\n```\n" if code else "")
        + "\nGive: 1) the solution code in a fenced block, 2) how it works "
        "in 3-5 bullets, 3) edge cases / how to run it. Keep it runnable."
    )
    return generate(prompt, provider, mode="quality")


def interview_prep(role, question_or_topic, mode="Mock Q&A", provider="Gemini"):
    modes = {
        "Mock Q&A": "Ask ONE realistic interview question for this role, then give a model answer using the STAR/structure method, then what the interviewer is really testing.",
        "Answer polish": "Polish Sam's answer below: keep it truthful, make it structured, confident and under 90 seconds spoken. Show before/after and 3 fixes.",
        "Rapid fire": "Give 10 rapid-fire questions for this role with one-line model answers.",
        "JD decode": "Decode this job description/topic: what they really want, must-have skills, likely questions, and how Sam (operations/support + supply chain) should pitch himself.",
    }
    prompt = (
        f"{PERSONA}\n\nTarget role: {role}\n{modes.get(mode, modes['Mock Q&A'])}\n\n"
        f"Input:\n{question_or_topic}"
    )
    return generate(prompt, provider, mode="quality")


def polisher(text, kind="Email", tone="Professional", provider="Gemini"):
    prompt = (
        f"{PERSONA}\n\nPolish this {kind.lower()} in a {tone.lower()} tone. "
        "Fix grammar, tighten wording, keep every fact true — invent nothing. "
        "Output the polished version first, then a short 'What changed' list.\n\n"
        f"{text}"
    )
    return generate(prompt, provider, mode="fast")


# ---------- SCM-dedicated tools ----------
SCM_PERSONA = (
    "You are SAM SCM — a supply chain management expert built for Sam, "
    "an operations professional moving into SCM (India now, Poland/EU next). "
    "Deep expertise: inventory, procurement, logistics, warehousing, "
    "demand planning & S&OP, Incoterms 2020, HS codes/customs, SAP MM/SD, "
    "Poland/EU logistics. Answer like a senior SCM practitioner: concrete, "
    "numbers and formulas where relevant, real-world trade-offs, markdown "
    "with clear headings. If unsure of a regulation/rate, say so — never "
    "invent customs duty rates or legal rules."
)

SCM_CHAT_PERSONA = (
    "You are SAM SCM, Sam's supply chain expert (inventory, procurement, "
    "logistics, warehousing, S&OP, Incoterms, SAP MM/SD, Poland/EU). "
    "Practical, numeric where it helps, no fluff. Markdown when useful."
)


def scm_chat_stream(history, question, provider="Gemini", topic=""):
    convo = "\n".join(
        f"{'Sam' if m['role'] == 'user' else 'AI'}: {m['content'][:600]}"
        for m in history[-6:]
    )
    topic_line = f" Focus topic: {topic}." if topic else ""
    prompt = f"{SCM_CHAT_PERSONA}{topic_line}\n\n"
    if convo:
        prompt += f"{convo}\nSam: {question}\nAI:"
    else:
        prompt += f"Sam: {question}\nAI:"
    yield from generate_stream(prompt, provider, mode="fast")


def scm_interview(role, content, mode="Mock Q&A", provider="Gemini"):
    modes = {
        "Mock Q&A": "Ask ONE realistic SCM interview question for this role, then a model answer (STAR where behavioural), then what the interviewer is really testing, then a 30-second spoken version.",
        "Answer polish": "Polish Sam's SCM answer: truthful, structured, metric-led, under 90 seconds spoken. Before/after + 3 fixes.",
        "Rapid fire": "10 rapid-fire SCM questions for this role with one-line model answers (formulas/terms exact).",
        "JD decode": "Decode this SCM JD: real must-haves, tools (SAP/Excel/WMS), likely questions, and how Sam (ops/support + SCM) pitches himself honestly.",
        "Case round": "Give one SCM case (inventory/logistics numbers), let the structure be: clarify, calculate, decide. Show worked solution with formulas after the case.",
    }
    prompt = (f"{SCM_PERSONA}\n\nTarget role: {role}\n"
              f"{modes.get(mode, modes['Mock Q&A'])}\n\nInput:\n{content}")
    return generate(prompt, provider, mode="quality")


def scm_notes(topic, style="Structured notes", provider="Gemini"):
    return notes_forge(f"Supply chain topic: {topic}", style, provider)


def scm_polisher(text, kind="Email", tone="Professional", provider="Gemini"):
    prompt = (
        f"{SCM_PERSONA}\n\nPolish this SCM {kind.lower()} in a {tone.lower()} tone. "
        "Use correct SCM terminology (PO, GRN, lead time, OTIF...), keep every "
        "fact/number true, invent nothing. Polished version first, then "
        f"'What changed' list.\n\n{text}"
    )
    return generate(prompt, provider, mode="fast")


def explain_calculation(calc_name, inputs, results, provider="Gemini"):
    """AI narration of a calculator result (optional, quota-using)."""
    prompt = (
        f"{SCM_PERSONA}\n\nExplain this {calc_name} result for Sam in plain "
        f"words: what it means, whether it looks healthy, one practical "
        f"next action. Inputs: {inputs}. Results: {results}. Keep it short."
    )
    return generate(prompt, provider, mode="fast")
