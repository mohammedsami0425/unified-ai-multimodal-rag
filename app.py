"""SAM AI — Sam's personal multi-tool AI.

Not a college demo: nine specialist tools in one premium dark
navy/yellow interface, powered by Gemini (runtime-discovered model,
hard timeouts) with optional Groq/OpenRouter if keys are added later.
"""

import streamlit as st
from PIL import Image

from modules import config, doc_processor, tools, video_processor
from modules.config import get_google_api_key
from modules.providers import available_providers, default_provider, provider_status

st.set_page_config(page_title="SAM AI — Personal AI Tool", layout="wide", page_icon="⚡")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800;900&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 80% -10%, #14306E 0%, #071633 55%) fixed, #071633; color:#EAF0FF; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.2rem; max-width: 1250px; }
section[data-testid="stSidebar"] { background: #050F26; border-right: 1px solid #1D3568; }
section[data-testid="stSidebar"] * { color: #EAF0FF; }
.hero { background: linear-gradient(120deg,#0B1F4A,#14306E 60%,#1D4A9E); border:1px solid #2A4A8F;
  border-radius:22px; padding:28px 34px; box-shadow:0 18px 50px rgba(0,0,0,.45); margin-bottom:18px; }
.hero .eyebrow { display:inline-block; background:#FFC400; color:#071633; font-weight:800; font-size:.72rem;
  letter-spacing:.14em; padding:4px 12px; border-radius:999px; text-transform:uppercase; }
.hero h1 { font-size:2.6rem; font-weight:900; margin:.35rem 0 .2rem; color:#fff; }
.hero h1 .hl { color:#FFC400; }
.hero p { color:#B9C8EE; margin:0; font-size:1.02rem; }
.pill { display:inline-block; border:1px solid #2A4A8F; background:#0B1F4A; color:#B9C8EE;
  border-radius:999px; padding:3px 12px; font-size:.78rem; margin:10px 6px 0 0; }
.pill b { color:#FFC400; }
div[data-testid="stButton"] > button { width:100%; text-align:left; background:#0B1F4A; color:#EAF0FF;
  border:1px solid #24457F; border-radius:16px; padding:14px 16px; font-weight:700; line-height:1.35;
  transition:all .15s ease; white-space:pre-line; min-height:86px; }
div[data-testid="stButton"] > button:hover { border-color:#FFC400; transform:translateY(-2px);
  box-shadow:0 10px 28px rgba(0,0,0,.4); color:#fff; }
div[data-testid="stButton"] > button[kind="primary"] { background:linear-gradient(120deg,#FFC400,#FFD84D);
  color:#071633; border-color:#FFC400; }
.card { background:#0B1F4A; border:1px solid #1D3568; border-radius:18px; padding:20px 22px;
  box-shadow:0 12px 36px rgba(0,0,0,.35); margin-bottom:14px; }
.card h3 { margin-top:0; color:#fff; }
div[data-testid="stChatMessage"] { background:#0B1F4A; border:1px solid #1D3568; border-radius:16px; }
.stTextInput input, .stTextArea textarea, div[data-baseweb="select"] > div {
  background:#0B1F4A !important; color:#EAF0FF !important; border-color:#24457F !important; border-radius:12px !important; }
div[data-testid="stFileUploader"] { background:#0B1F4A; border:1px dashed #2A4A8F; border-radius:16px; padding:8px; }
div[data-testid="stDownloadButton"] > button { background:#FFC400; color:#071633; font-weight:800;
  border:none; border-radius:12px; }
.mode-title { font-size:1.7rem; font-weight:900; color:#fff; margin:.2rem 0 0; }
.mode-sub { color:#93A8D8; margin-bottom:14px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

MODES = [
    ("💬 Smart Chat", "Chat with memory\nClaude-style reasoning"),
    ("📄 Document Brain", "PDF/DOCX Q&A\nwith citations"),
    ("🖼️ Image Lab", "Describe · OCR\ntranslate · solve"),
    ("▶️ YouTube Brain", "Transcript summary\n+ Q&A"),
    ("📝 Notes Forge", "Notes · flashcards\ncheat sheets"),
    ("🌐 Translator", "Hindi · Telugu · Urdu\n+ world languages"),
    ("💻 Code Helper", "Write · debug\nexplain code"),
    ("🎯 Interview Prep", "Mock Q&A · STAR\nJD decode"),
    ("✉️ Email & Resume", "Polish emails\n& resume bullets"),
]
MODE_NAMES = [m[0] for m in MODES]

if "mode" not in st.session_state:
    st.session_state.mode = MODE_NAMES[0]
if "chat" not in st.session_state:
    st.session_state.chat = []
if "outputs" not in st.session_state:
    st.session_state.outputs = []

status = provider_status()
providers = available_providers()

# Speed: restore last known-good models from this session (skips
# rediscovery on reruns) and warm up discovery in the background so
# the first message never pays the model-listing latency. The key is
# resolved here on the script thread; the warm-up thread never
# touches st.secrets.
for _mode in ("fast", "quality"):
    config.set_resolved_model(_mode, st.session_state.get(f"resolved_model_{_mode}"))
if not st.session_state.get("warmup_started"):
    st.session_state.warmup_started = True
    config.warm_up_discovery(get_google_api_key())

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## ⚡ SAM AI")
    st.caption("Sam's personal AI tool — 9 specialists, one brain.")
    st.session_state.mode = st.radio(
        "Tool", MODE_NAMES, index=MODE_NAMES.index(st.session_state.mode),
        label_visibility="collapsed",
    )
    st.divider()
    provider = st.selectbox(
        "AI engine", providers,
        index=providers.index(default_provider()) if default_provider() in providers else 0,
    )
    for name, ok in status.items():
        st.caption(f"{'🟢' if ok else '⚪'} {name}" + ("" if ok else " — add key in Secrets to enable"))
    st.divider()
    if st.session_state.outputs:
        md = "\n\n---\n\n".join(
            f"## {o['title']}\n\n{o['body']}" for o in st.session_state.outputs
        )
        st.download_button("⬇️ Download session (.md)", md, file_name="sam-ai-session.md")
    if st.button("🧹 Clear session"):
        st.session_state.chat, st.session_state.outputs = [], []
        st.rerun()

# ---------- Hero + mode cards ----------
engine_pills = "".join(
    f'<span class="pill">{name}: <b>{"live" if ok else "off"}</b></span>'
    for name, ok in status.items()
)
st.markdown(
    f"""<div class="hero"><span class="eyebrow">Personal AI Tool</span>
    <h1>SAM <span class="hl">AI</span></h1>
    <p>Nine specialist tools in one place — chat, documents, images, YouTube, notes,
    translation, code, interviews and polishing. Built for Sam, not for a demo.</p>
    {engine_pills}</div>""",
    unsafe_allow_html=True,
)
if not any(status.values()):
    st.warning("No AI key found — add GROQ_API_KEY (fastest, free) or GOOGLE_API_KEY to Streamlit Secrets (deployed) or .env (local). UI preview only until then.")

cols = st.columns(3)
for i, (name, desc) in enumerate(MODES):
    with cols[i % 3]:
        if st.button(f"{name}\n{desc}", key=f"card_{i}",
                     type="primary" if st.session_state.mode == name else "secondary"):
            st.session_state.mode = name
            st.rerun()

mode = st.session_state.mode
st.markdown(f'<div class="mode-title">{mode}</div>', unsafe_allow_html=True)


def remember(title, body):
    st.session_state.outputs.append({"title": title, "body": body})


def show_result(title, body):
    st.markdown(body)
    remember(title, body)
    st.download_button("⬇️ Download as markdown", f"# {title}\n\n{body}",
                       file_name="sam-ai-output.md", key=f"dl_{len(st.session_state.outputs)}")


# ---------- Modes ----------
if mode == "💬 Smart Chat":
    st.markdown('<div class="mode-sub">Ask anything — it remembers this conversation.</div>', unsafe_allow_html=True)
    for msg in st.session_state.chat:
        with st.chat_message("user" if msg["role"] == "user" else "assistant"):
            st.markdown(msg["content"])
    question = st.chat_input("Ask Sam AI anything…")
    if question:
        st.session_state.chat.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            # Real token streaming: first words appear as the model
            # produces them, no spinner-then-wall-of-text.
            reply = st.write_stream(
                tools.smart_chat_stream(st.session_state.chat[:-1], question, provider)
            )
        for _mode in ("fast", "quality"):
            _resolved = config.get_resolved_model(_mode)
            if _resolved:
                st.session_state[f"resolved_model_{_mode}"] = _resolved
        st.session_state.chat.append({"role": "assistant", "content": reply})
        remember(f"Chat: {question[:60]}", reply)

elif mode == "📄 Document Brain":
    st.markdown('<div class="mode-sub">Upload PDF / DOCX / TXT / CSV — answers cite the exact chunk.</div>', unsafe_allow_html=True)
    uploads = st.file_uploader("Upload documents", type=["pdf", "docx", "txt", "csv", "md"],
                               accept_multiple_files=True)
    if uploads:
        chunks = doc_processor.process_documents(uploads)
        st.success(f"Indexed {len(chunks)} chunks from {len(uploads)} file(s).")
        with st.expander("Preview chunks"):
            for label, text in chunks[:8]:
                st.markdown(f"**[{label}]** {text[:300]}…")
        question = st.text_input("Ask about the document:")
        if question and st.button("Answer with citations", type="primary"):
            with st.spinner("Reading chunks…"):
                answer = doc_processor.answer_query(chunks, question, provider)
            show_result(f"Document Q&A: {question[:60]}", answer)

elif mode == "🖼️ Image Lab":
    st.markdown('<div class="mode-sub">Describe, OCR, translate or solve anything in an image.</div>', unsafe_allow_html=True)
    upload = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"])
    task = st.selectbox("Task", list(tools.IMAGE_TASKS))
    extra = st.text_input("Extra instruction (optional)")
    if upload:
        image = Image.open(upload)
        st.image(image, width=420)
        if st.button("Run Image Lab", type="primary"):
            with st.spinner("Looking at the image…"):
                result = tools.image_task(image, task, extra, provider)
            show_result(f"Image Lab: {task}", result)

elif mode == "▶️ YouTube Brain":
    st.markdown('<div class="mode-sub">Paste a link — get TL;DR, key points and ask questions.</div>', unsafe_allow_html=True)
    url = st.text_input("YouTube URL")
    if url and st.button("Fetch transcript", type="primary"):
        with st.spinner("Extracting transcript…"):
            st.session_state.transcript = video_processor.get_youtube_transcript(url)
    transcript = st.session_state.get("transcript", "")
    if transcript:
        if transcript.startswith("❌"):
            st.error(transcript)
        else:
            st.caption(f"Transcript ready — {len(transcript.split()):,} words.")
            if st.button("Summarise video"):
                with st.spinner("Summarising…"):
                    show_result("YouTube summary", tools.youtube_summary(transcript, provider))
            question = st.text_input("Ask about the video:")
            if question and st.button("Answer from transcript"):
                with st.spinner("Searching transcript…"):
                    show_result("YouTube Q&A", tools.youtube_qa(transcript, question, provider))

elif mode == "📝 Notes Forge":
    st.markdown('<div class="mode-sub">Topic or pasted content → notes, flashcards, cheat sheet.</div>', unsafe_allow_html=True)
    style = st.selectbox("Style", ["Structured notes", "Flashcards", "Explain like I'm 15",
                                   "Exam cheat sheet", "Mind map (text)"])
    content = st.text_area("Topic or content", height=180)
    if content and st.button("Forge notes", type="primary"):
        with st.spinner("Forging…"):
            show_result(f"Notes: {content[:50]}", tools.notes_forge(content, style, provider))

elif mode == "🌐 Translator":
    st.markdown('<div class="mode-sub">Natural translation with idiom notes.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    language = c1.selectbox("Target language", ["Hindi", "Hinglish", "Telugu", "Urdu", "Tamil",
                                                 "Kannada", "Malayalam", "Spanish", "French",
                                                 "Korean", "Polish", "English"])
    tone = c2.selectbox("Tone", ["Natural", "Formal", "Friendly", "Professional"])
    text = st.text_area("Text to translate", height=150)
    if text and st.button("Translate", type="primary"):
        with st.spinner("Translating…"):
            show_result(f"Translation → {language}", tools.translate(text, language, tone, provider))

elif mode == "💻 Code Helper":
    st.markdown('<div class="mode-sub">Write, debug or explain — runnable code, not theory.</div>', unsafe_allow_html=True)
    language = st.selectbox("Language", ["Python", "JavaScript", "SQL", "Java", "HTML/CSS", "Bash"])
    request = st.text_input("What do you need? (e.g. debug this, write a script to…)")
    code = st.text_area("Code (optional)", height=180)
    if request and st.button("Help me code", type="primary"):
        with st.spinner("Coding…"):
            show_result(f"Code: {request[:50]}", tools.code_helper(request, code, language, provider))

elif mode == "🎯 Interview Prep":
    st.markdown('<div class="mode-sub">Mock questions, STAR answers, JD decoding for Sam\'s target roles.</div>', unsafe_allow_html=True)
    role = st.text_input("Target role", value="Supply Chain / Operations Specialist")
    prep_mode = st.selectbox("Mode", ["Mock Q&A", "Answer polish", "Rapid fire", "JD decode"])
    content = st.text_area("Topic, your answer, or paste the JD", height=160)
    if st.button("Start prep", type="primary"):
        with st.spinner("Preparing…"):
            show_result(f"Interview: {role}", tools.interview_prep(role, content or role, prep_mode, provider))

elif mode == "✉️ Email & Resume":
    st.markdown('<div class="mode-sub">Polish emails, cover letters and resume bullets — facts stay true.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    kind = c1.selectbox("Type", ["Email", "Cover letter", "Resume bullets", "LinkedIn message", "WhatsApp message"])
    tone = c2.selectbox("Tone", ["Professional", "Friendly", "Confident", "Short & crisp"])
    text = st.text_area("Paste your draft", height=180)
    if text and st.button("Polish it", type="primary"):
        with st.spinner("Polishing…"):
            show_result(f"Polished {kind}", tools.polisher(text, kind, tone, provider))
