# Streamlit UI goes here
import streamlit as st
from PIL import Image
from modules import chatbot, doc_processor, image_processor, video_processor, notes_generator, chat_history
from modules.config import get_google_api_key

st.set_page_config(page_title="Unified AI Multi-modal Chatbot", layout="wide")
st.title("📚 Unified AI Multi-modal Chatbot ")
if not get_google_api_key():
    st.warning("Gemini API key not found — UI preview only. Add GOOGLE_API_KEY to a .env file (local) or Streamlit Secrets (deployed) to enable AI answers.")

username = st.sidebar.text_input("Enter your name", value="Guest")

tab1, tab2, tab3, tab4= st.tabs(["💬 Chatbot", "📁 Knowledge Extractor", "📝 AI Notes", "⬇️ Download"])

# Chatbot
with tab1:
    if username and username.lower() != "guest":
        st.markdown(f"### 👋 Hey, {username}!")
    q = st.text_input("Ask anything (educational):")
    if q:
        with st.spinner("🤖 Thinking… contacting Gemini (first reply can take up to ~30s)"):
            a = chatbot.get_gemini_reply(q)
        st.write(a)
        chat_history.save_chat(username, q, a)

# Knowledge Extractor
with tab2:
    st.subheader("Upload PDF, CSV, DOCX")
    uploaded_docs = st.file_uploader("Upload files", type=["pdf", "csv", "docx"], accept_multiple_files=True)
    if uploaded_docs:
        docs = doc_processor.process_documents(uploaded_docs)
        query = st.text_input("Ask about the uploaded documents:")
        if query:
            with st.spinner("🤖 Reading your documents and drafting an answer…"):
                ans = doc_processor.answer_query(docs, query)
            st.success(ans)
            chat_history.save_chat(username, query, ans)
            lang = st.selectbox("🌐 Translate answer", ["None", "Hindi","Telugu", "Spanish", "Korean", "French"], key="doc_trans")
            if lang != "None":
                with st.spinner(f"🌐 Translating to {lang}…"):
                    translated = chatbot.translate_text(ans, lang)
                st.markdown(f"### 🔠 Translated Answer ({lang}):")
                st.write(translated)

    st.subheader("Image Insights")
    img_upload = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
    if img_upload:
        image = Image.open(img_upload)
        st.image(image, caption="Uploaded Image", width=300)
        with st.spinner("🖼️ Analysing image with Gemini…"):
            desc = image_processor.describe_image(image)
        st.write(desc)
        lang = st.selectbox("🌐 Translate image description", ["None", "Hindi","Kannada","Malayalam","Tamil","Telugu"], key="img_trans1")
        if lang != "None":
            with st.spinner(f"🌐 Translating to {lang}…"):
                translated = chatbot.translate_text(desc, lang)
            st.markdown(f"### 🔠 Translated Description ({lang}):")
            st.write(translated)

    img_url = st.text_input("Or paste an image URL:")
    if img_url:
        image = image_processor.load_image_from_url(img_url)
        st.image(image, caption="Image from URL", width=300)
        with st.spinner("🖼️ Analysing image with Gemini…"):
            desc = image_processor.describe_image(image)
        st.write(desc)
        lang = st.selectbox("🌐 Translate image description", ["None", "Hindi","Kannada","Malayalam","Tamil", "Telugu"], key="img_trans2")
        if lang != "None":
            with st.spinner(f"🌐 Translating to {lang}…"):
                translated = chatbot.translate_text(desc, lang)
            st.markdown(f"### 🔠 Translated Description ({lang}):")
            st.write(translated)

    st.subheader("YouTube Video Analyzer")
    youtube_url = st.text_input("Enter YouTube Video URL")
    if youtube_url:
        with st.spinner("📜 Extracting transcript..."):
            transcript = video_processor.get_youtube_transcript(youtube_url)

        if "Error" not in transcript:
            st.text_area("📄 Transcript", transcript[:2000], height=200)

            with st.spinner("🧠 Summarizing..."):
                summary = video_processor.summarize_transcript_with_gemini(transcript)
            st.subheader("📝 Summary")
            st.write(summary)
            lang = st.selectbox("🌐 Translate video summary", ["None", "Hindi","Kannada","Malayalam","Tamil", "Telugu"], key="vid_trans")
            if lang != "None":
                with st.spinner(f"🌐 Translating to {lang}…"):
                    translated = chatbot.translate_text(summary, lang)
                st.markdown(f"### 🔠 Translated Summary ({lang}):")
                st.write(translated)

            # Optional: Ask question on video
            query = st.text_input("Ask a question about the video:")
            if query:
                prompt = f"Answer this question based on the following transcript:\n\nTranscript: {transcript}\n\nQuestion: {query}"
                with st.spinner("🤖 Answering from the transcript…"):
                    answer = chatbot.get_gemini_reply(prompt)
                st.write("🤖", answer)

        else:
            st.error(transcript)

# AI Notes
with tab3:
    text_input = st.text_area("Paste content to convert into notes:")
    if text_input:
        with st.spinner("📝 Generating your notes…"):
            summary = chatbot.get_gemini_reply(f"Make AI-generated notes for: {text_input}")
        st.success(summary)
        st.session_state["notes"] = summary

# Download
with tab4:
    if "notes" in st.session_state:
        path = notes_generator.generate_notes(st.session_state["notes"])
        with open(path, "rb") as f:
            st.download_button("Download Notes as PDF", f, file_name="ai_notes.pdf")
    else:
        st.info("Generate notes first in 'AI Notes' tab.")

# History
with st.sidebar:
    st.markdown("### 🕘 Chat History")
    history = chat_history.load_history(username)
    if history:
        for item in reversed(history[-10:]):
            st.markdown(f"**Q:** {item['q']}")
            st.markdown(f"**A:** {item['a']}")
            st.markdown("---")
    else:
        st.info("No chat history yet.")

