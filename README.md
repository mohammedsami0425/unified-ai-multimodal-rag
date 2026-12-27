# SAM AI — Personal Multi-Tool AI

Sam's personal AI tool: nine specialist modes in one premium dark navy/yellow Streamlit app, speed-first: if `GROQ_API_KEY` is added to Secrets, Groq becomes the default engine (llama-3.1-8b-instant for chat, llama-3.3-70b-versatile for quality modes, both configurable) with real token streaming; Gemini is the vision engine and fallback (runtime-discovered flash-lite-first for chat / newest Flash for quality, per-model quota fall-through — free-tier quota is per model, so a 429 moves to the next candidate — plus hard timeouts and background discovery warm-up). OpenRouter also activates if `OPENROUTER_API_KEY` is added. Gemini alone is enough.

**Tools:** 💬 Smart Chat (memory + real token streaming) · 📄 Document Brain (PDF/DOCX/TXT/CSV Q&A with [Chunk n] citations) · 🖼️ Image Lab (describe/OCR/translate/solve/captions) · ▶️ YouTube Brain (transcript summary + Q&A) · 📝 Notes Forge (notes/flashcards/cheat sheets) · 🌐 Translator · 💻 Code Helper · 🎯 Interview Prep (mock Q&A, STAR polish, JD decode) · ✉️ Email & Resume polisher. Session outputs download as markdown.

Live: https://unified-ai-multimodal-rag.streamlit.app/

---

# Unified AI Multi-modal Chatbot

A Streamlit application that lets you chat with content in many formats — **PDF, DOCX and CSV documents, images, and YouTube videos** — powered by Google's **Gemini Flash** models (resolved at runtime from the models your API key can access, with automatic fallback), with multilingual translation, downloadable AI notes, and per-user chat history.

Built as a B.Tech major project at ACE Engineering College (CSE – Data Science) and published in the *World Journal of Advanced Engineering Technology and Sciences* (2025).

## Features

- **Document Q&A** — upload PDF / DOCX / CSV files; text is extracted with LangChain document loaders and passed as context to Gemini for grounded answers (RAG-style retrieval over the uploaded content).
- **Image insights** — upload an image or paste an image URL; Gemini Vision describes it in detail.
- **YouTube analysis** — paste a video URL to extract its transcript, get a summary, and ask questions about the video.
- **Multilingual output** — translate answers, image descriptions and summaries into Hindi, Telugu, Tamil, Kannada, Malayalam, Spanish, Korean or French.
- **AI notes** — turn any content into structured notes and download them as a PDF.
- **Chat history** — conversations are saved per username and shown in the sidebar.

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI<br/>app.py]
    UI --> DOC[doc_processor<br/>PDF/DOCX/CSV loaders]
    UI --> IMG[image_processor<br/>Pillow + Gemini Vision]
    UI --> VID[video_processor<br/>YouTube transcript API]
    DOC --> BOT[chatbot<br/>Gemini Flash]
    IMG --> BOT
    VID --> BOT
    BOT --> UI
    UI --> NOTES[notes_generator<br/>FPDF export]
    UI --> HIST[chat_history<br/>JSON history]
```

## Tech stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| LLM / Vision | Google Gemini Flash, runtime-discovered with fallback (`google-generativeai`) |
| Document loading | LangChain Community loaders (PyPDF, CSV, Docx2txt) |
| Video | youtube-transcript-api, pytube, OpenCV (frame extraction) |
| Images | Pillow, requests |
| Notes export | fpdf2 |

## Project structure

```
unified-ai-multimodal-rag/
├── app.py                  # Streamlit entry point (4 tabs)
├── requirements.txt
├── .env.example            # copy to .env and add your key
├── modules/
│   ├── chatbot.py          # Gemini chat, RAG-style QA, translation
│   ├── doc_processor.py    # PDF/DOCX/CSV extraction + QA
│   ├── image_processor.py  # image description (upload / URL)
│   ├── video_processor.py  # YouTube transcript, summary, frames
│   ├── notes_generator.py  # AI notes → PDF
│   └── chat_history.py     # per-user JSON history
└── docs/
    └── published-paper.pdf
```

## Getting started

Prerequisites: Python 3.10+ and a Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey).

```bash
git clone https://github.com/<your-username>/unified-ai-multimodal-rag.git
cd unified-ai-multimodal-rag

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env            # then edit .env and set GOOGLE_API_KEY
streamlit run app.py
```

Open http://localhost:8501.

## Publication

> P. Chiranjeevi, N. Kalluri, S. S. Gurubhagavatula, A. Kuncham and **M. Sami**, "Unified AI Multi-modal Chatbot," *World Journal of Advanced Engineering Technology and Sciences*, 2025, 15(02), 089–097. DOI: [10.30574/wjaets.2025.15.2.0513](https://doi.org/10.30574/wjaets.2025.15.2.0513) (CC BY 4.0). PDF included in [`docs/`](docs/published-paper.pdf).

## Authors

Team project — Department of CSE (Data Science), ACE Engineering College, Hyderabad:

- P Chiranjeevi
- Nagalaxmi Kalluri
- Sai Saket Gurubhagavatula (corresponding author)
- Abhishek Kuncham
- Mohammed Sami

## Roadmap

- Vector-store retrieval (FAISS embeddings + chunking) for large documents, as described in the paper
- OCR pipeline for text-heavy images
- Streaming responses and session-based history

## License

No license file yet — all rights reserved by the authors pending team agreement. The published paper PDF is CC BY 4.0 as noted above.
