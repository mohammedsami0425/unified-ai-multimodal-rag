import os
import tempfile
from langchain_community.document_loaders import PyPDFLoader, CSVLoader, Docx2txtLoader
from modules.chatbot import get_gemini_rag_reply

def process_documents(uploaded_files):
    all_text = ""

    for file in uploaded_files:
        suffix = os.path.splitext(file.name)[1]

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(file.read())
            temp_file_path = temp_file.name

        if suffix == ".pdf":
            loader = PyPDFLoader(temp_file_path)
        elif suffix == ".csv":
            loader = CSVLoader(file_path=temp_file_path)
        elif suffix == ".docx":
            loader = Docx2txtLoader(temp_file_path)
        else:
            continue

        docs = loader.load()
        text = "\n".join([doc.page_content for doc in docs])
        all_text += text + "\n"

        os.remove(temp_file_path)

    return all_text

def answer_query(document_text, question):
    return get_gemini_rag_reply(document_text, question)
