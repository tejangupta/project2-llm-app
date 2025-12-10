import os

import streamlit as st
from transformers import pipeline
from PyPDF2 import PdfReader
import docx
from bs4 import BeautifulSoup

# Optional closed-source backend (for Q4)
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


# ---------------------- LLM BACKENDS ---------------------- #

@st.cache_resource(show_spinner=True)
def load_open_source_llm():
    """
    Load an open-source text2text model.
    Use a SMALL model so it runs on Streamlit Cloud.
    """
    model_name = "google/flan-t5-small"
    return pipeline("text2text-generation", model=model_name)


def call_open_source_llm(prompt: str, max_new_tokens: int = 256) -> str:
    llm = load_open_source_llm()
    output = llm(prompt, max_new_tokens=max_new_tokens)[0]["generated_text"]
    return output


def call_closed_source_llm(prompt: str, max_new_tokens: int = 400) -> str:
    """
    Closed-source example using OpenAI (for Question 4).
    Requires:
      - `openai` package installed
      - OPENAI_API_KEY set in environment
    """
    if not OPENAI_AVAILABLE:
        return (
            "Closed-source backend not available: 'openai' package "
            "is not installed on this deployment."
        )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return (
            "OPENAI_API_KEY is not set. Please set the API key in the "
            "environment to use the closed-source backend."
        )

    client = OpenAI(api_key=api_key)
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_new_tokens,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error calling closed-source LLM API: {e}"


# ---------------------- FILE PARSING ---------------------- #

def extract_text_from_txt(uploaded_file) -> str:
    return uploaded_file.read().decode("utf-8", errors="ignore")


def extract_text_from_pdf(uploaded_file) -> str:
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text


def extract_text_from_docx(uploaded_file) -> str:
    document = docx.Document(uploaded_file)
    return "\n".join(p.text for p in document.paragraphs)


def extract_text_from_html(uploaded_file) -> str:
    html = uploaded_file.read().decode("utf-8", errors="ignore")
    soup = BeautifulSoup(html, "html.parser")
    return soup.get_text(separator="\n")


def extract_text(uploaded_file) -> str:
    """
    Detect file type from extension and route to the right parser.
    Supports: txt, pdf, doc, docx, html, htm.
    """
    if uploaded_file is None:
        return ""

    uploaded_file.seek(0)
    filename = uploaded_file.name.lower()

    if filename.endswith(".txt"):
        return extract_text_from_txt(uploaded_file)
    elif filename.endswith(".pdf"):
        return extract_text_from_pdf(uploaded_file)
    elif filename.endswith(".docx") or filename.endswith(".doc"):
        return extract_text_from_docx(uploaded_file)
    elif filename.endswith(".html") or filename.endswith(".htm"):
        return extract_text_from_html(uploaded_file)
    else:
        return ""  # unsupported type


# ---------------------- PROMPTS ---------------------- #

def build_qa_prompt(question: str, context: str) -> str:
    if context.strip():
        return (
            "You are an assistant answering questions using the given document.\n"
            "Use ONLY the information in the context. If the answer is not in the "
            "context, say you don't know.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )
    else:
        return (
            "You are a helpful assistant.\n"
            f"Question: {question}\n"
            "Answer:"
        )


def build_abbrev_prompt(context: str) -> str:
    return (
        "You are given the text of a scientific article.\n"
        "Extract abbreviations and their expanded forms.\n"
        "Return a bullet list, each line in the format:\n"
        "ABC: full term\n\n"
        "If you are not sure about an abbreviation, skip it.\n\n"
        f"Article text:\n{context}\n"
    )


# ---------------------- STREAMLIT UI ---------------------- #

st.set_page_config(page_title="Web-Based LLM App", layout="centered")

st.title("Project 2: Build Your Own Web-Based LLM App")

# Model selector for Q1 + Q4
backend = st.sidebar.radio(
    "Model backend",
    ["Open-source (Flan-T5-small)", "Closed-source (OpenAI API)"],
    help=(
        "Open-source runs locally on this server. Closed-source uses an external "
        "API (for Question 4). If the API key is missing, a message will appear."
    ),
)

st.header("Question 1: App Development")

st.subheader("Input to AI")
question = st.text_input("Enter your question:")

uploaded_file = st.file_uploader(
    "Upload attachment (optional, txt/pdf/doc/docx/html):",
    type=["txt", "pdf", "doc", "docx", "html", "htm"],
)

if uploaded_file is not None:
    st.caption(f"Uploaded file: **{uploaded_file.name}**")

MAX_CHARS = 6000  # truncate long documents for safety


def run_backend(prompt: str) -> str:
    if backend.startswith("Open-source"):
        return call_open_source_llm(prompt)
    else:
        return call_closed_source_llm(prompt)


if st.button("Ask AI"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Reading document and generating answer..."):
            context = extract_text(uploaded_file) if uploaded_file else ""
            context = context[:MAX_CHARS]
            prompt = build_qa_prompt(question, context)
            answer = run_backend(prompt)

        st.subheader("AI Response")
        st.write(answer)

# ---------------------- QUESTION 2 UI ---------------------- #

st.markdown("---")
st.header("Question 2: Case Study – Abbreviation Index")

st.write(
    "Upload a scientific article (e.g., Article1.pdf) and click the button "
    "to generate an abbreviation index in the form `ABC: full term`."
)

if st.button("Generate Abbreviation Index"):
    if uploaded_file is None:
        st.warning("Please upload an article file first.")
    else:
        with st.spinner("Extracting abbreviations from the article..."):
            context = extract_text(uploaded_file)
            context = context[:MAX_CHARS]
            prompt = build_abbrev_prompt(context)
            abbrev_answer = run_backend(prompt)

        st.subheader("Abbreviation Index")
        st.write(abbrev_answer)

# ---------------------- FOOTER ---------------------- #

st.markdown("---")
st.caption(
    "Open-source backend: google/flan-t5-small via HuggingFace Transformers.  \n"
    "Closed-source backend: OpenAI GPT-4o-mini via API (if configured)."
)
