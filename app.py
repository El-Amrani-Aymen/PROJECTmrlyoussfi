"""Point 5 : interface Streamlit (chargement du PDF, photos, questions, réponses avec sources)."""
import uuid
from pathlib import Path

import streamlit as st

from agent import PHOTO_DIR, ask, rag, with_photo
from ingestion import MEDIA_DIR, ingest

st.set_page_config(page_title="RAG multimodal agentique", layout="wide")
st.title("RAG multimodal agentique")

# st.session_state survit aux ré-exécutions du script à chaque interaction
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())  # une conversation = une mémoire d'agent
    st.session_state.history = []

with st.sidebar:
    pdf = st.file_uploader("Charger un PDF", type="pdf")
    if pdf and st.button("Indexer le PDF"):
        MEDIA_DIR.mkdir(exist_ok=True)
        path = MEDIA_DIR / pdf.name
        path.write_bytes(pdf.getvalue())
        with st.status("Indexation en cours…", expanded=True) as status:
            ingest(str(path), progress=st.write)
            status.update(label="PDF indexé", state="complete")
    mode = st.radio("Mode", ["Agent (LangChain)", "RAG simple"])


def show(answer: str, sources: list[dict]) -> None:
    st.markdown(answer)
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for s in sources:
                st.caption(f"Page {s['page']} · {s['type']}")
                if s["image_path"]:
                    st.image(s["image_path"], width=500)
                else:
                    st.text(s["text"][:600])


for role, answer, sources, photo in st.session_state.history:
    with st.chat_message(role):
        if photo:
            st.image(photo, width=300)
        show(answer, sources)

prompt = st.chat_input("Pose une question (bouton + pour joindre une photo)",
                       accept_file=True, file_type=["png", "jpg", "jpeg", "webp"])
if prompt:
    question = prompt.text or "Que montre cette photo et que dois-je vérifier ?"
    photo_path = None
    if prompt.files:
        PHOTO_DIR.mkdir(parents=True, exist_ok=True)
        file = prompt.files[0]
        photo_path = str(PHOTO_DIR / f"{uuid.uuid4().hex[:8]}{Path(file.name).suffix.lower()}")
        Path(photo_path).write_bytes(file.getvalue())

    with st.chat_message("user"):
        if photo_path:
            st.image(photo_path, width=300)
        st.markdown(question)
    with st.chat_message("assistant"), st.spinner("Analyse de la photo, recherche et génération…"):
        asked, figures = (with_photo(question, photo_path) if photo_path else (question, []))
        if mode == "RAG simple":
            answer, sources = rag(asked)
        else:
            answer, sources = ask(asked, st.session_state.thread_id)
        sources = figures + sources
        show(answer, sources)
    st.session_state.history += [("user", question, [], photo_path), ("assistant", answer, sources, None)]