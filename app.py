"""Streamlit frontend. Run with: streamlit run app.py"""

import streamlit as st

import backend

st.set_page_config(page_title="RAG — course materials")
st.title("Questions about the course materials")

counter = st.empty()

ready = backend.model_available()
if not ready:
    st.warning(f"Model not available. Start Ollama and run `ollama pull {backend.MODEL}`.")

with st.expander("Add new documents"):
    uploads = st.file_uploader("Choose PDF files", type="pdf", accept_multiple_files=True)
    for f in uploads or []:
        if backend.save_upload(f.name, f.getvalue()):
            st.success(f"Added: {f.name}")
        else:
            st.error(f"{f.name} is not a valid PDF file.")

n_documents = len(backend.list_documents())
counter.caption(f"In the collection: {n_documents} PDF document{'' if n_documents == 1 else 's'}")

question = st.text_input("Your question (English or Polish)", placeholder="e.g. What is Belady's anomaly?")

if st.button("Ask", type="primary", disabled=not question or not ready):
    if not backend.index_is_current():
        with st.spinner("Indexing documents (on first run or after the files change)…"):
            n = backend.build_index()
        st.info(f"Indexed {n} passages.")
    with st.spinner("Searching for an answer and checking it against the sources…"):
        result = backend.answer(question)

    st.subheader("Answer")
    if result.found:
        st.write(result.text)
    else:
        st.info(result.text)
    for w in result.warnings:
        st.warning(w)
    if result.sources:
        st.subheader("Sources")
        for s in result.sources:
            with st.expander(f"[{s.number}] {s.document}, p. {s.page} (relevance {s.score:.2f})"):
                st.write(s.text)
