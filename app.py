import streamlit as st
import time

from rag import answer_question

st.set_page_config(
    page_title="Upwork API Support Bot"
)

st.title("🤖 Upwork API Support Bot")

question = st.text_input(
    "Ask a question about the Upwork API"
)

if st.button("Submit"):

    if question:

        start = time.time()

        answer, docs = answer_question(question)

        end = time.time()

        latency = round(end - start, 2)

        st.subheader("Answer")
        st.write(answer)

        st.subheader("Source Chunks")

        for i, doc in enumerate(docs, start=1):

            st.markdown(f"### Chunk {i}")

            st.code(
                doc.page_content[:500]
            )

        st.subheader("Latency")

        st.write(
            f"{latency} seconds"
        )