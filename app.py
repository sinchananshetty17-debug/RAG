import streamlit as st

from services.rag import RAGService


st.set_page_config(
    page_title="Resume RAG Assistant",
    page_icon="📄",
    layout="centered"
)


st.title("📄 Resume RAG Assistant")
st.write("Ask questions about the resume.")


@st.cache_resource
def load_chain():
    return RAGService()


try:
    rag = load_chain()

except Exception as e:
    st.error(f"Failed to initialize the application: {e}")
    st.stop()


question = st.text_input(
    "Ask a question about the resume:"
)


if st.button("Ask"):

    if not question.strip():
        st.warning("Please enter a question.")

    else:
        try:
            result = rag.ask(question)

            st.subheader("Answer")
            st.write(result["answer"])

            st.caption(
                f"Response time: "
                f"{result['response_time']:.2f} seconds"
            )

        except Exception as e:
            st.error(f"Error: {e}")