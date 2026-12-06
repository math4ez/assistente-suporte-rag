import streamlit as st

from app.assistant import SupportAssistant


@st.cache_resource
def load_assistant() -> SupportAssistant:
    return SupportAssistant()


assistant = load_assistant()
st.set_page_config(page_title="Assistente de suporte com RAG", layout="wide")
st.title("Assistente de suporte com RAG")
st.caption("Respostas fundamentadas em procedimentos fictícios de TI, com fontes e fallback para chamado.")

question = st.text_input(
    "Qual é a sua dúvida?",
    placeholder="Ex.: Minha VPN não conecta quando trabalho de casa",
)
if st.button("Consultar base de conhecimento", type="primary") and question.strip():
    result = assistant.ask(question)
    st.write(result.answer)
    st.caption(f"Modo: {result.mode} · confiança de recuperação: {result.confidence:.2f}")
    if result.sources:
        st.subheader("Fontes consultadas")
        for source in result.sources:
            with st.expander(f"{source.title} — {source.section}"):
                st.write(source.excerpt)
                st.caption(source.source)
    st.subheader("Texto sugerido para chamado")
    st.code(result.suggested_ticket or "", language=None)
