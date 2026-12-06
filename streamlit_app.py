import hashlib
import os
import uuid
from pathlib import Path

import streamlit as st

from app.assistant import SupportAssistant
from app.database import KnowledgeStore
from app.embeddings import FastEmbedProvider
from app.knowledge import parse_text_document
from app.microsoft_learn import MicrosoftLearnClient, MicrosoftLearnError
from app.uploads import parse_upload


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("ASSISTANT_DB_PATH", BASE_DIR / "data" / "interactions.db"))


@st.cache_resource
def load_services() -> tuple[SupportAssistant, KnowledgeStore, FastEmbedProvider, MicrosoftLearnClient]:
    knowledge_store = KnowledgeStore(DB_PATH)
    embedder = FastEmbedProvider()
    assistant = SupportAssistant(
        extra_documents=knowledge_store.load_documents(),
        embedder=embedder,
        precomputed_embeddings=knowledge_store.load_embeddings(embedder.model_name),
    )
    return assistant, knowledge_store, embedder, MicrosoftLearnClient()


assistant, knowledge_store, embedder, microsoft_learn = load_services()
st.set_page_config(page_title="Assistente de suporte com RAG", layout="wide")
st.title("Assistente de suporte com RAG")
st.caption(
    "Respostas fundamentadas em procedimentos de TI, com busca híbrida "
    "semântica/lexical, fontes, Microsoft Learn e fallback para chamado."
)
st.caption(
    f"Recuperação: {assistant.retrieval_mode} · "
    f"{len(assistant.documents)} documentos · "
    f"{sum(len(document.chunks) for document in assistant.documents)} trechos"
)

with st.sidebar:
    st.header("Base de conhecimento")
    uploaded_file = st.file_uploader(
        "Enviar documento",
        type=["txt", "md", "markdown", "pdf", "docx"],
        help="Limite de 5 MB. O documento é dividido em trechos e indexado.",
    )
    upload_title = st.text_input("Título (opcional)")
    upload_category = st.text_input("Categoria (opcional)", value="Documentos enviados")
    if uploaded_file is not None and st.button("Indexar documento", type="primary"):
        try:
            parsed = parse_upload(
                uploaded_file.name,
                uploaded_file.getvalue(),
                title=upload_title or None,
                category=upload_category or None,
            )
            if knowledge_store.find_by_hash(parsed.content_hash):
                st.warning("Este arquivo já foi indexado.")
            else:
                embeddings = (
                    assistant.encode_document(parsed.document)
                    if assistant.retrieval_mode == "hybrid"
                    else None
                )
                knowledge_store.save_document(
                    parsed.document,
                    filename=parsed.filename,
                    content_hash=parsed.content_hash,
                    embeddings=embeddings,
                    embedding_model=embedder.model_name if embeddings is not None else None,
                )
                if embeddings is not None:
                    for chunk, vector in zip(parsed.document.chunks, embeddings):
                        assistant.precomputed_embeddings[
                            (chunk.document_id, chunk.section, chunk.text)
                        ] = vector
                assistant.add_document(parsed.document)
                st.success(
                    f"Documento indexado em {len(parsed.document.chunks)} trecho(s)."
                )
                st.rerun()
        except ValueError as exc:
            st.error(str(exc))

    st.subheader("Fonte real")
    st.caption("Documentação oficial via Microsoft Learn MCP, sem chave de API.")
    external_query = st.text_input(
        "Buscar no Microsoft Learn",
        placeholder="Ex.: Outlook não sincroniza",
    )
    if st.button("Consultar Microsoft Learn") and external_query.strip():
        try:
            with st.spinner("Consultando a documentação oficial..."):
                st.session_state["external_results"] = microsoft_learn.search(
                    external_query, limit=3
                )
        except MicrosoftLearnError as exc:
            st.error(str(exc))
    for result in st.session_state.get("external_results", []):
        with st.expander(result.title):
            st.write(result.excerpt)
            st.markdown(f"[Abrir fonte oficial]({result.url})")
            if st.button("Importar para a base", key=f"import-{result.url}"):
                try:
                    markdown = microsoft_learn.fetch(result.url)
                    content_hash = hashlib.sha256(
                        (result.url + "\n" + markdown).encode("utf-8")
                    ).hexdigest()
                    if knowledge_store.find_by_hash(content_hash):
                        st.warning("Esta página já foi indexada.")
                    else:
                        document = parse_text_document(
                            document_id=f"microsoft-learn-{uuid.uuid4().hex[:8]}",
                            title=result.title,
                            category="Microsoft Learn",
                            source=result.url,
                            text=markdown,
                            origin="microsoft-learn",
                        )
                        embeddings = (
                            assistant.encode_document(document)
                            if assistant.retrieval_mode == "hybrid"
                            else None
                        )
                        knowledge_store.save_document(
                            document,
                            filename=result.url,
                            content_hash=content_hash,
                            embeddings=embeddings,
                            embedding_model=embedder.model_name if embeddings else None,
                        )
                        if embeddings is not None:
                            for chunk, vector in zip(document.chunks, embeddings):
                                assistant.precomputed_embeddings[
                                    (chunk.document_id, chunk.section, chunk.text)
                                ] = vector
                        assistant.add_document(document)
                        st.success("Página oficial importada e indexada.")
                        st.rerun()
                except MicrosoftLearnError as exc:
                    st.error(str(exc))

    st.subheader("Documentos")
    for document in assistant.documents:
        label = f"{document.title} · {len(document.chunks)} trecho(s)"
        if document.origin in {"upload", "microsoft-learn"}:
            with st.expander(label):
                st.caption(document.source)
                if st.button("Remover", key=f"delete-{document.document_id}"):
                    knowledge_store.delete_document(document.document_id)
                    assistant.remove_document(document.document_id)
                    st.rerun()
        else:
            st.caption(label)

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
                st.caption(
                    f"{source.source} · semântica {source.semantic_score} · "
                    f"lexical {source.lexical_score}"
                )
    st.subheader("Texto sugerido para chamado")
    st.code(result.suggested_ticket or "", language=None)
