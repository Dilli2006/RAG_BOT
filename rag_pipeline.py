"""
RAG Pipeline — Core retrieval-augmented generation logic.
Supports PDF, TXT, MD, and DOCX ingestion.
"""

import os
import uuid
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    Docx2txtLoader,
)
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate


CHROMA_DIR = "./chroma_db"
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}

SYSTEM_PROMPT = PromptTemplate(
    input_variables=["context", "chat_history", "question"],
    template="""You are a knowledgeable assistant that answers questions based on the provided documents.
Use the retrieved context to give accurate, helpful answers. If the context doesn't contain
enough information to fully answer the question, acknowledge this and provide what you can.

Context from documents:
{context}

Chat History:
{chat_history}

Question: {question}

Answer thoughtfully and cite relevant parts of the context when possible:"""
)


def get_loader(file_path: str):
    ext = Path(file_path).suffix.lower()
    loaders = {
        ".pdf": PyPDFLoader,
        ".txt": TextLoader,
        ".md": UnstructuredMarkdownLoader,
        ".docx": Docx2txtLoader,
    }
    loader_cls = loaders.get(ext)
    if not loader_cls:
        raise ValueError(f"Unsupported file type: {ext}")
    return loader_cls(file_path)


class RAGPipeline:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), temperature=0.2)
        self.vectorstore: Optional[Chroma] = None
        self.sessions: dict[str, ConversationalRetrievalChain] = {}
        self._load_existing_vectorstore()

    def _load_existing_vectorstore(self):
        if Path(CHROMA_DIR).exists():
            self.vectorstore = Chroma(
                persist_directory=CHROMA_DIR,
                embedding_function=self.embeddings
            )

    def ingest_document(self, file_path: str) -> dict:
        """Load, chunk, embed, and store a document."""
        loader = get_loader(file_path)
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
            separators=["\n\n", "\n", ".", " ", ""]
        )
        chunks = splitter.split_documents(documents)

        # Tag each chunk with source metadata
        for chunk in chunks:
            chunk.metadata["doc_id"] = str(uuid.uuid4())
            chunk.metadata["source_file"] = Path(file_path).name

        if self.vectorstore is None:
            self.vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                persist_directory=CHROMA_DIR
            )
        else:
            self.vectorstore.add_documents(chunks)

        return {
            "file": Path(file_path).name,
            "chunks": len(chunks),
            "pages": len(documents),
        }

    def get_chain(self, session_id: str) -> ConversationalRetrievalChain:
        """Get or create a conversational chain for a session."""
        if session_id not in self.sessions:
            if self.vectorstore is None:
                raise ValueError("No documents ingested yet. Please upload a document first.")

            retriever = self.vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={"k": 5, "fetch_k": 10}
            )
            memory = ConversationBufferWindowMemory(
                memory_key="chat_history",
                return_messages=True,
                output_key="answer",
                k=6
            )
            self.sessions[session_id] = ConversationalRetrievalChain.from_llm(
                llm=self.llm,
                retriever=retriever,
                memory=memory,
                combine_docs_chain_kwargs={"prompt": SYSTEM_PROMPT},
                return_source_documents=True,
                verbose=False
            )
        return self.sessions[session_id]

    def chat(self, session_id: str, question: str) -> dict:
        """Send a message and get a response with sources."""
        chain = self.get_chain(session_id)
        result = chain.invoke({"question": question})

        sources = []
        seen = set()
        for doc in result.get("source_documents", []):
            src = doc.metadata.get("source_file", "unknown")
            page = doc.metadata.get("page", None)
            key = f"{src}:{page}"
            if key not in seen:
                seen.add(key)
                sources.append({
                    "file": src,
                    "page": page,
                    "snippet": doc.page_content[:200] + "..."
                })

        return {
            "answer": result["answer"],
            "sources": sources[:3]
        }

    def clear_session(self, session_id: str):
        """Clear chat history for a session."""
        if session_id in self.sessions:
            del self.sessions[session_id]

    def get_document_count(self) -> int:
        if self.vectorstore is None:
            return 0
        return self.vectorstore._collection.count()
