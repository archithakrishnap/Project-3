# rag.py

import os
import sys

# Fix import path for document_loader
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from document_loader import load_pdfs, split_documents, attach_metadata

from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import PromptTemplate


# -----------------------------
# STEP 1: File Paths (FIXED ✅)
# -----------------------------
pdf_files = [
    "data/MS_Dhoni.pdf",
    "data/Virat_Kohli.pdf"
]

print("\n📁 Checking file paths...")
for file in pdf_files:
    print(file, "→", os.path.exists(file))


# -----------------------------
# STEP 2: Load + Process PDFs
# -----------------------------
print("\n📥 Loading PDFs...")
docs = load_pdfs(pdf_files)
print(f"Loaded {len(docs)} pages")

print("\n✂️ Splitting into chunks...")
chunks = split_documents(docs)
print(f"Created {len(chunks)} chunks")

print("\n🏷️ Attaching metadata...")
chunks = attach_metadata(chunks, source_type="research_paper")


# -----------------------------
# STEP 3: Embeddings
# -----------------------------
embeddings = OllamaEmbeddings(model="nomic-embed-text")


# -----------------------------
# STEP 4: Vector Store
# -----------------------------
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)


# -----------------------------
# STEP 5: Prompt (STRICT ✅)
# -----------------------------
prompt = PromptTemplate(
    template="""
You are a helpful AI assistant.

Answer ONLY using the provided context.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{question}

Answer:
""",
    input_variables=["context", "question"]
)


# -----------------------------
# STEP 6: LLM
# -----------------------------
llm = ChatOllama(model="qwen2.5:1.5b")


# -----------------------------
# STEP 7: RAG Pipeline (FIXED 🔥)
# -----------------------------
def rag_pipeline(question):

    question_lower = question.lower()

    # 🎯 FILTER BEFORE RETRIEVAL (CRITICAL FIX)
    if "dhoni" in question_lower:
        docs = vectorstore.similarity_search(
            question,
            k=2,
            filter={"filename": "MS_Dhoni.pdf"}
        )

    elif "kohli" in question_lower:
        docs = vectorstore.similarity_search(
            question,
            k=3,   # increase pool
            filter={"filename": "Virat_Kohli.pdf"}
        )   

    else:
        docs = vectorstore.similarity_search(question, k=3)

    # 🛑 fallback (important)
    if not docs:
        docs = vectorstore.similarity_search(question, k=2)

    context = "\n\n".join([doc.page_content for doc in docs])

    formatted_prompt = prompt.format(
        context=context,
        question=question
    )

    response = llm.invoke(formatted_prompt)

    return docs, response.content


# -----------------------------
# STEP 8: Test Questions
# -----------------------------
questions = [
    "Who is MS Dhoni?",
    "What are Virat Kohli's achievements?",
    "Which trophies did Dhoni win?"
]


# -----------------------------
# STEP 9: Run
# -----------------------------
for q in questions:
    print("\n" + "="*50)
    print(f"❓ Question: {q}")

    docs, answer = rag_pipeline(q)

    print("\n🔍 Retrieved Chunks:")
    for i, doc in enumerate(docs):
        print(f"{i+1}. ({doc.metadata.get('filename')}) {doc.page_content[:150]}...")

    print("\n🤖 Answer:")
    print(answer)

print("\n✅ RAG Pipeline Execution Completed!")