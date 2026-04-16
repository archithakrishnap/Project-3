from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from datetime import datetime
import os


# -----------------------------
# STEP 1: Load PDFs
# -----------------------------
def load_pdfs(file_paths):
    documents = []

    for file_path in file_paths:

        # ✅ Validate file existence
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"❌ File not found: {file_path}")

        loader = PyPDFLoader(file_path)
        docs = loader.load()

        # ✅ Clean filename extraction (cross-platform)
        filename = os.path.basename(file_path)

        for doc in docs:
            doc.metadata["filename"] = filename
            doc.metadata["source"] = file_path  # full path (optional but useful)

        documents.extend(docs)

    return documents


# -----------------------------
# STEP 2: Split into Chunks
# -----------------------------
def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,     # good balance for small PDFs
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    # ✅ Add chunk index (helps debugging & tracing)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i

    return chunks


# -----------------------------
# STEP 3: Attach Metadata
# -----------------------------
def attach_metadata(chunks, source_type="notes"):
    upload_date = datetime.now().strftime("%Y-%m-%d")

    for chunk in chunks:
        chunk.metadata["upload_date"] = upload_date
        chunk.metadata["source_type"] = source_type

        # ✅ Normalize page number safely
        chunk.metadata["page_number"] = chunk.metadata.get("page", None)

    return chunks