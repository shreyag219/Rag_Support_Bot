# ingest.py
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

PDF_PATH = "knowledge_base.pdf"   # replace with your PDF
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
COLLECTION_NAME = "customer_support"
PERSIST_DIR = "./chroma_db"

def load_and_chunk(pdf_path):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    return chunks

def create_vectorstore(chunks):
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
        collection_name=COLLECTION_NAME
    )
    return vectorstore

if __name__ == "__main__":
    chunks = load_and_chunk(PDF_PATH)
    print(f"Created {len(chunks)} chunks")
    vectorstore = create_vectorstore(chunks)
    print("Vector store saved to", PERSIST_DIR)