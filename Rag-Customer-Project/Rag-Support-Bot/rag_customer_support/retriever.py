from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "customer_support"

# These are loaded once when the module is imported
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(
    persist_directory=PERSIST_DIR,
    embedding_function=embeddings,
    collection_name=COLLECTION_NAME
)

def get_retriever(k=4):
    return vectorstore.as_retriever(search_kwargs={"k": k})