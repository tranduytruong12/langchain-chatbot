from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from dotenv import load_dotenv

import os
import shutil

# ========================
# 1. Load ENV
# ========================
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ========================
# 2. Load Documents
# ========================
loader = DirectoryLoader(
    path="./data",
    glob="**/*.pdf",
    loader_cls=PyPDFLoader,
    show_progress=True,
    use_multithreading=True
)

docs = loader.load()
print(f"Loaded {len(docs)} pages")

# ========================
# 3. Split Documents
# ========================
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    add_start_index=True
)

chunks = text_splitter.split_documents(docs)
print(f"Split into {len(chunks)} chunks")

# ========================
# 4. Embedding
# ========================
embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_key=OPENAI_API_KEY
)

# ========================
# 5. Reset DB
# ========================
persist_directory = "./data/chroma"

if os.path.exists(persist_directory):
    shutil.rmtree(persist_directory)

# ========================
# 6. Vector Store
# ========================
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    collection_name="rag_documents",
    persist_directory=persist_directory
)

# ========================
# 7. Retriever
# ========================
retriever = vector_store.as_retriever(
    search_type="mmr",  #
    search_kwargs={"k": 5, "fetch_k": 20}
)

# ========================
# 8. Format function
# ========================
def format_docs(docs) -> str:
    return "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')} | Page: {doc.metadata.get('page', 'N/A')}]\n{doc.page_content}"
        for doc in docs
    )

# ========================
# 9. Prompt
# ========================
prompt = ChatPromptTemplate.from_template(
    """
You are a helpful AI assistant.

Answer ONLY using the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{question}

Answer (with sources including pages number and name of the document used):
"""
)

# ========================
# 10. LLM
# ========================
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    openai_api_key=OPENAI_API_KEY
)

# ========================
# 11. LCEL RAG Chain
# ========================
rag_chain = (
    {
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnableLambda(lambda x: x)
    }
    | prompt
    | llm
    | StrOutputParser()
)

# ========================
# 12. Run
# ========================
query = "Tell me about evaluation metrics of RAG system?"

response = rag_chain.invoke(query)

print("\nFinal Answer:\n")
print(response)