import os
from pathlib import Path

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


# -----------------------------
# 1. Load Articles from Folder
# -----------------------------

DATA_PATH = "./data"

documents = []

for file_path in Path(DATA_PATH).glob("*.txt"):
    loader = TextLoader(str(file_path))
    documents.extend(loader.load())

print(f"Loaded {len(documents)} documents.")


# -----------------------------
# 2. Chunking
# -----------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=75
)

splits = text_splitter.split_documents(documents)

print(f"Created {len(splits)} chunks.")


# -----------------------------
# 3. Embeddings + Vector Store
# -----------------------------

embeddings = OllamaEmbeddings(model="llama3")  
# If available, better embedding model:
# OllamaEmbeddings(model="mxbai-embed-large")

vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


# -----------------------------
# 4. LLM
# -----------------------------

llm = ChatOllama(model="llama3")


# -----------------------------
# 5. Prompt Template
# -----------------------------

prompt = ChatPromptTemplate.from_template("""
You are an AI assistant answering questions strictly using the provided context.

Context:
{context}

Question:
{question}

If the answer is not present in the context, respond:
"I do not have enough information in the provided documents."

Answer:
""")


# -----------------------------
# 6. RAG Chain
# -----------------------------

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)


# -----------------------------
# 7. Interactive Mode
# -----------------------------

print("\n✅ RAG system ready! Type 'exit' to quit.\n")

while True:
    query = input("Ask a question: ")
    if query.lower() == "exit":
        break

    response = rag_chain.invoke(query)
    print("\n🤖 Answer:\n")
    print(response)
    print("\n" + "-" * 60 + "\n")