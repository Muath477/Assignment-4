import os
import sys
import urllib.request
import ssl
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
import warnings
warnings.filterwarnings("ignore")

# Force UTF-8 encoding for Windows terminal
sys.stdout.reconfigure(encoding='utf-8')

# Bypass SSL certificate verification for URL downloads
ssl._create_default_https_context = ssl._create_unverified_context

def main():
    print("==================================================")
    print("Assignment 4: Semantic Search (Indexing and Retrieval)")
    print("==================================================")
    
    # Optional Step: Downloading another document of our choice
    # Here we choose the famous "LoRA: Low-Rank Adaptation of Large Language Models" paper.
    url = "https://arxiv.org/pdf/2106.09685.pdf"
    file_path = "lora_paper.pdf"
    
    if not os.path.exists(file_path):
        print(f"\n[1/5] Downloading the LoRA paper PDF from {url}...")
        urllib.request.urlretrieve(url, file_path)
    else:
        print(f"\n[1/5] File {file_path} already exists. Skipping download.")

    # ---------------------------------------------------------
    # 1. Documents and document loaders
    # ---------------------------------------------------------
    print("\n[2/5] Loading the PDF & Splitting the document...")
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    print(f"Loaded {len(docs)} pages.")

    # Splitting into smaller chunks for proper semantic retrieval
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200, 
        add_start_index=True
    )
    all_splits = text_splitter.split_documents(docs)
    print(f"Split the document into {len(all_splits)} chunks.")

    # ---------------------------------------------------------
    # 2. Embeddings
    # ---------------------------------------------------------
    print("\n[3/5] Initializing HuggingFace Embeddings model...")
    # We use all-mpnet-base-v2 just like in the lesson
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

    # ---------------------------------------------------------
    # 3. Vector stores
    # ---------------------------------------------------------
    print("\n[4/5] Storing vectors in InMemoryVectorStore...")
    vector_store = InMemoryVectorStore(embeddings)
    ids = vector_store.add_documents(documents=all_splits)
    print(f"Successfully added {len(ids)} document chunks to the vector store.")

    # ---------------------------------------------------------
    # 4. Retrievers / Queries
    # ---------------------------------------------------------
    print("\n[5/5] Performing Retrieval Queries...")
    
    # Query A: Similarity Search
    query1 = "What is LoRA and how does it reduce the number of trainable parameters?"
    print(f"\n---> Query 1: '{query1}'")
    results1 = vector_store.similarity_search(query1)
    if results1:
        print("Result (Top 1):")
        print(results1[0].page_content)
        
    # Query B: Similarity Search with Score
    query2 = "Does LoRA add inference latency compared to full fine-tuning?"
    print(f"\n---> Query 2: '{query2}'")
    results2 = vector_store.similarity_search_with_score(query2)
    if results2:
        doc, score = results2[0]
        # Distance metric (varies inversely with similarity)
        print(f"Result (Top 1 | Score: {score:.4f}):")
        print(doc.page_content)

    # Query C: Using as_retriever
    print("\n---> Using vector_store.as_retriever() in Batch mode:")
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 1},
    )
    retriever_results = retriever.batch([
        "What are the main advantages of LoRA?",
        "What is the rank r in LoRA?"
    ])
    
    for idx, res in enumerate(retriever_results):
        print(f"\nBatch Query {idx+1} Result:")
        print(res[0].page_content)

    print("\n==================================================")
    print("Assignment completed successfully!")
    print("==================================================")

if __name__ == "__main__":
    main()
