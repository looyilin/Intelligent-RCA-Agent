from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

print("Waking up the AI Diagnostic Memory...")

# Step 1: Initialize the exact same math model we used to build the database
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Step 2: Connect to your saved database folder
vector_db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

# Step 3: Simulate a factory floor crisis!
query = "The machine's temperature difference just dropped below 8.6 K and the rotational speed is 1350 rpm. What is the failure and what is the SOP?"
print(f"\n🚨 ALERT INCOMING: '{query}'\n")

# Step 4: Search the vector database for the top 2 closest engineering rules
print("Searching the semantic pipeline for a match...\n")
results = vector_db.similarity_search(query, k=5)

print("--- DIAGNOSTIC KNOWLEDGE RETRIEVED ---\n")
for i, result in enumerate(results):
    print(f"Match {i+1}:")
    print(result.page_content)
    print("\n" + "="*60 + "\n")