import os
import shutil
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

print("Starting the Advanced Tagged NLP Semantic Pipeline...")

# ---------------------------------------------------------
# Step 1: Custom Data Ingestion & Metadata Tagging
# ---------------------------------------------------------
print("Loading and Parsing Diagnostic Rule Book...")
documents = []

# Read the raw text file
with open("Diagnostic_Rule_Book.txt", "r", encoding="utf-8") as file:
    raw_text = file.read()

# Split the document manually by your headers
sections = raw_text.split("### CLUSTER")

# Counters for your log
tag_counts = {"TWF": 0, "TRQ/SPD": 0, "PWF": 0, "SPD": 0, "TMP": 0, "HDF": 0, "OSF": 0, "NOM": 0, "GENERAL": 0}

for section in sections:
    if not section.strip():
        continue

    content = "### CLUSTER" + section

    # --- DYNAMIC METADATA TAGGING ---
    # Matches the headers in your Diagnostic Rule Book [cite: 1, 14, 30, 47, 62, 77, 94, 114]
    if "1: TWF" in section:
        metadata = {"cluster": "TWF"}
        tag_counts["TWF"] += 1
    elif "2: TRQ/SPD" in section:
        metadata = {"cluster": "TRQ/SPD"}
        tag_counts["TRQ/SPD"] += 1
    elif "3: PWF" in section:
        metadata = {"cluster": "PWF"}
        tag_counts["PWF"] += 1
    elif "4: SPD" in section:
        metadata = {"cluster": "SPD"}
        tag_counts["SPD"] += 1
    elif "5: TMP" in section:
        metadata = {"cluster": "TMP"}
        tag_counts["TMP"] += 1
    elif "10: HDF" in section:
        metadata = {"cluster": "HDF"}
        tag_counts["HDF"] += 1
    elif "11: OSF" in section:
        metadata = {"cluster": "OSF"}
        tag_counts["OSF"] += 1
    elif "NOM" in section:
        metadata = {"cluster": "NOM"}
        tag_counts["NOM"] += 1
    else:
        metadata = {"cluster": "GENERAL"}
        tag_counts["GENERAL"] += 1

    doc = Document(page_content=content, metadata=metadata)
    documents.append(doc)

print(f"Tagging Summary: {tag_counts}")

# ---------------------------------------------------------
# Step 2: Semantic Chunking (Metadata carries over to chunks)
# ---------------------------------------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=4000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(documents)
print(f"Text successfully split into {len(chunks)} tagged chunks.")

# ---------------------------------------------------------
# Step 3: Embeddings
# ---------------------------------------------------------
print("Initializing all-MiniLM-L6-v2 embedding model...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# ---------------------------------------------------------
# Step 4: Build/Overwrite ChromaDB
# ---------------------------------------------------------
db_path = "./chroma_db"
if os.path.exists(db_path):
    print("Clearing old vector memory...")
    shutil.rmtree(db_path)

print("Building Tagged ChromaDB Vector Database locally...")
vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=db_path
)

print("\n✅ SUCCESS! Tagged Vector Database built and saved.")
