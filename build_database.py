import os
from dotenv import load_dotenv
from langchain_google_community import GoogleDriveLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from google.oauth2 import service_account
from tqdm import tqdm  # لتتبع التقدم

# --- إعدادات أولية ---
load_dotenv()
persist_directory = "./chroma_db"
DRIVE_FOLDER_ID = "1ene8sLwYOnfPNckptUSNLdFKXM6J-0_5"
SERVICE_ACCOUNT_JSON = "service_account.json"

# --- تحميل بيانات Google Drive ---
print(f"📂 Loading documents from Google Drive folder: {DRIVE_FOLDER_ID}...")
creds = service_account.Credentials.from_service_account_file(
    SERVICE_ACCOUNT_JSON,
    scopes=["https://www.googleapis.com/auth/drive.readonly"]
)
loader = GoogleDriveLoader(
    folder_id=DRIVE_FOLDER_ID,
    recursive=False,
    credentials=creds
)
docs = loader.load()
print(f"✅ Successfully loaded {len(docs)} documents.")

# --- تقسيم النصوص إلى أجزاء صغيرة ---
print("✂️ Splitting documents into smaller chunks...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
splits = text_splitter.split_documents(docs)
print(f"✅ Split into {len(splits)} chunks.")

# --- إعداد نموذج HuggingFace المحلي ---
print("🧠 Loading HuggingFace embedding model...")
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# --- إنشاء قاعدة البيانات وتخزينها على دفعات ---
print("⚙️ Creating and saving the vector store in batches...")

batch_size = 2000
for i in range(0, len(splits), batch_size):
    batch = splits[i:i+batch_size]
    print(f"\n🚀 Processing batch {i//batch_size+1}/{(len(splits)//batch_size)+1} "
          f"({len(batch)} chunks)...")

    # تتبع التقدم داخل كل batch
    for _ in tqdm(range(len(batch)), desc="Embedding chunks", ncols=80):
        pass  # مجرد progress bar شكلي، لأن embedding بيصير داخليًا

    vectorstore = Chroma.from_documents(
        documents=batch,
        embedding=embedding_model,
        persist_directory=persist_directory
    )
    vectorstore.persist()
    print(f"✅ Batch {i//batch_size+1} saved to {persist_directory}")

print("\n🎉 Database has been built successfully!")
print(f"The new database is saved in the '{persist_directory}' directory.")