from langchain_community.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings

# --- إعدادات ---
persist_directory = "./chroma_db"

# --- تحميل نموذج الـ Embeddings المحلي ---
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# --- تحميل قاعدة البيانات ---
print("📂 Loading Chroma database...")
db = Chroma(
    persist_directory=persist_directory,
    embedding_function=embedding_model
)

print("✅ Database loaded successfully!")
print("Number of embeddings stored:", db._collection.count())

# --- تجربة البحث ---
while True:
    query = input("\n📝 اكتب سؤالك (أو اكتب 'خروج' لإنهاء): ")
    if query.lower() in ["خروج", "exit", "quit"]:
        break

    results = db.similarity_search(query, k=3)  # رجّع أقرب 3 نتائج
    print("\n🔎 Top Results:")
    for i, res in enumerate(results, 1):
        print(f"\nResult {i}:")
        print(res.page_content[:400])  # أول 400 حرف من النص
        print("-" * 50)