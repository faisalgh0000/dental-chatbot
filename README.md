# 🦷 Dental Chatbot (RAG + GPT + Gradio)

A specialized chatbot focused on **dentistry**, built with:
- [LangChain](https://www.langchain.com/) for Retrieval-Augmented Generation (RAG).
- [ChromaDB](https://www.trychroma.com/) as the vector database.
- [HuggingFace Embeddings](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
- [OpenAI API](https://platform.openai.com/) for generating responses.
- [Gradio](https://gradio.app/) for the user interface.

---

## 🚀 Features
- Answers **only** dentistry-related questions.
- Supports **Arabic and English**.
- Responds to greetings (e.g., "صباح الخير", "مساء الخير", "السلام عليكم", "hi", "hello").
- If the input is not related to dentistry → returns a polite default message.
- If context is insufficient → answers from general dental knowledge or advises consulting a dentist.
- Interactive **Gradio UI** with a send button and **streaming responses** (like ChatGPT).

---

## 📂 Project Structure

app.py                        # Main app with Gradio interface build_database.py             # Script to build Chroma database rag_console.py                # Console-based testing version retrieval_test.py             # Retrieval testing script dentistry_dataset_classified_cleaned_done.csv   # Classified dental dataset requirement.txt               # Project dependencies ChatBot.ipynb / TESTbot.ipynb # Jupyter notebooks for experiments


---

## ⚙️ Requirements
- Python 3.9+
- OpenAI API key
- Dependencies listed in `requirement.txt`

---

## 📥 Installation & Usage

1. Clone the repository:
   ```bash
   git clone https://github.com/USERNAME/dental-chatbot.git
   cd dental-chatbot

2. Create a virtual environment and install dependencies:
   python -m venv venv
   source venv/bin/activate   # Linux/Mac
   venv\Scripts\activate      # Windows
   pip install -r requirement.txt

3. Create a .env file and add your OpenAI API key
   OPENAI_API_KEY=your_api_key_here

4. Build the Chroma database (run once):
   python build_database.py

5. Run the app:
   python app.py
