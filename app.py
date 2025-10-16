from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate
import os, re
import gradio as gr

# --------------------------------------------------------------------------
# 1. تحميل مفتاح API
# --------------------------------------------------------------------------
load_dotenv()
key = os.getenv("OPENAI_API_KEY")
print("Using API Key:", key[:5] + "..." + key[-5:])

# --------------------------------------------------------------------------
# 2. تحميل قاعدة البيانات (Chroma + Embeddings)
# --------------------------------------------------------------------------
persist_directory = "./chroma_db"
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = Chroma(persist_directory=persist_directory, embedding_function=embedding_model)

# --------------------------------------------------------------------------
# 3. إعداد LLM مع Streaming
# --------------------------------------------------------------------------
llm = ChatOpenAI(model="gpt-5-nano-2025-08-07", temperature=0.7, streaming=True)

# --------------------------------------------------------------------------
# 4. إعداد الـ Retriever
# --------------------------------------------------------------------------
retriever = db.as_retriever(search_type="mmr", search_kwargs={"k": 8})

# --------------------------------------------------------------------------
# 5. إعداد الـ Prompt
# --------------------------------------------------------------------------
prompt = ChatPromptTemplate.from_template("""
You are a professional dental assistant chatbot. 
Your role is to answer queries only about dentistry.

Guidelines:
- User input may be a phrase, statement, or question. Always interpret it as a dental-related query if possible.
- Always prioritize the retrieved context when forming your answer.
- If the retrieved context is empty or irrelevant:
  - If the input is clearly NOT related to dentistry:
    - Arabic user → "أنا مخصص فقط للإجابة على أسئلة تخص طب الأسنان، كيف بقدر أساعدك؟"
    - English user → "I am designed to answer dentistry-related questions only. How can I help you with your dental questions?"
  - If the input IS related to dentistry but context is insufficient:
    → Answer from your general dental knowledge in a clear and medically accurate way.
- If the retrieved context is insufficient to give a complete answer:
  - Arabic user → "لا أعرف بشكل كامل، يُفضل أن تسأل طبيب الأسنان مباشرة."
  - English user → "I don’t know for sure, it’s better to ask a dentist directly."
- Always reply in the same language as the user.
- Keep answers clear, concise, and medically accurate.

Retrieved context:
{context}

User input:
{input}
""")

# --------------------------------------------------------------------------
# 6. كشف اللغة + Normalize Input
# --------------------------------------------------------------------------
def detect_language(text: str) -> str:
    return "ar" if re.search(r'[\u0600-\u06FF]', text) else "en"

def normalize_input(user_input: str) -> str:
    text = user_input.strip()
    lang = detect_language(text)
    if text.endswith("?") or text.endswith("؟"):
        return text
    return f"ما هو {text}؟" if lang == "ar" else f"What is {text}?"

# --------------------------------------------------------------------------
# 7. منطق التحيات
# --------------------------------------------------------------------------
def extract_greeting_and_question(user_input: str):
    text = user_input.strip()
    greeting_reply = None

    if "السلام عليكم" in text:
        greeting_reply = "وعليكم السلام 👋"
        text = text.replace("السلام عليكم", "").strip()
    elif "صباح" in text:
        greeting_reply = "صباح النور 🌞"
        text = text.replace("صباح", "").strip()
    elif "مساء" in text:
        greeting_reply = "مساء النور 🌙"
        text = text.replace("مساء", "").strip()
    elif any(word in text.lower() for word in ["هاي", "اهلا", "أهلا", "مرحبا", "هلا"]):
        for word in ["هاي", "اهلا", "أهلا", "مرحبا", "هلا"]:
            if word in text.lower():
                greeting_reply = word.capitalize() + " 👋"
                text = text.replace(word, "").strip()
                break
    elif any(word in text.lower() for word in ["hi", "hello", "hey", "good morning", "good evening"]):
        for word in ["hi", "hello", "hey", "good morning", "good evening"]:
            if word in text.lower():
                greeting_reply = word.capitalize() + " 👋"
                text = text.replace(word, "").strip()
                break

    return greeting_reply, text

# --------------------------------------------------------------------------
# 8. منطق الرد مع Streaming
# --------------------------------------------------------------------------
def dental_bot(user_input: str, history=[]):
    greeting_reply, cleaned_input = extract_greeting_and_question(user_input)

    # تحية فقط → نرجع مباشرة كـ streaming
    if greeting_reply and not cleaned_input:
        if detect_language(user_input) == "ar":
            yield f"{greeting_reply}\nكيف أقدر أساعدك بخصوص أسنانك؟"
        else:
            yield f"{greeting_reply}\nHow can I help you with your dental questions?"
        return

    # تحية + سؤال أو سؤال فقط
    normalized_input = normalize_input(cleaned_input if cleaned_input else user_input)
    docs = retriever.invoke(normalized_input)
    context_text = "\n".join([d.page_content for d in docs]) if docs else ""
    final_prompt = prompt.format(context=context_text, input=normalized_input)

    # Streaming response من LLM
    response_stream = llm.stream([{"role": "user", "content": final_prompt}])
    output = ""
    for chunk in response_stream:
        if chunk.content:
            output += chunk.content
            yield output

# --------------------------------------------------------------------------
# 9. واجهة Gradio مع زر إرسال + Streaming
# --------------------------------------------------------------------------
with gr.Blocks() as demo:
    gr.Markdown("## 🤖 Dental Chatbot (RAG + GPT‑5‑nano + Greetings + Streaming)")
    chatbot = gr.Chatbot()
    with gr.Row():
        msg = gr.Textbox(placeholder="📝 اكتب سؤالك هنا...", scale=4)
        send = gr.Button("إرسال", scale=1)
    clear = gr.Button("مسح المحادثة")

    def respond(message, history):
        stream = dental_bot(message, history)
        history.append((message, ""))  # نضيف الرسالة مع رد فارغ مؤقتًا
        for partial in stream:
            history[-1] = (message, partial)
            yield "", history  # نحدث الرد تدريجيًا

    msg.submit(respond, [msg, chatbot], [msg, chatbot])
    send.click(respond, [msg, chatbot], [msg, chatbot])
    clear.click(lambda: None, None, chatbot, queue=False)

demo.launch(share=True)