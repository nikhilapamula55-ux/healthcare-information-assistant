import time
import os
import gradio as gr
import chromadb

from pathlib import Path
from pypdf import PdfReader
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from google import genai


# -------------------- API SETUP --------------------

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found in .env file")

client = genai.Client(api_key=api_key)


# -------------------- EMBEDDING MODEL --------------------

print("Loading AI embedding model...")

embedding_model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)


# -------------------- CHROMADB SETUP --------------------

db = chromadb.PersistentClient(path="./chroma_db")

collection_name = "healthcare_documents"

collection = db.get_or_create_collection(name=collection_name)

# -------------------- PDF PROCESSING --------------------

def load_documents():

    pdf_folder = Path("data")
    documents = []
    metadatas = []
    ids = []

    for pdf in pdf_folder.glob("*.pdf"):

        reader = PdfReader(str(pdf))

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text() or ""

            for start in range(0, len(text), 700):

                chunk = text[start:start + 700].strip()

                if len(chunk) < 50:
                    continue

                documents.append(chunk)

                metadatas.append({
                    "source": pdf.name,
                    "page": page_number
                })

                ids.append(f"{pdf.name}_{page_number}_{start}")

    if not documents:
        print("No readable PDF documents found.")
        return

    embeddings = embedding_model.encode(documents).tolist()

    collection.add(
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )

    print(f"Loaded {len(documents)} document chunks.")


# -------------------- DOCUMENT SEARCH --------------------

def search_documents(question):

    if collection.count() == 0:
        return [], []

    question_embedding = embedding_model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=min(3, collection.count())
    )

    return results["documents"][0], results["metadatas"][0]


# -------------------- AI CHATBOT --------------------

def chatbot(message, history, category, language):

    if not message.strip():
        return history, ""

    chunks, sources = search_documents(message)

    if not chunks:

        answer = (
            "No healthcare information is available in the "
            "PDF documents. Please add readable PDFs to the data folder."
        )

        history = history or []
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": answer})

        return history, ""

    context = "\n\n".join(chunks)

    history = history or []

    conversation_history = "\n".join(
        f"{item['role']}: {item['content']}"
        for item in history[-10:]
    )

    prompt = f"""
You are a Healthcare Information Assistant.

Selected healthcare category: {category}

Answer using only the supplied healthcare information.

Rules:
- Respond in the selected language: {language}.
- Use simple and easy-to-understand language.
- Give clear answers with bullet points where useful.
- Do not invent medical facts.
- Do not diagnose diseases.
- Do not prescribe medicines or dosages.
- Do not recommend changing medication.
- Do not interpret medical reports.
- If information is unavailable, clearly say so.
- Encourage users to consult qualified doctors.
- For possible emergencies, advise contacting local emergency services.
- This chatbot provides general health education only.

Previous conversation:
{conversation_history}

Healthcare information:
{context}

User question:
{message}
"""

    try:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt
                )

                answer = response.text or "Sorry, I could not generate an answer."
                break

            except Exception as error:
                print("Gemini error:", error)

                if ("503" in str(error) or "UNAVAILABLE" in str(error)) and attempt < 2:
                    time.sleep(2 * (attempt + 1))
                    continue

                answer = (
                    "Sorry, the AI service is temporarily unavailable. "
                    "Please try again in a moment."
                )
                break

    except Exception as error:
        print("Error:", error)
        answer = "Sorry, something went wrong. Please try again."
      

    # Display source information

    source_text = "\n\n**📚 Sources:**\n"

    unique_sources = set()

    for source in sources:

        source_name = source["source"]
        page = source["page"]

        unique_sources.add(f"- {source_name} (Page {page})")

    source_text += "\n".join(sorted(unique_sources))

    answer += source_text

    history = history or []

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})

    return history, ""


# -------------------- DESIGN --------------------

css = """

.gradio-container {
    max-width: 1250px !important;
    margin: auto !important;
    background: #f5f9ff !important;
}

#main-title {
    text-align: center;
    padding: 20px;
}

#main-title h1 {
    color: #1261a0;
    font-size: 32px;
}

#main-title p {
    color: #64748b;
    font-size: 16px;
}

.topic-card {
    background: white;
    border: 1px solid #dbeafe;
    border-radius: 15px;
    padding: 16px;
    text-align: center;
    min-height: 105px;
}

.topic-card h3 {
    color: #1261a0;
    margin-bottom: 5px;
}

.topic-card p {
    color: #64748b;
    font-size: 13px;
}

#chat-area {
    border: 1px solid #dbeafe;
    border-radius: 16px;
    background: white;
    padding: 12px;
}

#safety-note {
    background: #fff7e6;
    border: 1px solid #f5d58b;
    border-radius: 12px;
    padding: 12px;
    color: #805b16;
    font-size: 13px;
}

"""


# -------------------- APPLICATION UI --------------------

def create_app():

    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="teal",
        neutral_hue="slate"
    )

    with gr.Blocks(theme=theme, css=css) as demo:

        # Header

        gr.HTML("""
        <div id="main-title">
            <h1>🏥 Healthcare Information Assistant</h1>
            <p>Your AI-powered companion for trusted health education</p>
        </div>
        """)

        # Healthcare topic cards

       
        gr.Markdown("## 🌿 Explore Healthcare Topics")

        with gr.Row():

            nutrition_btn = gr.Button("🥗 Nutrition")
            hygiene_btn = gr.Button("🧼 Hygiene")
            health_btn = gr.Button("❤️ Health Awareness")
            firstaid_btn = gr.Button("🩹 First Aid")
            prevention_btn = gr.Button("💚 Prevention")


        gr.Markdown("## 💬 Ask Your Healthcare Assistant")
        language = gr.Dropdown(
              choices=["English", "Telugu", "Hindi"],
              value="English",
              label="🌐 Select Your Language"
    )

        with gr.Row():

            with gr.Column(scale=4):

                category = gr.Dropdown(
                    choices=[
                        "General Health",
                        "Nutrition and Healthy Food",
                        "Personal Hygiene",
                        "Common Health Conditions",
                        "First Aid Awareness",
                        "Preventive Healthcare"
                    ],
                    value="General Health",
                    label="Select Healthcare Category"
                )

                chatbot_display = gr.Chatbot(
                      label="AI Healthcare Assistant",
                      height=430
                )

                with gr.Row():

                    message = gr.Textbox(
                        placeholder="Ask a healthcare question...",
                        show_label=False,
                        scale=5,
                        lines=2
                    )

                    send_button = gr.Button(
                        "Send ➤",
                        variant="primary",
                        scale=1
                    )

                clear_button = gr.Button(
                    "🗑️ Clear Conversation"
                )

            with gr.Column(scale=1):

                gr.Markdown("### 💡 Suggested Questions")

                gr.Markdown("""
                - What is a balanced diet?
                - How can I prevent dehydration?
                - Why is handwashing important?
                - What are the symptoms of diabetes?
                - What are the benefits of exercise?
                - Why is vaccination important?
                - How can we prevent seasonal infections?
                - What are the first-aid steps for a minor cut?
                """)

                gr.Markdown("""
                ### 📚 Knowledge Base

                Your assistant uses healthcare PDF documents to find relevant information before generating answers.
                """)

        # Safety notice

        gr.HTML("""
        <div id="safety-note">
            ⚠️ <b>Health Safety Notice:</b>
            This chatbot provides general health education only.
            It does not diagnose diseases or prescribe medicines.
            Always consult a qualified healthcare professional.
            For emergencies, contact local emergency services.
        </div>
        """)

        # Footer

        gr.Markdown("""
        <center>
        <small>Powered by Python • Gemini AI • ChromaDB • Gradio</small>
        </center>
        """)

        # Button actions

        # Healthcare topic button actions

        nutrition_btn.click(
          lambda: ("Nutrition and Healthy Food", "What is a balanced diet?"),
          outputs=[category, message]
        )

        hygiene_btn.click(
              lambda: ("Personal Hygiene", "How can I maintain personal hygiene?"),
              outputs=[category, message]
        )

        health_btn.click(
           lambda: ("Common Health Conditions", "What is diabetes?"),
           outputs=[category, message]
        )

        firstaid_btn.click(
           lambda: ("First Aid Awareness", "What are the basic first-aid steps for a minor cut?"),
           outputs=[category, message]
        )

        prevention_btn.click(
             lambda: ("Preventive Healthcare", "Why is vaccination important?"),
             outputs=[category, message]
        )


        send_button.click(
          chatbot,
          inputs=[message, chatbot_display, category, language],
          outputs=[chatbot_display, message]
        )

        message.submit(
          chatbot,
          inputs=[message, chatbot_display, category, language],
          outputs=[chatbot_display, message]
        )

        clear_button.click(
            lambda: ([], ""),
            outputs=[chatbot_display, message]
        )

    return demo
if __name__ == "__main__":

    load_documents()

    demo = create_app()

    demo.launch(share=True)
