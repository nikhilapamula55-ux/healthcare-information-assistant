import time
import os
import gradio as gr
import chromadb
from PIL import Image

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
        n_results=min(2, collection.count())
    )

    return results["documents"][0], results["metadatas"][0]


# -------------------- BLOOD REPORT READER --------------------


def read_health_report(file_path):

    if not file_path:
        return "Please upload a report.", ""

    try:
        file_extension = Path(file_path).suffix.lower()

        if file_extension == ".pdf":

            reader = PdfReader(file_path)

            report_text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

            if not report_text.strip():
                return (
                    "This PDF has no readable text. "
                    "Please upload a clear report image.",
                    ""
                )

            prompt = """
Read this healthreport and extract:
- Test names
- Reported values
- Units
- Reference ranges

Do not diagnose or recommend treatment.
Do not guess missing or unclear values.
Preserve the values exactly as written.

Blood report:
""" + report_text

        elif file_extension in [".jpg", ".jpeg", ".png"]:

            from google.genai import types

            with open(file_path, "rb") as image_file:
                image_data = image_file.read()

            prompt = [
                """
Read this health report image and extract:
- Test names and medical terms
- Reported values and findings
- Units
- Reference ranges, if available
- Important observations

Do not diagnose or recommend treatment.
Do not guess missing or unclear values.
Preserve the values exactly as written.

""",
                types.Part.from_bytes(
                    data=image_data,
                    mime_type={
                        ".jpg": "image/jpeg",
                        ".jpeg": "image/jpeg",
                        ".png": "image/png"
                    }[file_extension]
                )
            ]

        else:
            return "Unsupported file format.", ""

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )


        extracted_text = response.text or ""


        if not extracted_text.strip():
            return "Gemini returned an empty response. Check the terminal.", ""

        return extracted_text, extracted_text

    except Exception as error:
        print("Health report error:", error)
        return "Sorry, I could not read this report.", ""


# -------------------- BLOOD REPORT CHATBOT --------------------

def ask_report_question(message, report_text, history, language):

    history = history or []

    if not message.strip():
        return history, ""

    if not report_text:
        answer = "Please upload a blood report first."
    else:
        prompt = f"""
You are a Blood Report Education Assistant.

Explain the uploaded blood report in simple language.

Rules:
- Respond in {language}.
- Answer using only the extracted report information and general
  explanations of medical test terminology.
- Explain what the test measures.
- Compare values with the reference ranges printed in the report,
  when available.
- Do not guess missing values or reference ranges.
- Do not diagnose diseases.
- Do not prescribe medicines or recommend treatment.
- Do not recommend changing medication.
- Encourage users to consult a qualified doctor about their results.

Blood report information:
{report_text}

User question:
{message}
"""

        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt
            )

            answer = response.text or "Sorry, I could not generate an answer."

        except Exception as error:
            print("Report question error:", error)
            answer = "Sorry, the AI service is temporarily unavailable."

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})

    return history, ""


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

        
        # ---------------- BLOOD REPORT ASSISTANT ----------------

        gr.Markdown("---")
        gr.Markdown("## 📋 Reports Assistant")
        gr.Markdown(
          "Upload any health report and ask questions "
          "to understand the medical terms, values and findings."
     )

        report_data = gr.State("")

        report_file = gr.File(
            label="📄 Upload Health Report",
            file_types=[".pdf", ".jpg", ".jpeg", ".png"],
            type="filepath"
        )

        report_preview = gr.Textbox(
            label="Extracted Report Information",
            lines=10,
            interactive=False
        )

        report_chat = gr.Chatbot(
            label="Reports Assistant Chat",
            height=300
        )

        with gr.Row():

            report_question = gr.Textbox(
                placeholder="Ask a question about your health report...",
                show_label=False,
                scale=5
            )

            report_send = gr.Button(
                "Ask ➤",
                variant="primary",
                scale=1
            )

        report_clear = gr.Button("🗑️ Clear Report Chat")

        # Read uploaded report
        report_file.change(
            read_health_report,
            inputs=[report_file],
            outputs=[report_preview, report_data]
        )

        # Ask questions about the report
        report_send.click(
            ask_report_question,
            inputs=[
                report_question,
                report_data,
                report_chat,
                language
            ],
            outputs=[report_chat, report_question]
        )

        report_question.submit(
            ask_report_question,
            inputs=[
                report_question,
                report_data,
                report_chat,
                language
            ],
            outputs=[report_chat, report_question]
        )

        report_clear.click(
            lambda: ([], ""),
            outputs=[report_chat, report_question]
        )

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
