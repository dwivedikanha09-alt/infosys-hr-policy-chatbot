# 💼 Infosys HR Policy Chatbot

An AI-powered HR Policy Chatbot built using **Generative AI, Retrieval-Augmented Generation (RAG), LangChain, ChromaDB, and Groq LLM**.

This chatbot helps users interact with an Infosys HR policy document through natural language. It retrieves relevant information from the PDF and generates context-based answers. It also supports normal conversations and chat history.

## 🚀 Features

- **PDF-Based Question Answering:** Ask questions about the Infosys policy document.
- **Retrieval-Augmented Generation (RAG):** Retrieves relevant document chunks before generating answers.
- **Semantic Search:** Uses HuggingFace embeddings and ChromaDB for similarity-based retrieval.
- **AI-Powered Responses:** Uses Groq-hosted GPT-OSS-20B.
- **Chat History Management:** Maintains conversation context during the chat session.
- **Normal Conversations:** Supports greetings like Hi, Hello, Good Morning and Thank You.
- **Hallucination Control:** Instructs the chatbot not to invent policy information when answers are unavailable in the provided document.
- **Interactive Web Interface:** Built with Streamlit.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| LangChain | LLM and RAG workflow |
| Groq API | LLM inference |
| GPT-OSS-20B | Language Model |
| HuggingFace | Text Embeddings |
| ChromaDB | Vector Database |
| Streamlit | Web Interface |
| PyPDF | PDF Loading |
| RecursiveCharacterTextSplitter | Text Chunking |

## 🧠 How It Works

The chatbot follows a RAG architecture:

1. **Document Loading:** Loads the Infosys HR policy PDF.
2. **Text Splitting:** Divides the document into smaller chunks.
3. **Embedding Generation:** Converts text chunks into numerical vectors using HuggingFace embeddings.
4. **Vector Storage:** Stores embeddings in ChromaDB.
5. **Similarity Search:** Retrieves relevant chunks based on the user's question.
6. **Prompt Construction:** Combines retrieved context, user question and chat history.
7. **Response Generation:** Groq LLM generates a response using the provided context.

## 📂 Project Structure

```text
Infosys_HR_Chatbot/
│
├── data/
│   └── infosys_hr_policy.pdf
│
├── chroma_db/
│
├── app.py
├── main.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/dwivedikanha09-alt/infosys-hr-policy-chatbot.git
```

### 2. Navigate to the Project Directory

```bash
cd infosys-hr-policy-chatbot
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate Virtual Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Add your actual Groq API key.

### 7. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🔐 Environment Variables

| Variable | Description |
|---|---|
| GROQ_API_KEY | API key required to access the Groq LLM |

**Important:** Never upload your `.env` file or API keys to GitHub.

## 🧪 Example Questions

- What are the core values of Infosys?
- What is the company's policy on corruption?
- What is a conflict of interest?
- How should employees protect confidential information?
- What should an employee do if they witness workplace harassment?

The chatbot also supports follow-up questions using conversation history.

## ☁️ Deployment

The application is designed for deployment using **Render**.

- Connect the GitHub repository to Render.
- Add the `GROQ_API_KEY` environment variable.
- Install dependencies using `pip install -r requirements.txt`.
- Start the application using:

```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

## 🔮 Future Improvements

- Support for multiple PDF documents.
- Persistent chat history.
- Improved conversational question retrieval.
- Source citations with page numbers.
- Better document management.
- User authentication.

## ⚠️ Disclaimer

This is an educational AI project developed for learning and demonstration purposes. It is not an official Infosys application and is not affiliated with Infosys Limited.

Responses are based on the publicly available document provided to the chatbot. This project does not represent the complete internal HR policies of Infosys.


GitHub: https://github.com/dwivedikanha09-alt

---

⭐ If you find this project interesting, consider giving the repository a star!
