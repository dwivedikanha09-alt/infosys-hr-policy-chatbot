from dotenv import load_dotenv
load_dotenv()

import os
from rich import print
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage


DB_DIR = "./chroma_db"
COLLECTION_NAME = "infosys_hr_policy"


# Embedding Model
embeddingModel = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Load PDF and create Vector Database
if not os.path.exists(DB_DIR):

    loader = PyPDFLoader("data/infosys_hr_policy.pdf")
    docs = loader.load()

    print(f"Step 1: Loaded {len(docs)} pages from PDF.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    doc_chunks = splitter.split_documents(docs)

    print(f"Step 2: Created {len(doc_chunks)} chunks.")

    vector_store = Chroma.from_documents(
        documents=doc_chunks,
        embedding=embeddingModel,
        persist_directory=DB_DIR,
        collection_name=COLLECTION_NAME
    )

    print("Step 3: Documents stored in ChromaDB.")

else:

    vector_store = Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddingModel,
        collection_name=COLLECTION_NAME
    )

    print("Existing ChromaDB loaded successfully.")


# Initialize LLM
model = init_chat_model("groq:openai/gpt-oss-20b")


# RAG Prompt with Chat History
rag_prompt = ChatPromptTemplate.from_messages([

    ("system", """You are a helpful and friendly Infosys HR Assistant.

    You can handle both normal conversations and HR policy questions.

    1. Normal Conversation:
    If the user sends greetings like Hi, Hello, Hey,
    Good Morning, Good Evening, How are you,
    or says Thank you, respond naturally and politely.

    2. HR Policy Questions:
    If the user asks anything related to Infosys HR policies,
    answer ONLY using the information provided in the context.

    3. If the answer is not available in the provided context,
    clearly say:
    'I cannot find the answer in the provided documents.'

    4. Do not invent or assume any company policy information.

    5. Remember the previous conversation and understand
    follow-up questions using chat history.

    6. Keep your answers clear, helpful and easy to understand.
    """),

    MessagesPlaceholder(variable_name="chat_history"),

    ("human", "Context:\n{context}\n\nQuestion: {question}")

])


# Create RAG Chain
rag_chain = rag_prompt | model | StrOutputParser()


# Chat History
chat_history = []


print("\n===================================")
print("   Infosys HR Chatbot is Ready!")
print("   Type 'exit' to stop the chatbot.")
print("===================================")


# Chatbot Loop
while True:

    user_question = input("\nYou: ")

    if user_question.lower() == "exit":
        print("\nChatbot stopped. Thank you!")
        break


    # Retrieve relevant documents
    retrieved_docs = vector_store.similarity_search(
        query=user_question,
        k=3
    )

    context_text = "\n\n".join([
        doc.page_content for doc in retrieved_docs
    ])


    # Generate Response
    response = rag_chain.invoke({

        "context": context_text,
        "question": user_question,
        "chat_history": chat_history

    })


    print("\nAI:", response)


    # Update Chat History
    chat_history.append(
        HumanMessage(content=user_question)
    )

    chat_history.append(
        AIMessage(content=response)
    )
