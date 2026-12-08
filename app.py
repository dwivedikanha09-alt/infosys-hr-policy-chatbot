
from dotenv import load_dotenv
load_dotenv()

import re
import streamlit as st

from rank_bm25 import BM25Okapi

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage


PDF_PATH = "data/infosys_hr_policy.pdf"


st.set_page_config(
    page_title="Infosys HR Assistant",
    page_icon="💼"
)

st.title("💼 Infosys HR Policy Assistant")
st.caption("Ask questions about Infosys policies and workplace guidelines.")


# Convert text into tokens
def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


# Load PDF and initialize chatbot
@st.cache_resource
def load_chatbot():

    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    doc_chunks = splitter.split_documents(docs)

    corpus = [
        tokenize(doc.page_content)
        for doc in doc_chunks
    ]

    bm25 = BM25Okapi(corpus)

    model = init_chat_model("groq:openai/gpt-oss-20b")

    rag_prompt = ChatPromptTemplate.from_messages([

        ("system", """You are a helpful and friendly Infosys HR Assistant.

        You can handle normal conversations and HR policy questions.

        If the user sends greetings like Hi, Hello, Good Morning,
        or says Thank you, respond naturally and politely.

        For Infosys HR policy questions, answer ONLY using
        the information provided in the context.

        If the answer is not available in the context, say:
        'I cannot find the answer in the provided documents.'

        Do not invent company policy information.

        Remember previous conversations and understand follow-up questions.
        Keep answers clear and helpful.
        """),

        MessagesPlaceholder(variable_name="chat_history"),

        ("human", "Context:\n{context}\n\nQuestion: {question}")

    ])

    rag_chain = rag_prompt | model | StrOutputParser()

    return doc_chunks, bm25, rag_chain


with st.spinner("Loading Infosys HR Assistant..."):
    doc_chunks, bm25, rag_chain = load_chatbot()


# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "messages" not in st.session_state:
    st.session_state.messages = []


# Clear chat
if st.sidebar.button("Clear Chat"):
    st.session_state.messages = []
    st.session_state.chat_history = []
    st.rerun()


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# User input
user_question = st.chat_input("Ask your HR policy question...")


if user_question:

    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.markdown(user_question)


    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            greetings = [
                "hi", "hello", "hey", "good morning",
                "good evening", "good afternoon",
                "thank you", "thanks", "bye"
            ]

            is_greeting = user_question.lower().strip() in greetings

            if is_greeting:
                context_text = ""

            else:

                previous_questions = [
                    message.content
                    for message in st.session_state.chat_history
                    if isinstance(message, HumanMessage)
                ]

                retrieval_query = " ".join(
                    previous_questions[-1:] + [user_question]
                )

                retrieved_docs = bm25.get_top_n(
                    tokenize(retrieval_query),
                    doc_chunks,
                    n=3
                )

                context_text = "\n\n".join([
                    doc.page_content
                    for doc in retrieved_docs
                ])


            response = rag_chain.invoke({

                "context": context_text,
                "question": user_question,
                "chat_history": st.session_state.chat_history

            })

            st.markdown(response)


    # Save messages
    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })

    st.session_state.chat_history.append(
        HumanMessage(content=user_question)
    )

    st.session_state.chat_history.append(
        AIMessage(content=response)
    )
