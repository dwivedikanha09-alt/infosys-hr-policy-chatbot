
from dotenv import load_dotenv
load_dotenv()

import os
import streamlit as st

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


st.set_page_config(
    page_title="Infosys HR Assistant",
    page_icon="💼",
    layout="centered"
)

st.title("💼 Infosys HR Policy Assistant")
st.caption("Ask questions about Infosys policies and workplace guidelines.")


@st.cache_resource
def load_chatbot():

    embeddingModel = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    if not os.path.exists(DB_DIR):

        loader = PyPDFLoader("data/infosys_hr_policy.pdf")
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

        doc_chunks = splitter.split_documents(docs)

        vector_store = Chroma.from_documents(
            documents=doc_chunks,
            embedding=embeddingModel,
            persist_directory=DB_DIR,
            collection_name=COLLECTION_NAME
        )

    else:

        vector_store = Chroma(
            persist_directory=DB_DIR,
            embedding_function=embeddingModel,
            collection_name=COLLECTION_NAME
        )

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

    return vector_store, rag_chain


with st.spinner("Loading Infosys HR Assistant..."):
    vector_store, rag_chain = load_chatbot()


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


if "messages" not in st.session_state:
    st.session_state.messages = []


if st.sidebar.button("Clear Chat"):
    st.session_state.messages = []
    st.session_state.chat_history = []
    st.rerun()


for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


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

            retrieved_docs = vector_store.similarity_search(
                query=user_question,
                k=3
            )

            context_text = "\n\n".join([
                doc.page_content for doc in retrieved_docs
            ])

            response = rag_chain.invoke({

                "context": context_text,
                "question": user_question,
                "chat_history": st.session_state.chat_history

            })

            st.markdown(response)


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
