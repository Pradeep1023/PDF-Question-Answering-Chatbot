import streamlit as st
import os
# from dotenv import load_dotenv -- for importing openai key from env
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_openai import OpenAIEmbeddings -- Not using openai
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate

# sidebar contents
with st.sidebar:
    st.markdown("# 🤖 LLM Chat App")
    st.caption("Chat with your PDFs using Local LLM")
    st.divider()
    st.markdown("### 🚀 Tech Stack")
    st.markdown("""
    - ⚡ **Streamlit**
    - 🔗 **LangChain**
    - 🦙 **Ollama**
    - 📄 **PDF Chat**
    """)

    st.divider()

    st.markdown("### 📋 Features")
    st.markdown("""
    ✅ Upload PDF documents  
    ✅ Ask questions naturally  
    ✅ Semantic search with embeddings  
    ✅ Local AI using Ollama  
    ✅ Fast responses
    """)

    st.divider()

    st.info(
        "💡 **Tip:** Upload a PDF and ask questions like:\n\n"
        "- Summarize this document\n"
        "- What are the key points?\n"
        "- Explain section 5"
    )

    st.divider()

    st.markdown(
        """
        <div style='text-align:center'>
            <h4>👨‍💻 Developer</h4>
            <p><b>Pradeep Gupta</b></p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.markdown(
        """
        <h1 style='text-align:center'>
            📚 Chat with Your PDF
        </h1>
        <p style='text-align:center;color:gray'>
            Upload a PDF and ask questions about its content
        </p>
        """,
        unsafe_allow_html=True,
    )

    # load_dotenv() -- for laoding openai api key

    # Upload a PDF file
    st.divider()

    pdf = st.file_uploader(
        "📄 Upload your PDF",
        type=["pdf"],
        help="Upload a PDF document to start chatting."
    )
    # st.write(pdf.name)

    if pdf is not None:
        pdf_reader = PdfReader(pdf)

        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()

        # st.write(text) -- for checking pdf

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size = 1500,
            chunk_overlap = 200,
            length_function = len
        )

        chunks = text_splitter.split_text(text=text)

        # st.write(chunks)

        # embeddings
        # embeddings = OpenAIEmbeddings()
        embeddings = OllamaEmbeddings(model="nomic-embed-text")

        # storing pdf name so when we run it next time so embeddings doesn't run again as it is costly
        store_pdf_name = pdf.name[:-4]

        if os.path.exists(f"{store_pdf_name}_faiss"):
            VectorStore = FAISS.load_local(
                f"{store_pdf_name}_faiss",
                embeddings,
                allow_dangerous_deserialization=True
            )
            # st.write("Embeddings loaded from the disk  ")
        else:
            VectorStore = FAISS.from_texts(chunks, embedding=embeddings)
            VectorStore.save_local(f"{store_pdf_name}_faiss")
            # st.write("Embeddings computation completed")

        # Accept user questions/query
        query = st.text_input(
            "💬 Ask a question",
            placeholder="What is this document about?"
        )
        # st.write(query)

        if query:
            # docs = VectorStore.similarity_search(query=query, k=3) #k here determines how many documents to return
            # st.write(docs)
            with st.spinner("🤔 Thinking..."):
                llm = ChatOllama(model="llama3", temperature=0, keep_alive=-1)
                retriever = VectorStore.as_retriever()

                prompt = ChatPromptTemplate.from_template("""
                Answer the question based on the context.

                Context:
                {context}

                Question:
                {input}
                """)

                document_chain = create_stuff_documents_chain(llm, prompt)

                retrieval_chain = create_retrieval_chain(
                    retriever,
                    document_chain
                )

                response = retrieval_chain.invoke(
                    {"input": query}
                )

                st.write(response["answer"])
                pass


if __name__ =="__main__":
    main()