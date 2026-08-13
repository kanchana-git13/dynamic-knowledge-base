import streamlit as st
from rag import get_answer
from updater import update_knowledge_base


st.set_page_config(
    page_title="Dynamic Knowledge Base Chatbot",
    page_icon="🤖",
    layout="centered"
)


st.title("🤖 Dynamic Knowledge Base Chatbot")

st.write(
    "Ask questions based on the information currently "
    "available in the knowledge base."
)


# --------------------------------
# Knowledge Base Update
# --------------------------------

st.sidebar.header("Knowledge Base")

if st.sidebar.button("🔄 Update Knowledge Base"):

    with st.spinner("Checking for new information..."):

        try:
            update_knowledge_base()

            st.success(
                "Knowledge base checked and updated successfully!"
            )

        except Exception as e:

            st.error(
                f"Could not update knowledge base: {e}"
            )


st.sidebar.write(
    "Add new .txt or .pdf files to "
    "`data/documents` and click the update button."
)


# --------------------------------
# Chat History
# --------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# --------------------------------
# Chat Input
# --------------------------------

question = st.chat_input(
    "Ask a question..."
)


if question:

    # Display user question

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):

        st.markdown(question)


    # Generate answer

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching the knowledge base..."
        ):

            answer = get_answer(question)


        st.markdown(answer)


    # Save answer

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )