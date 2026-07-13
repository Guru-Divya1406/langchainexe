import os
import streamlit as st
import time
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.tools import tool
st.set_page_config(page_title="🧠 divya Agent on Hugging Face - LLM Course - WebBaseLoader 📘", page_icon="🧠", layout="wide")
st.title("🧠 Groq Agent on Hugging Face - LLM Course - WebBaseLoader 📘 ")
st.info("Built with LangChain, groq, and Streamlit.")
from dotenv import load_dotenv
load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

# -------------------------------------
# Groq Model
# -------------------------------------
llm = ChatGroq(
model="qwen/qwen3-32b",
    temperature=0,
)

# -------------------------------------
# Tools
# -------------------------------------
@tool
def read_email(email_id: str) -> str:
    """Read an email by its ID."""
    return f"Email content for ID: {email_id}"

@tool
def send_email(recipient: str, subject: str, body: str) -> str:
    """Send an email."""
    return f"Email sent to {recipient} with subject '{subject}'"
    


agent = create_agent(
    model=llm,
    tools=[read_email, send_email],
    checkpointer=InMemorySaver(),
)

config = {
    "configurable": {
        "thread_id":"streamlit-session",
    }
}

query = st.text_input("Ask me question:", placeholder="e.g. What is a Large Language Model?")

if query and query.strip():
    prompt=f"""You are a helpful AI assistant. Answer the following question carefully.
        Think step by step before providing a detailed answer.
        Question:
        {query}
        """
    output_placeholder = st.empty()
    with st.spinner("⏳ Running agent, please wait..."):
        response_text = ""

        # Stream response on same line
        start = time.process_time()
        for step in agent.stream(
            {"messages": [{"role": "user", "content": prompt}]},config=config,
            stream_mode="values",
        ):

            
            latest_message = step["messages"][-1].content
            response_text += latest_message + " "
            output_placeholder.markdown(f"**🧠 Response:** {response_text} \n")

        print("Response time:", time.process_time() - start)
    st.success("✅ Done!")
