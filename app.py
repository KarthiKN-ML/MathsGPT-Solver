import math
import numexpr
import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv
load_dotenv()

st.set_page_config(page_title="Text To Math Problem Solver & Data Search Assistant",page_icon="🧮")
st.title("Text To Math Problem Solver Using Groq")

api_key = st.sidebar.text_input("Enter the Groq API Key", type="password")

if not api_key:
    st.info("Please add your Groq API key to continue")
    st.stop()

llm = ChatGroq(model='openai/gpt-oss-120b',api_key=api_key)

wiki_wrapper = WikipediaAPIWrapper()

@tool
def wikipedia_search(keyword:str)-> str:
    "Search the wikipedia for the context or definitions related to a given problem"
    return wiki_wrapper.run(keyword)

@tool
def calculator(expression:str)-> str:
    "Evaluate the single line mathematical expression (e.g., '5 - 2 + 12 + (2 * 25)')."
    try:
        local_dict = {"pi":math.pi,"e":math.e}
        result = numexpr.evaluate(
            expression.strip(),global_dict = {}, local_dict=local_dict
        )
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"

reasioning_prompt = PromptTemplate.from_template(
    "You are a math tutor. Logically arrive at the solution and provide a detailed, "
    "step-by-step explanation for the question below."
    "Question: {question}"
    "Answer:"
)

#LCEL chain
reason_chain = reasioning_prompt | llm |StrOutputParser()

@tool
def reason_tool(question:str)-> str:
    """Solve logic-based and multi-step word problems with step-by-step explanations."""
    return reason_chain.invoke({"question":question})

tools = [wikipedia_search,calculator,reason_tool]
agent = create_react_agent(llm,tools)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {'role':'assistant',
         'content':"Hi, I'm a Math chatbot who can answer all your math questions!"}
    ]
for msg in st.session_state.messages:
    st.chat_message(msg['role']).write(msg['content'])

question = st.text_area("Enter your question")

if st.button("Find my answer"):
    if question:
        with st.spinner("Generating response..."):
            st.session_state.messages.append({'role':'user','content':question})
            st.chat_message('user').write(question)

            st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)
            result = agent.invoke(
                {"messages":[('user',question)]},
                config = {'callbacks':[st_cb]},
            )
            response = result["messages"][-1].content
            st.session_state.messages.append({'role':'assistant','content':response})
            st.write("### Response:")
            st.success(response)
    else:
        st.warning("Please enter a question.")