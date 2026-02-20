from typing import List, TypedDict,Literal
from pydantic import BaseModel,Field
import time

from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings


from langgraph.graph import StateGraph,START,END


load_dotenv()


# Load documents 
docs = (PyPDFLoader("./documnets/Company_Policies.pdf").load() +
        PyPDFLoader("./documnets/Company_Profile.pdf").load() +
        PyPDFLoader("./documnets/Product_and_Pricing.pdf").load() )





#split documents in chunks these mesurments decide by trying to get the best result
chunks = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=150).split_documents(docs)


# Generate embeddings 
embeddings= OpenAIEmbeddings(model="text-embedding-3-large")
vector_store = FAISS.from_documents(chunks, embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 4})

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


#create state 
class State(TypedDict):
    question: str
    need_retrieval: bool
    docs: List[Document]
    answer: str



# Pydantic model for retrieve decision
class RetrieveDecision(BaseModel):
    should_retrieve:bool = Field(description="True if external documents are needed to answer reliably , else False")

decide_retrieval_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that can decide if external documents are needed to answer the question."),
    ("user", "{question}")
])


# Pydantic model for answer
class Answer(BaseModel):
    answer: str = Field(description="The answer to the question")

answer_prompt = ChatPromptTemplate.from_messages([
    (
        "system" ,"You decide whether retrieval is needed .\n"
        "Return JSON that matches this schema:\n"
        "{{'should_retrieve':boolean}} \n\n"
        "Guidelines:\n"
        "-should_retrieve=True if answering requires specific facts, citations,or into likely not in the model.\n"
        "-should_retrieve=False if the question is general explanations, definition, or reasoning that does not  need sources.\n"
        "- If Unsure , Choose True"

    ),
    ("human", "Question:{question}")    

])
should_retrieve_llm  = llm.with_structured_output(RetrieveDecision)


def decide_retrieval(state:State) -> State:
    decision:RetrieveDecision = should_retrieve_llm.invoke(decide_retrieval_prompt.format_messages(question=state["question"]))
    return {"need_retrieval":decision.should_retrieve}


direct_generation_prompt= ChatPromptTemplate.from_messages([
    (
        "system", 
        "Answer the question using only your general knowledge .\n"
        "Do Not assume access to external documents .\n"
        
        "If you are unsure ot the answer requires specific resources ,say:\n"
        "'I dont know based on my general knowledge.'"
    ),
    ("human", "{question}")
])

 
def direct_invoke():
    output=llm.invoke(
        direct_generation_prompt.format_messages(
            question=state["question"]
        )
    )
    return {
        "answer":output.content
    }

def retrieve(state:State)->dict:
    return {"docs":retriever.invoke(state["question"])}


def route_after_decide(state:State)->Literal["generate_direct","retrieve"]:
    if state["need_retrieval"]:
        return "retrieve"
    return "generate_direct"


# graph
g = StateGraph(State);
# Nodes
g.add_node("decide_retrieval",decide_retrieval)
g.add_node("generate_direct",direct_invoke)
g.add_node("retrieve",retrieve)


# ---------
# Edges 

# ------------

g.add_edge(START, "decide_retrieval")
g.add_conditional_edges("decide_retrieval", route_after_decide,{
    "generate_direct","generate_direct",
    "retrieve","retrieve"
})

g.add_edge("generate_direct",END)
g.add_edge("retrieve",END)

app= g.compile()

result = app.invoke({
    "question":"Who is the CEO of the AI",
    "is_retrieval_required": False,
    "docs":[],
    "answer":""
})

print(result["answer"])