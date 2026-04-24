# graph.py
from typing import TypedDict, List, Optional
from langgraph.graph import StateGraph, END
from retriever import get_retriever

class GraphState(TypedDict):
    query: str
    chunks: List[str]
    answer: Optional[str]
    confidence: Optional[float]
    needs_escalation: bool
    human_feedback: Optional[str]

def retrieve(state: GraphState) -> GraphState:
    retriever = get_retriever(k=1)
    docs = retriever.invoke(state["query"])
    chunks = [doc.page_content for doc in docs]
    return {**state, "chunks": chunks}

def generate_answer(state: GraphState) -> GraphState:
    if not state["chunks"]:
        return {**state, "answer": "No relevant information found.", "confidence": 0.1}
    answer = state["chunks"][0]
    confidence = 0.9 if answer else 0.3
    return {**state, "answer": answer, "confidence": confidence}

def check_escalation(state: GraphState) -> GraphState:
    needs_escalation = False
    query_lower = state["query"].lower().strip()
    
    # Escalation keywords (add more if needed)
    escalation_keywords = [
        "talk to human", "human", "agent", "complaint", 
        "escalate", "supervisor", "real person", "customer service"
    ]
    
    # Check if any keyword is present in the query
    if any(keyword in query_lower for keyword in escalation_keywords):
        needs_escalation = True
        print(f"DEBUG: Escalation triggered by keyword match in: '{query_lower}'")  # optional, for testing
    elif state["confidence"] < 0.5:
        needs_escalation = True
        print(f"DEBUG: Escalation triggered by low confidence: {state['confidence']}")
    
    return {**state, "needs_escalation": needs_escalation}

def human_escalation(state: GraphState) -> GraphState:
    print("\n" + "="*50)
    print("⚠️  ESCALATION REQUIRED ⚠️")
    print(f"User query: {state['query']}")
    print(f"System answer (low confidence): {state['answer']}")
    print(f"Confidence: {state['confidence']}")
    feedback = input("Human operator, please provide a response: ")
    print("="*50 + "\n")
    return {**state, "human_feedback": feedback, "needs_escalation": False}

def should_escalate(state: GraphState) -> str:
    return "escalate" if state["needs_escalation"] else "continue"

def build_graph():
    workflow = StateGraph(GraphState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("generate", generate_answer)
    workflow.add_node("check", check_escalation)
    workflow.add_node("human", human_escalation)
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", "check")
    workflow.add_conditional_edges("check", should_escalate, {"continue": END, "escalate": "human"})
    workflow.add_edge("human", END)
    return workflow.compile()