# cli.py
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)
from graph import build_graph

def main():
    app = build_graph()
    print("Customer Support Assistant (type 'exit' to quit)")
    while True:
        query = input("\nYou: ")
        if query.lower() == "exit":
            break
        initial_state = {
            "query": query,
            "chunks": [],
            "answer": None,
            "confidence": None,
            "needs_escalation": False,
            "human_feedback": None
        }
        final_state = app.invoke(initial_state)
        if final_state.get("human_feedback"):
            print("Assistant (escalated):", final_state["human_feedback"])
        else:
            print("Assistant:", final_state["answer"])

if __name__ == "__main__":
    main()