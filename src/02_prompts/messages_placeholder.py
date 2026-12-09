from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
    
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from llm_client import get_llm_client
from utils.helpers import print_separator, print_title
from utils import common

def main():
    print_title("Messages Placeholder with LLM Models using ChatPromptTemplate")
    
    llm = get_llm_client(provider="local", model=common.MODEL_NAME)
    print(f"\nLLM Client Loaded: {llm.__class__.__name__}")

    chat_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You're a helpful AI tutor and agent who answers based on the ongoing conversation."
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        (
            "human", "{question}"
        )
    ])
    
    chat_history = [
        HumanMessage(content="What is LangChain?"),
        AIMessage(
            content=(
                "LangChain is a framework for building applications "
                "powered by Large Language Models. "
                "Connecting them to data and tools so they can do more than just chat."
            )
        ),
        HumanMessage(content="What are Prompt Templates?"),
        AIMessage(
            content=(
                "Prompt Templates help create reusable prompts by "
                "allowing dynamic variables. "
                "It is reusable instruction formats where you create the structure once and plug in "
                "specific details each time without rewriting everything from scratch."
            )
        )
    ]
    
    messages = chat_prompt.invoke({
        "chat_history": chat_history,
        "question": "Can you summarize both concepts in simple terms?"
    })

    print("Formatted Messages:\n")

    for message in messages.messages:
        print(f"{message.type.upper()}:")
        print(message.content)
        print()

    print_separator()
    
    response = llm.invoke(messages)
    
    print("\nLLM Response: \n")
    print(response.content)
    


if __name__ == "__main__":
    main()