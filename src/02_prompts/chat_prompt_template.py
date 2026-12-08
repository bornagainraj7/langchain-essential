from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.prompts import ChatPromptTemplate

from llm_client import get_llm_client
from utils.helpers import print_title, print_separator
from utils.common import MODEL_NAME


def main():
    print_title("Chat with LLM Models using ChatPromptTemplate")

    llm = get_llm_client(provider="local", model=MODEL_NAME)
    print("\nLLM Client loaded: ", llm.__class__.__name__)

    chat_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert assistant in {profession}. explain concept in a clear, concise and beginner friendly manner."
        ),
        (
            "user",
            "Please explain the concept of {topic} in under {word_limit} words."
        ),
        (
            "ai",
            "Sure! Here is a simple clear and concise explanation of {topic} in under {word_limit} words in a beginner-friendly way."
        )
    ])

    prompt = chat_prompt.invoke({
        "profession": "AI Production Software Engineer",
        "topic": "Production RAG",
        "word_limit": 500
    })

    print("\nFormatted Prompt messages: \n")
    for message in prompt.messages:
        print(f"{message.type.upper()}: {message.content}\n")
        
    print_separator()

    response = llm.invoke(prompt)
    print(f"\nResponse: {response.content}\n")


if __name__ == "__main__":
    main()