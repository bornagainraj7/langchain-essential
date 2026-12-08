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
    print_title("One-Shot Prompt with LLM Models using ChatPromptTemplate")
    
    llm_client = get_llm_client(provider="local", model=MODEL_NAME)
    print(f"\nLLM Client Loaded: {llm_client.__class__.__name__}")
    
    chat_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You're an expert sentiment analysis assistant."
        ), (
            "human",
            """
            Classify the sentiment as Positive, Negative or Neutral.
            Example:
            Review: "The laptop is fast, lightweight and has good battery life"
            Sentiment: Positive
            
            Now classify the following review:
            Review: {review}
            """
        )
    ])
    
    prompt = chat_prompt.invoke({
        "review": "The phone looks premium, but its battery drains quickly"
    })
    
    print("\nFormatted Prompt:\n")
    for message in prompt.messages:
        print(f"{message.type.upper()}: {message.content}\n")
    
    print_separator()
    
    response = llm_client.invoke(prompt)
    print(f"\nResponse: {response.content}")
    
if __name__ == "__main__":
    main()