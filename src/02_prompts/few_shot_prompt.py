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
    print_title("Few-Shot Prompt with LLM Models using ChatPromptTemplate")
    
    llm_client = get_llm_client(provider="local", model=MODEL_NAME)
    print(f"\nLLM Client Loaded: {llm_client.__class__.__name__}")
    
    chat_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are an AI assistant that categorizes customer support tickets.

            Classify each ticket into exactly one category from the following:

            - Billing
            - Technical Issue
            - Account Management
            - Feature Request
            - General Inquiry

            Respond ONLY with the category name.
            """
        ), (
            "human",
            """
            Example 1

            Ticket:
            I was charged twice for my monthly subscription.

            Category:
            Billing

            ----------------------------------------

            Example 2

            Ticket:
            I forgot my password and can't log into my account.

            Category:
            Account Management

            ----------------------------------------

            Example 3

            Ticket:
            The mobile app crashes every time I upload a photo.

            Category:
            Technical Issue

            ----------------------------------------

            Now classify this ticket:

            Ticket:
            {ticket}
            
            Category:
            """
        )
    ])
    
    
    prompt = chat_prompt.invoke({
        "ticket": "I was trying to login but then suddenly my battery went off and when it came back I was not able to see the login button clearly"
    })
    
    print("\nFormatted Prompt:\n")
    for message in prompt.messages:
        print(f"{message.type.upper()}: {message.content}\n")
    
    print_separator()
    
    response = llm_client.invoke(prompt)
    print(f"\nResponse: {response.content}")
    
if __name__ == "__main__":
    main()
    