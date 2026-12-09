from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.prompts import ChatPromptTemplate
from llm_client import get_llm_client
from utils.helpers import print_title, print_separator
from utils import common

def main():
    print_title("Chain of Thought Prompt with LLM Models using ChatPromptTemplate")
    
    llm_client = get_llm_client(provider="local", model=common.STRATA_MODEL_NAME)
    print(f"\nLLM Client Loaded: {llm_client.__class__.__name__}")
    
    chat_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are an experienced insurance claims analyst.

            Think through the problem step by step before reaching your conclusion.
            Finally, provide:
            1. Your reasoning
            2. Your final decision
            """
        ), (
            "human",
            """
            A vehicle was insured on January 1.

            The policy covers accidents occurring after the policy start date.

            The customer reports:
            - Accident Date: January 15
            - Claim Filed: January 18
            - Premium Status: Paid
            - Police Report: Available
            - Estimated Repair Cost: $4,800

            Should this claim be approved? Explain your reasoning step by step.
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