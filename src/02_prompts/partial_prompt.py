from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.prompts import PromptTemplate
from llm_client import get_llm_client
from utils.helpers import print_title, print_separator
from utils import common

def main():
    print_title("Partial Prompt with LLM Models using PromptTemplate")
    
    llm_client = get_llm_client(provider="local", model=common.MODEL_NAME)
    print(f"\nLLM Client Loaded: {llm_client.__class__.__name__}")
    
    template = """
        You're smart and expert in {domain} nad you train people into that.
        Explain concept of {topic}.
        Keep the explanation conside and under {word_limit} words.
    """
    
    template = PromptTemplate(
        template=template,
        input_variables=["domain", "topic", "word_limit"]
    )
    
    partial_prompt = template.partial(domain = "Software AI Engineer")
    
    prompt = partial_prompt.invoke({
        "topic": "RAG vs Production RAG",
        "word_limit": 500
    })
    
    print(f"\nPrompt: {prompt.text}\n")
    print_separator()

    response = llm_client.invoke(prompt)
    print(f"\nResponse: {response.content}\n")

if __name__ == "__main__":
    main()