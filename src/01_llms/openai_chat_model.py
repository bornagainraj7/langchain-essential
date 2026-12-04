from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.helpers import print_separator
from llm_client import get_llm_client


def chat_with_model() -> None:
    """
    Send a simple prompt to configured LLM model and prints the response using gpt-5-nano model.
    This example demonstrates the most basic interaction with LLMs in LangChain.

    """
    llm = get_llm_client()
    print("\nLLM Client loaded: ", llm.__class__.__name__)
    print_separator()

    prompt = """
    Explain the concepts of LLM in LangChain in simple terms, suitable for a beginner.
    """

    print(f"\nUser Prompt: {prompt.strip()}\n")
    print_separator()
    response = llm.invoke(prompt)
    print(f"\nResponse type: {type(response)}\n")
    print(f"\nAI Response: {response.content}\n")


if __name__ == "__main__":
    chat_with_model()