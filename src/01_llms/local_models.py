from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if (str(PROJECT_ROOT) not in sys.path):
    sys.path.append(str(PROJECT_ROOT))

from utils.helpers import print_separator, print_title
from llm_client import get_llm_client


def chat_with_local_model() -> None:
    """
    Send a simple prompt to configured LLM model and prints the response using local model.
    This example demonstrates the most basic interaction with LLMs in LangChain.

    """
    model = "deepseekr1"  # Specify the local model name here
    llm = get_llm_client(provider="local", model=model)
    print("\nLLM Client loaded: ", llm.__class__.__name__)
    print_title(f"\nChat with Local Model using '{model}'")

    prompt = """
    Explain the concepts of LLM in LangChain in simple terms, suitable for a beginner.
    """

    print(f"\nUser Prompt: {prompt.strip()}\n")
    print_separator()

    response = llm.invoke(prompt)
    print(f"\nResponse type: {type(response)}\n")
    print(f"\nAI Response: {response.content}\n")


if __name__ == "__main__":
    chat_with_local_model()