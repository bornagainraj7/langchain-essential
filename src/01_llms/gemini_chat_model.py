from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if (str(PROJECT_ROOT) not in sys.path):
    sys.path.append(str(PROJECT_ROOT))

from utils.helpers import print_separator, print_title
from llm_client import get_llm_client


def chat_with_gemini() -> None:
    """
    Send a simple prompt to configured LLM model and prints the response using gemini-3.5-flash-lite model.
    This example demonstrates the most basic interaction with LLMs in LangChain.

    """
    llm = get_llm_client(provider="gemini")
    print("\nLLM Client loaded: ", llm.__class__.__name__)
    print_title("Chat with Gemini 3.5 Flash Lite Model")

    prompt = """
    Explain the concepts of LLM in LangChain in simple terms, suitable for a beginner.
    """

    print(f"\nUser Prompt: {prompt.strip()}\n")
    print_separator()

    response = llm.invoke(prompt, automatic_function_calling = {"disable": True})
    print(f"\nResponse type: {type(response)}\n")
    print(f"\nAI Response: {response.content[0]['text']}\n")
    # print(f"\nAI Response: {response.content[0].get('text')}\n")


if __name__ == "__main__":
    chat_with_gemini()