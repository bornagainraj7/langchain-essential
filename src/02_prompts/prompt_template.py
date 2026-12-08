from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.prompts import PromptTemplate

from llm_client import get_llm_client
from utils.helpers import print_title, print_separator
from utils.common import MODEL_NAME


def main():
    print_title("Chat with LLM Models using PromptTemplate")

    llm = get_llm_client(provider="local", model=MODEL_NAME)
    print("\nLLM Client loaded: ", llm.__class__.__name__)

    template = """
    You are a helpful expert assistant in {profession}. 
    Please explain the concept of {topic} in a clear and concise manner.
    Keep the explanation simple and suitable for a beginner and under {word_limit} words.
    """

    prompt_template = PromptTemplate(
        input_variables=["profession", "topic", "word_limit"],
        template=template
    )

    prompt = prompt_template.invoke({
        "profession": "AI Software Engineer",
        "topic": "Vector DB",
        "word_limit": 200
    })

    # print(f"\nPrompt Template: {prompt}\n")
    # print_separator()
    print(f"\nPrompt: {prompt.text}\n")
    print_separator()

    response = llm.invoke(prompt)
    print(f"\nResponse: {response.content}\n")

if __name__ == "__main__":
    main()