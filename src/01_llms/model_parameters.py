from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.helpers import print_separator, print_title
from llm_client import get_llm_client


PARAMETER_DEMOS = [
    {
        "title": "Temperature",
        "description": "Controls the randomness of the model's output. Higher values (e.g., 0.8) make the output more creative, while lower values (e.g., 0.2) make it more focused and factual.",
        "params": { "temperature": 0.8 },
        "prompt": "Write a short story about a robot learning to dance."
    },
    {
        "title": "Max Tokens",
        "description": "Controls the maximum number of tokens in the model's output. Higher values allow for longer responses, while lower values result in more concise outputs.",
        "params": { "max_tokens": 100 },
        "prompt": "Write a short summary about the difference between LLM and Langchain."
    },
    {
        "title": "Top-p (Nucleus Sampling)",
        "description": "Controls the diversity of the model's output by sampling from the top p% of the probability distribution. Lower values (e.g., 0.5) make the output more focused, while higher values (e.g., 0.9) allow for more diverse responses.",
        "params": { "top_p": 0.5 },
        "prompt": "Write a short summary about the difference between LLM and Langchain."
    },
    {
        "title": "Frequency Penalty",
        "description": "Controls the penalty for repeating tokens in the model's output. Higher values (e.g., 0.5) make the output less repetitive, while lower values (e.g., 0.0) allow for more repetition.",
        "params": { "frequency_penalty": 0.7 },
        "prompt": "Write a short summary about the difference between LLM and Langchain."
    },
    {
        "title": "Presence Penalty",
        "description": "Controls the penalty for introducing new tokens in the model's output. Higher values (e.g., 0.5) make the output less repetitive, while lower values (e.g., 0.0) allow for more repetition.",
        "params": { "presence_penalty": 0.3 },
        "prompt": "Suggest future technologies for smart cities."
    },
    {
        "title": "Stop Sequences",
        "description": "Controls the sequences that will stop the model from generating further tokens. This can be useful for limiting the length of the output or preventing the model from generating certain types of content.",
        "params": { "stop": ["4. "] },
        "prompt": "List 5 popular programming languages."
    }   
]


def main():
    """
    Demonstrates the effects of different model parameters on the output of a language model.
    It iterates through a list of parameter demos.
    """
    print_title("Common LLM Parameters with LLM Client")

    llm = get_llm_client(provider="local", model="neohorse1")

    for demo in PARAMETER_DEMOS:
        print(f"\nTitle: {demo['title']}")
        print(f"\nDescription: {demo['description']}")
        print(f"\nParameters: {demo['params']}")
        print(f"\nPrompt: {demo['prompt']}")
        print_separator()

        # response = llm.invoke(demo['prompt'], **demo['params'])
        response = llm.bind(**demo['params']).invoke(demo['prompt'])
        print(f"\nAI Response: {response.content}\n")

        print_separator()


if __name__ == "__main__":
    main()