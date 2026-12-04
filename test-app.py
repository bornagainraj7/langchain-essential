from llm_client import get_llm_client
from utils.helpers import print_title, print_timestamp, execution_time, print_separator
from langchain_google_genai import ChatGoogleGenerativeAI

def main():
    print_title("LLM Langchain Test Application")

    try:
        llm = get_llm_client()
        print(f"LLM Client loaded: {llm.__class__.__name__}")
        print_separator()

        print("Type 'exit' or 'quit' to end the session.")

        while True:
            user_input = input("\nYou: ")
            if user_input.lower() in ['exit', 'quit']:
                print("\nEnding the session. Goodbye!")
                break

            if isinstance(llm, ChatGoogleGenerativeAI):
                response = llm.invoke(
                    user_input,
                    automatic_function_calling={"disable": True},
                )
            else:
                response = llm.invoke(user_input)
            # print(f"\nLLM Raw Response: {response}\n\n")
            print(f"\nAI Response: {response.content}\n\n")

    except Exception as e:
        print(f"Error occurred: {e}")


if __name__ == "__main__":
    main()
