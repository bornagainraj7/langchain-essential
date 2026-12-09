import json
import os
from utils import common
import utils.file_loader as file_loader

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_anthropic import ChatAnthropic


load_dotenv()


def load_config(config_path: str = "config.json") -> dict:
    return file_loader.read_json(config_path)


def get_llm_client(provider: str | None = None, model: str | None = None):
    config = load_config()
    provider = (provider or config.get("provider", "")).lower()
    model = model or config.get("model", None)

    if provider == "openai":
        return ChatOpenAI(
            model=config["openai"]["model"],
            temperature=config["openai"]["temperature"],
            # max_tokens=config["openai"]["max_tokens"],
            api_key=os.getenv("OPENAI_API_KEY"),
        )
    elif provider == "gemini":
        return ChatGoogleGenerativeAI(
            model=config["gemini"]["model"],
            temperature=config["gemini"].get("temperature"),
            max_output_tokens=config["gemini"]["max_tokens"],
            api_key=os.getenv("GOOGLE_GEMINI_API_KEY"),
        )
    elif provider == "anthropic":
        return ChatAnthropic(
            model=config["anthropic"]["model"],
            temperature=config["anthropic"]["temperature"],
            max_tokens_to_sample=config["anthropic"]["max_tokens"],
            api_key=os.getenv("ANTHROPIC_API_KEY"),
        )
    elif provider == "local":
        model = model or "neohorse1"
        model_config = config.get(model, {})
        return ChatOpenAI(
            model=model_config.get("model", model),
            temperature=model_config.get("temperature", 0.1),
            # max_tokens=config[model]["max_tokens"],
            api_key=os.getenv("LOCAL_API_KEY"),
            base_url=common.LM_STUDIO_BASE_URL,
            # base_url=common.STRATA_BASE_URL,
        )
    else:
        raise ValueError(f"Unsupported provider: {provider}")