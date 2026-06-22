from langchain_openai import ChatOpenAI

import config


def get_llm(temperature: float = 0.2, top_p: float = 0.95) -> ChatOpenAI:
    """
    Initializes a LangChain ChatOpenAI instance compatible with standard
    OpenAI endpoints or local Ollama configurations.
    """
    # Ollama requires an API key even if it is a dummy string
    api_key = config.API_KEY or "ollama"

    return ChatOpenAI(
        model=config.MODEL_NAME,
        openai_api_base=config.BASE_URL,
        openai_api_key=api_key,
        temperature=temperature,
        top_p=top_p,
        max_retries=3,
    )
