import os
from dotenv import load_dotenv
from skllm.config import SKLLMConfig

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY not found. Create a .env file."
    )

SKLLMConfig.set_openai_key(GROQ_API_KEY)

SKLLMConfig.set_gpt_url(
    "https://api.groq.com/openai/v1/"
)