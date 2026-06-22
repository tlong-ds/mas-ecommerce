import os
from dotenv import load_dotenv

# Load .env file at module import time
load_dotenv()

# API configuration
# Compatible with both OpenAI and Ollama local hosting.
# By default, configures to connect to a local Ollama instance.
API_KEY = os.environ.get("SUPERVISOR_API_KEY", os.environ.get("API_KEY", "ollama"))
BASE_URL = os.environ.get("SUPERVISOR_BASE_URL", os.environ.get("BASE_URL", "http://localhost:11434/v1"))
MODEL_NAME = os.environ.get(
    "SUPERVISOR_MODEL", os.environ.get("MODEL_NAME", "qwen2.5:32b")
)  # Can be changed to target model


# Supervision thresholds (from the ICLR 2026 paper Appendix A.3.2)
TAU_LEN = int(
    os.environ.get("SUPERVISOR_TAU_LEN", 3000)
)  # Max observation length threshold
TAU_STEP = int(os.environ.get("SUPERVISOR_TAU_STEP", 5))  # Max steps per sub-task
TAU_LOOP = int(
    os.environ.get("SUPERVISOR_TAU_LOOP", 2)
)  # Max consecutive identical actions
MAX_GUIDANCE_PER_TASK = int(
    os.environ.get("SUPERVISOR_MAX_GUIDANCE", 2)
)  # Defense limit to prevent loops
