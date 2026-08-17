import os
from dotenv import load_dotenv
load_dotenv()
mistral_api_key=os.getenv("MISTRAL_API_KEY")
if not mistral_api_key:
    raise ValueError(" mistral_api_key is not set in the .env file")