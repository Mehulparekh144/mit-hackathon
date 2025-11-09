from dotenv import load_dotenv
import google.generativeai as genai
import os

load_dotenv()

def get_gemini():
    api_key = os.environ.get("GOOGLE_API_KEY")
    genai.configure(api_key=api_key)
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found in environment variables")

    return genai
