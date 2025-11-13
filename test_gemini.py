import os
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

print(f"🔍 Testing Gemini API Connection...")
print(f"API Key set: {bool(GEMINI_API_KEY)}")
print(f"Model: {GEMINI_MODEL}")

if not GEMINI_API_KEY:
    print("❌ ERROR: GEMINI_API_KEY is not set in .env file!")
    exit(1)

try:
    genai.configure(api_key=GEMINI_API_KEY)
    print("✅ API key configured")
    
    model = genai.GenerativeModel(GEMINI_MODEL)
    print(f"✅ Model loaded: {GEMINI_MODEL}")
    
    # Test simple prompt
    test_prompt = "Give me 2 health tips for diabetes prevention."
    print(f"\n🔄 Sending test prompt...")
    response = model.generate_content(test_prompt)
    print(f"✅ Response received:\n{response.text}")
    
except Exception as e:
    print(f"❌ ERROR: {type(e).__name__}: {e}")
    print(f"\nTroubleshooting steps:")
    print("1. Check that GEMINI_API_KEY is valid in .env file")
    print("2. Check that the model name is correct (gemini-2.5-flash)")
    print("3. Check your internet connection")
    print("4. Check if your API quota is exceeded")
