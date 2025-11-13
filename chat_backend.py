import os
import joblib
import numpy as np
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import google.generativeai as genai

# -------------------------
# Load environment variables
# -------------------------
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if not GEMINI_API_KEY:
    print("⚠️ GEMINI_API_KEY not found in environment! Please add it to your .env file.")
else:
    print(f"✅ Using Gemini model: {GEMINI_MODEL}")

# Configure Gemini client
genai.configure(api_key=GEMINI_API_KEY)

# -------------------------
# Load ML Model & Scaler
# -------------------------
MODEL_PATH = os.getenv("ML_MODEL_PATH", "best_model.pkl")
SCALER_PATH = os.getenv("SCALER_PATH", "scaler.pkl")

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("✅ Loaded ML model and scaler.")
except Exception as e:
    model = None
    scaler = None
    print("⚠️ Could not load ML model/scaler:", e)

# -------------------------
# FastAPI Setup
# -------------------------
app = FastAPI(title="Health Coach + Diabetes Predictor (Gemini 2.5 Edition)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for development
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# Session Handling
# -------------------------
sessions = {}  # session_id -> {"params": {}, "history": []}

PARAM_SPEC = [
    ("Pregnancies", "Number of pregnancies", float),
    ("Glucose", "Glucose level (mg/dL)", float),
    ("BloodPressure", "Blood pressure (mm Hg)", float),
    ("SkinThickness", "Skin thickness (mm)", float),
    ("Insulin", "Insulin level (IU/mL)", float),
    ("BMI", "Body Mass Index", float),
    ("DPF", "Diabetes Pedigree Function", float),
    ("Age", "Age (years)", float),
]

# -------------------------
# Pydantic Schemas
# -------------------------
class ChatRequest(BaseModel):
    session_id: str
    user_message: Optional[str] = None
    provided_params: Optional[dict] = None

class ChatResponse(BaseModel):
    reply: str
    finished: bool = False
    prediction: Optional[str] = None
    probability: Optional[float] = None
    advice: Optional[str] = None

# -------------------------
# Gemini Call Helper
# -------------------------
def call_gemini(prompt: str, temperature: float = 0.3) -> str:
    if not GEMINI_API_KEY:
        print("❌ ERROR: Gemini API key not configured!")
        return "(Gemini API key not configured.)"
    try:
        print(f"🔄 Calling Gemini model: {GEMINI_MODEL}")
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(prompt)
        result = response.text.strip()
        print(f"✅ Gemini response received: {len(result)} characters")
        return result
    except Exception as e:
        print(f"❌ Gemini API Error: {type(e).__name__}: {str(e)}")
        return f"(Gemini call failed: {e})"

# -------------------------
# Helper Functions
# -------------------------
def next_missing_param(session_data):
    for key, label, _ in PARAM_SPEC:
        if key not in session_data["params"]:
            return key, label
    return None, None

def try_save_numeric(session_data, text):
    key, label = next_missing_param(session_data)
    if not key:
        return False, "All parameters are already provided."
    try:
        val = float(text.replace(",", "").strip())
        session_data["params"][key] = val
        return True, f"✅ Saved {label} = {val}."
    except Exception:
        return False, f"❌ Could not interpret '{text}' as number for {label}. Please enter a valid numeric value."

# -------------------------
# /chat Endpoint
# -------------------------
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    sid = req.session_id
    if sid not in sessions:
        sessions[sid] = {"params": {}, "history": []}

    session = sessions[sid]

    # Update with provided params (if any)
    if req.provided_params:
        for k, _, typ in PARAM_SPEC:
            if k in req.provided_params:
                try:
                    session["params"][k] = typ(req.provided_params[k])
                except Exception:
                    pass

    # Handle user input
    if req.user_message:
        session["history"].append({"role": "user", "content": req.user_message})
        ok, msg = try_save_numeric(session, req.user_message)
        if ok:
            session["history"].append({"role": "assistant", "content": msg})
        else:
            followup = call_gemini(
                f"The user said: '{req.user_message}'. "
                "Respond kindly and help them provide the correct numeric input."
            )
            session["history"].append({"role": "assistant", "content": followup})

    # Ask next missing parameter
    key, label = next_missing_param(session)
    if key:
        prompt = f"Ask the user politely to provide their {label}."
        reply = call_gemini(prompt)
        if not reply or reply.startswith("(Gemini"):
            reply = f"Please provide your {label}."
        session["history"].append({"role": "assistant", "content": reply})
        return ChatResponse(reply=reply, finished=False)

    # All parameters provided — make prediction
    try:
        input_list = [session["params"][k] for k, _, _ in PARAM_SPEC]
        arr = np.array([input_list], dtype=float)
        arr_scaled = scaler.transform(arr) if scaler else arr
        if model is None:
            raise RuntimeError("ML model is not loaded.")

        pred = model.predict(arr_scaled)[0]
        prob = float(model.predict_proba(arr_scaled)[0][1]) if hasattr(model, "predict_proba") else None
        label = "Diabetic" if pred == 1 else "Non-Diabetic"

        advice_prompt = (
            f"A patient is predicted as {label}. "
            f"Here are their details: {session['params']}. "
            "Provide 4 short and practical lifestyle or diet tips to improve their health."
        )
        
        print(f"\n🏥 Generating health advice for {label} patient...")
        advice = None
        
        # Try to get advice from Gemini
        try:
            advice = call_gemini(advice_prompt)
            # Check if it's an error message
            if advice and not advice.startswith("(Gemini"):
                print(f"✅ Health advice generated successfully")
            else:
                print(f"⚠️ Gemini returned error or empty response: {advice}")
                advice = None
        except Exception as e:
            print(f"❌ Exception while generating advice: {type(e).__name__}: {e}")
            advice = None

        # If advice generation failed, provide fallback
        if not advice:
            if label == "Diabetic":
                advice = (
                    "💡 Health Tips for Diabetic Management:\n"
                    "1. Monitor blood glucose levels regularly\n"
                    "2. Eat balanced meals with whole grains and proteins\n"
                    "3. Exercise regularly (30 mins/day)\n"
                    "4. Consult with a healthcare provider for personalized care"
                )
            else:
                advice = (
                    "💡 Health Tips for Maintaining Good Health:\n"
                    "1. Maintain a balanced diet with fruits and vegetables\n"
                    "2. Exercise regularly (150 mins/week)\n"
                    "3. Monitor your health metrics periodically\n"
                    "4. Get regular check-ups with your doctor"
                )
            print(f"✅ Using fallback advice")

        sessions.pop(sid, None)

        return ChatResponse(
            reply=f"🩺 Prediction: {label}",
            finished=True,
            prediction=label,
            probability=prob,
            advice=advice
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# -------------------------
# /reset Endpoint
# -------------------------
@app.post("/reset")
def reset_session(sid: str):
    sessions.pop(sid, None)
    return {"ok": True}
