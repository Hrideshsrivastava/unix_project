# server.py
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
import os
import google.generativeai as genai

app = FastAPI(title="UNIX-Mate Backend (Gemini Edition)")

# --- Environment variables ---
GEMINI_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_KEY:
    raise RuntimeError("Set GEMINI_API_KEY environment variable before starting server.")

PROTOTYPE_TOKEN = os.environ.get("PROTOTYPE_TOKEN", "demo-secret")

genai.configure(api_key=GEMINI_KEY)

# --- Request model ---
class Req(BaseModel):
    text: str

# --- Gemini call ---
def call_gemini(prompt: str) -> str:
    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)
    return response.text.strip()

# --- Prompt template ---
INSTRUCTION_PREFIX = (
    "You are a linux shell expert. The user will describe a task in plain English. "
    "Respond ONLY with one or two valid shell commands that achieve it. "
    "No explanations, markdown, or extra text."
)

@app.post("/v1/cmd")
async def gen_command(req: Req, x_token: str = Header(None)):
    # simple auth between client and server
    if x_token != PROTOTYPE_TOKEN:
        raise HTTPException(status_code=401, detail="Unauthorized")

    user_text = req.text.strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="Empty request")

    prompt = f"{INSTRUCTION_PREFIX}\n\nUser request: {user_text}\n\nCommand:"

    try:
        cmd_text = call_gemini(prompt)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini API error: {str(e)}")

    # keep only first 2 non-empty lines
    lines = [l.strip() for l in cmd_text.splitlines() if l.strip()]
    answer = " && ".join(lines[:2]) if lines else ""
    if not answer:
        raise HTTPException(status_code=500, detail="Model returned empty response")

    return {"command": answer}
