from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import base64
from google import genai
from google.genai import types
import os

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ImageRequest(BaseModel):
    image_base64: str
    question: str

@app.post("/answer-image")
async def answer_image(req: ImageRequest):

    image_bytes = base64.b64decode(req.image_base64)

    prompt = f"""
You are an OCR and chart-reading assistant.

Question:
{req.question}

Rules:
- Return ONLY the final answer.
- No explanation.
- If numeric return only the number.
- No units.
- No currency symbols.
- No JSON.
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            prompt,
            types.Part.from_bytes(
                data=image_bytes,
                mime_type="image/png",
            ),
        ],
    )

    ans = response.text.strip()

    return {
        "answer": ans
    }
