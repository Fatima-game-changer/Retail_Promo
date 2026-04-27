import os
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from backend.llm_service import generate_offer_chat_response

from backend.recommender import get_personalized_promotions

BASE_DIR = os.path.dirname(__file__)
PROMOTIONS_PATH = os.path.join(BASE_DIR, "data", "promotions.csv")

app = FastAPI(title="Conversational AI Promotion Engine")

# Static files and templates
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

class ChatRequest(BaseModel):
    phone: str | None = None
    message: str

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/personalized-promotions/{phone}")
def personalized_promotions(phone: str):
    return get_personalized_promotions(phone)


@app.get("/all-promotions")
def all_promotions():
    promotions = pd.read_csv(PROMOTIONS_PATH)
    return {"promotions": promotions.to_dict(orient="records")}

@app.post("/chat")
def chat(request: ChatRequest):
    promotions = pd.read_csv(PROMOTIONS_PATH)
    all_offers = promotions.to_dict(orient="records")

    phone = request.phone.strip() if request.phone else ""

    # If phone is provided, try to get personalized data
    if phone:
        data = get_personalized_promotions(phone)

        if data.get("found"):
            user = data.get("user", {})
            profile = data.get("profile", {})
            deals = data.get("recommended_deals", [])

            reply = generate_offer_chat_response(
                user_name=user.get("name", "Customer"),
                user_message=request.message,
                profile=profile,
                recommended_deals=deals,
                all_offers=all_offers
            )

            return {"reply": reply}

    # If no phone or user not found, answer using all store offers
    reply = generate_offer_chat_response(
        user_name="Customer",
        user_message=request.message,
        profile={},
        recommended_deals=[],
        all_offers=all_offers
    )

    return {"reply": reply}