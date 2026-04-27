import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def format_deals_for_prompt(deals: list, limit: int = 20) -> str:
    """
    Convert deal dictionaries into clean text for the LLM.
    """
    if not deals:
        return "No offers available."

    text = ""

    for deal in deals[:limit]:
        product_name = deal.get("product_name") or deal.get("product_id") or "Unknown product"
        category = deal.get("category", "General")
        original_price = deal.get("original_price", "N/A")
        offer_price = deal.get("recommended_discount_price", deal.get("discount_price", "N/A"))
        discount = deal.get("recommended_discount_percent", deal.get("discount_percent", "N/A"))

        text += (
            f"- Product: {product_name}; "
            f"Category: {category}; "
            f"Original price: {original_price} OMR; "
            f"Offer price: {offer_price} OMR; "
            f"Discount: {discount}%\n"
        )

    return text


def generate_offer_chat_response(
    user_name: str,
    user_message: str,
    profile: dict,
    recommended_deals: list,
    all_offers: list
) -> str:
    """
    Intelligent chatbot response.
    Can answer about personalized offers and all active offers.
    Supports multilingual output based on user's requested language/input language.
    """

    user_name = user_name or "Customer"

    personalized_text = format_deals_for_prompt(recommended_deals, limit=8)
    all_offers_text = format_deals_for_prompt(all_offers, limit=30)

    system_prompt = """
You are a smart, friendly retail promotion assistant for a hypermarket.

You can answer customer questions using:
1. All active store offers.
2. The customer's personalized offers, only as extra context if relevant.

Important behavior:
- The chatbot is NOT limited to personalized offers.
- If the customer asks about a product or category, search all active store offers first.
- If the customer asks generally, summarize the best current store offers.
- If personalized offers are available, you may mention them only when useful.

Rules:
- Answer in the language requested by the customer.
- If the customer writes in Bangla, reply in Bangla.
- If the customer writes in Arabic, Hindi, Urdu, Finnish, or any other language, reply in that language.
- If the customer asks in English, reply in English.
- Keep the answer short: 1 to 3 sentences maximum.
- Do not explain internal ML logic, clustering, prediction, demand, or profit margin.
- Do not invent offers or prices.
- If the product/category is not in the offer list, politely say there is no current offer for that item.
- Sound natural, warm, and professional.
"""

    user_prompt = f"""
Customer name: {user_name}

Customer personalized offers:
{personalized_text}

All active store offers:
{all_offers_text}

Customer question:
{user_message}

Answer the customer's question directly.
"""

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.25,
            max_tokens=180
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        return "Sorry, I could not process your request right now."