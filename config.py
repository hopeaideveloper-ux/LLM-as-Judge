import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "gpt-5-mini"
)

PRODUCT_DATASET = "Product_Dataset.csv"

BOOTSTRAP_MAX_DEMOS = 4
BOOTSTRAP_MAX_ROUNDS = 1