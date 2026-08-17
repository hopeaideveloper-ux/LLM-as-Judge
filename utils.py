import pandas as pd


def load_products(path):

    return pd.read_csv(path)


def products_to_text(df):

    records = []

    for _, row in df.iterrows():

        records.append(
            f"""
Product ID: {row['Product_ID']}
Product: {row['Product_Name']}
Category: {row['Category']}
Brand: {row['Brand']}
Capacity: {row['Capacity']}
Price: ₹{row['Price_INR']}
Features: {row['Features']}
Warranty: {row['Warranty_Years']} Years
Rating: {row['Rating']}
Stock: {row['Stock']}
"""
        )

    return "\n".join(records)


def generate_training_examples(df):

    examples = []

    # Cheapest
    row = df.loc[df["Price_INR"].idxmin()]

    examples.append({
        "question": "Which product is the cheapest?",
        "reference_answer":
            f'{row["Product_Name"]} is the cheapest at '
            f'₹{int(row["Price_INR"])}.'
    })

    # Most expensive
    row = df.loc[df["Price_INR"].idxmax()]

    examples.append({
        "question": "Which product is the most expensive?",
        "reference_answer":
            f'{row["Product_Name"]} is the most expensive at '
            f'₹{int(row["Price_INR"])}.'
    })

    # Highest rating
    row = df.loc[df["Rating"].idxmax()]

    examples.append({
        "question": "Which product has the highest rating?",
        "reference_answer":
            f'{row["Product_Name"]} has the highest rating '
            f'of {row["Rating"]}.'
    })

    # Highest stock
    row = df.loc[df["Stock"].idxmax()]

    examples.append({
        "question": "Which product has the highest stock?",
        "reference_answer":
            f'{row["Product_Name"]} has the highest stock '
            f'of {int(row["Stock"])} units.'
    })

    return examples

def generate_reference_answer(question, df):

    question_lower = question.lower()

    # Normalize column names
    data = df.copy()

    data.columns = (
        data.columns
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Your actual CSV columns now become:
    # Product_ID      -> product_id
    # Product_Name    -> product_name
    # Price_INR       -> price_inr
    # Rating          -> rating
    # Stock           -> stock

    required_columns = [
        "product_id",
        "product_name",
        "category",
        "price_inr",
        "rating",
        "stock"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        print("\nMissing columns:", missing_columns)
        print("Available columns:", data.columns.tolist())
        return None

    # Filter category
    if "electric kettle" in question_lower:

        data = data[
            data["category"]
            .astype(str)
            .str.strip()
            .str.lower()
            == "electric kettle"
        ].copy()

    if data.empty:
        return None

    # Convert numeric values
    data["price_inr"] = (
        data["price_inr"]
        .astype(str)
        .str.replace("₹", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )

    data["rating"] = (
        data["rating"]
        .astype(float)
    )

    data["stock"] = (
        data["stock"]
        .astype(int)
    )

    answers = []

    # Lowest price
    if (
        "lowest price" in question_lower
        or "cheapest" in question_lower
        or "lowest priced" in question_lower
    ):

        row = data.loc[data["price_inr"].idxmin()]

        answers.append(
            "Lowest price:\n"
            f"{row['product_name']} ({row['product_id']}) — "
            f"₹{row['price_inr']:.0f}"
        )

    # Highest stock
    if (
        "highest stock" in question_lower
        or "most stock" in question_lower
    ):

        row = data.loc[data["stock"].idxmax()]

        answers.append(
            "Highest stock:\n"
            f"{row['product_name']} ({row['product_id']}) — "
            f"{row['stock']} units"
        )

    # Highest rating
    if (
        "highest rating" in question_lower
        or "best rating" in question_lower
        or "highest rated" in question_lower
    ):

        row = data.loc[data["rating"].idxmax()]

        answers.append(
            "Highest rating:\n"
            f"{row['product_name']} ({row['product_id']}) — "
            f"{row['rating']}"
        )

    if not answers:
        return None

    return "\n\n".join(answers)