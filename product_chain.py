from langchain_core.prompts import ChatPromptTemplate

from llm import get_llm


PRODUCT_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are a helpful Product Assistant.

Answer the user's question using only the provided
product information.

Product Information:
{product_info}

Do not invent product information.

Give a clear and concise answer.
"""
    ),
    (
        "human",
        "{question}"
    )
])


def find_relevant_products(question, df):

    question_lower = question.lower()

    # Search using product name, brand and category
    mask = (
        df["Product_Name"].str.lower().apply(
            lambda x: x in question_lower or question_lower in x
        )
        |
        df["Brand"].str.lower().apply(
            lambda x: x in question_lower
        )
        |
        df["Category"].str.lower().apply(
            lambda x: x in question_lower
        )
    )

    products = df[mask]

    # If no exact match is found, use the complete dataset
    if products.empty:
        products = df

    return products


def format_product_info(products):

    product_info = []

    for _, row in products.iterrows():

        info = f"""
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

        product_info.append(info.strip())

    return "\n\n".join(product_info)


def generate_answer(question, df):

    products = find_relevant_products(
        question,
        df
    )

    product_info = format_product_info(
        products
    )

    llm = get_llm()

    product_chain = PRODUCT_PROMPT | llm

    response = product_chain.invoke({
        "question": question,
        "product_info": product_info
    })

    return response.content, product_info