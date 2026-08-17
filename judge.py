import json
import dspy


JUDGE_PROMPT = """
You are a STRICT claim-verification evaluator.

The user question may contain multiple factual claims.

QUESTION:
{question}

REFERENCE ANSWER:
{reference_answer}

GENERATED ANSWER:
{generated_answer}

First identify ALL distinct requirements in the question.

Analyze the user's question carefully and identify all the criteria, attributes, or comparisons requested.

For questions containing multiple criteria:
1. Evaluate each requested criterion independently.
2. Identify the product that best satisfies each criterion based on the provided product data.
3. Do not assume that one product must satisfy all criteria unless the question explicitly requires a single product.
4. Do not combine or confuse different criteria.
5. Do not omit any criterion requested by the user.
6. Return a clear result for every requested criterion.
7. Include the product name, Product ID, and the relevant value for each result.
8. Base the answer only on the provided product data. Do not guess or invent information.
9. If the requested information is unavailable in the product data, clearly state that it is unavailable.
10. Keep the answer concise, accurate, and directly relevant to the user's question.

Evaluate EACH requirement independently.

Do NOT give 5/5 simply because one part of the question
was answered correctly. 

CORRECTNESS:
5 = Correctly verifies all claims
4 = Correctly verifies most claims, minor omission
3 = Correctly verifies some claims
2 = Major claims are missed or incorrect
1 = Fails to verify the claims

RELEVANCE:
5 = Directly addresses every claim
4 = Mostly addresses the claims
3 = Addresses only some claims
2 = Includes substantial irrelevant content
1 = Does not address the claims

COMPLETENESS:
5 = Identifies and verifies every important claim,
    including the actual values where relevant
4 = One minor detail missing
3 = Several details missing
2 = Most claims/details missing
1 = Does not meaningfully verify the claims

IMPORTANT:

Do NOT compare only the final sentence.

Check every requested criterion individually.

If the question asks for:
- lowest price
- highest stock
- highest rating

then all three must be verified.

Different wording is acceptable as long as the factual
meaning is correct.

Extra information is acceptable if it is relevant.

Return ONLY JSON:

{{
    "correctness": 5,
    "relevance": 5,
    "completeness": 5,
    "overall_score": 5,
    "reason": "State which requested criteria were correctly or incorrectly answered."
}}
overall_score =
(correctness + relevance + completeness) / 3
"""
def judge_answer(
    question,
    reference_answer,
    generated_answer
):

    prompt = JUDGE_PROMPT.format(
        question=question,
        reference_answer=reference_answer,
        generated_answer=generated_answer
    )

    response = dspy.settings.lm(prompt)

    text = response[0] if isinstance(response, list) else str(response)

    text = text.strip()

    # Remove markdown JSON fences if returned by the LLM
    if "```json" in text:
        text = text.replace("```json", "")
        text = text.replace("```", "")
        text = text.strip()

    try:

        result = json.loads(text)

        # Ensure overall score exists
        if "overall_score" not in result:

            result["overall_score"] = round(
                (
                    result["correctness"]
                    + result["relevance"]
                    + result["completeness"]
                ) / 3,
                2
            )

        return result

    except (json.JSONDecodeError, KeyError, TypeError):

        return {
            "correctness": 1,
            "relevance": 1,
            "completeness": 1,
            "conciseness": 1,
            "overall_score": 1.0,
            "reason": "Invalid judge response."
        }