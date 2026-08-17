import dspy

from config import PRODUCT_DATASET

from llm import configure_dspy
from modules import ProductPredict
from optimizer import optimize_module
from judge import judge_answer
from utils import (
    load_products,
    products_to_text,
    generate_reference_answer,
    generate_training_examples
)

def print_results(before, after):

    print("\n")
    print("=" * 80)
    print("                 DSPy LLM-AS-JUDGE RESULTS")
    print("=" * 80)

    print(
        f"{'Metric':<20}"
        f"{'Before Optimization':<28}"
        f"{'After Optimization':<28}"
    )

    print("-" * 80)

    print(
        f"{'Correctness':<20}"
        f"{before['correctness']}/5"
        f"{'':<22}"
        f"{after['correctness']}/5"
    )

    print(
        f"{'Relevance':<20}"
        f"{before['relevance']}/5"
        f"{'':<22}"
        f"{after['relevance']}/5"
    )

    print(
        f"{'Completeness':<20}"
        f"{before['completeness']}/5"
        f"{'':<22}"
        f"{after['completeness']}/5"
    )

    print(
        f"{'Overall Score':<20}"
        f"{before['overall_score']}/5"
        f"{'':<22}"
        f"{after['overall_score']}/5"
    )

    print("=" * 80)


def main():

    
    # Configure DSPy
    

    configure_dspy()

    
    # Load data
    

    df = load_products(PRODUCT_DATASET)

    product_data = products_to_text(df)

    
    # User Question
    

    question = input("\nEnter your question: ")

    reference_answer = generate_reference_answer(
        question,
        df
    )

    if reference_answer is None:

        print(
            "\nUnable to generate a reference answer "
            "for this question."
        )

        return
    
    # BEFORE OPTIMIZATION
    

    print("\nGenerating answer using DSPy Predict...")

    baseline_module = ProductPredict()

    baseline_prediction = baseline_module(
        question=question,
        product_data=product_data
    )

    baseline_answer = baseline_prediction.answer

    print("\nGenerated Answer:")
    print(baseline_answer)

    
    # LLM AS JUDGE - BEFORE
    

    print("\nEvaluating Before Optimization...")

    before_score = judge_answer(
        question,
        reference_answer,
        baseline_answer
    )

    
    # Create Bootstrap Training Examples
    

    training_data = generate_training_examples(df)

    trainset = []

    for item in training_data:

        trainset.append(
            dspy.Example(
                question=item["question"],
                product_data=product_data,
                reference_answer=item["reference_answer"]
            ).with_inputs(
                "question",
                "product_data"
            )
        )

    
    # BOOTSTRAP FEWSHOT
    

    print("\nRunning BootstrapFewShot Optimization...")

    optimized_module = optimize_module(
        trainset
    )

    
    # AFTER OPTIMIZATION
    

    optimized_prediction = optimized_module(
        question=question,
        product_data=product_data
    )

    optimized_answer = optimized_prediction.answer

    print("\nOptimized DSPy Answer:")
    print(optimized_answer)

    
    # LLM JUDGE - AFTER
    

    print("\nEvaluating After Optimization...")

    after_score = judge_answer(
        question,
        reference_answer,
        optimized_answer
    )

    
    # RESULTS TABLE
    

    print_results(
        before_score,
        after_score
    )

    
    # Details
    

    print("\nQuestion:")
    print(question)

    print("\nReference Answer:")
    print(reference_answer)

    print("\nBefore Optimization Reason:")
    print(before_score["reason"])

    print("\nAfter Optimization Reason:")
    print(after_score["reason"])


if __name__ == "__main__":
    main()