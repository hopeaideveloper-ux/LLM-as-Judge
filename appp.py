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

# PRINT RESULTS


def print_results(before, after):

    print("\n")
    print("=" * 90)
    print("                    DSPy LLM-AS-JUDGE RESULTS")
    print("=" * 90)

    print(
        f"{'Metric':<20}"
        f"{'Before Optimization':<30}"
        f"{'After Optimization':<30}"
    )

    print("-" * 90)

    print(
        f"{'Correctness':<20}"
        f"{before['correctness']}/5"
        f"{'':<24}"
        f"{after['correctness']}/5"
    )

    print(
        f"{'Relevance':<20}"
        f"{before['relevance']}/5"
        f"{'':<24}"
        f"{after['relevance']}/5"
    )

    print(
        f"{'Completeness':<20}"
        f"{before['completeness']}/5"
        f"{'':<24}"
        f"{after['completeness']}/5"
    )

    print(
        f"{'Overall Score':<20}"
        f"{before['overall_score']}/5"
        f"{'':<24}"
        f"{after['overall_score']}/5"
    )

    print("=" * 90)

    
    # Improvement

    improvement = (
        after["overall_score"]
        - before["overall_score"]
    )

    print(f"\nScore Improvement: {improvement:+.2f}")

    if improvement > 0:
        print("Optimization Result: IMPROVED")
    elif improvement == 0:
        print("Optimization Result: NO CHANGE")
    else:
        print("Optimization Result: DEGRADED")

    print("=" * 90)



# MAIN


def main():

    
    # Configure DSPy
    

    configure_dspy()

    
    # Load Product Dataset
    

    df = load_products(PRODUCT_DATASET)

    product_data = products_to_text(df)

    
    # User Question
    

    question = input("\nEnter your question: ")

    
    # Generate COMPLETE Reference Answer
    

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

    
    # Show Reference
    

    print("\nReference Answer Generated:")
    print(reference_answer)

   
    # BEFORE OPTIMIZATION
   

    print("\n" + "=" * 70)
    print("BEFORE OPTIMIZATION")
    print("=" * 70)

    #print("\nGenerating answer using DSPy Predict...")

    baseline_module = ProductPredict()

    baseline_prediction = baseline_module(
        question=question,
        product_data=product_data
    )

    baseline_answer = baseline_prediction.answer

    print("\nGenerated Answer:")
    print(baseline_answer)

    
    # Judge BEFORE
    

    print("\nEvaluating Before Optimization...")

    before_score = judge_answer(
        question=question,
        reference_answer=reference_answer,
        generated_answer=baseline_answer
    )

   
    # CREATE TRAINING EXAMPLES
   

    print("\nCreating BootstrapFewShot training examples...")

    training_data = generate_training_examples(df)

    trainset = []

    for item in training_data:

        example = dspy.Example(
            question=item["question"],
            product_data=product_data,
            answer=item["reference_answer"],
            reference_answer=item["reference_answer"]
        ).with_inputs(
            "question",
            "product_data"
        )

        trainset.append(example)

    #print(
     #   f"Training Examples Created: {len(trainset)}"
    #)

   
    # BOOTSTRAP FEWSHOT OPTIMIZATION
   

    print("\n" + "=" * 70)
    print("RUNNING BOOTSTRAP FEWSHOT OPTIMIZATION")
    print("=" * 70)

    optimized_module = optimize_module(
        trainset
    )

   
    # AFTER OPTIMIZATION
   

    print("\n" + "=" * 70)
    print("AFTER OPTIMIZATION")
    print("=" * 70)

    optimized_prediction = optimized_module(
        question=question,
        product_data=product_data
    )

    optimized_answer = optimized_prediction.answer

    print("\nOptimized DSPy Answer:")
    print(optimized_answer)

    
    # Judge AFTER
    

    #print("\nEvaluating After Optimization...")

    after_score = judge_answer(
        question=question,
        reference_answer=reference_answer,
        generated_answer=optimized_answer
    )

   
    # RESULTS
   

    print_results(
        before_score,
        after_score
    )

   
    # DETAILED EVALUATION
   

    print("\n" + "=" * 90)
    print("                         EVALUATION DETAILS")
    print("=" * 90)

    print("\nQuestion:")
    print(question)

    #print("\nReference Answer:")
    #print(reference_answer)

    print("\nBefore Optimization Answer:")
    print(baseline_answer)

    print("\nBefore Optimization Reason:")
    print(before_score["reason"])

    print("\nAfter Optimization Answer:")
    print(optimized_answer)

    print("\nAfter Optimization Reason:")
    print(after_score["reason"])

    print("\n" + "=" * 90)



# ENTRY POINT


if __name__ == "__main__":
    main()