import dspy

from modules import ProductPredict
from config import (
    BOOTSTRAP_MAX_DEMOS,
    BOOTSTRAP_MAX_ROUNDS
)


def metric(example, prediction, trace=None):

    if not hasattr(prediction, "answer"):
        return 0.0

    predicted = prediction.answer.lower()

    reference = example.reference_answer.lower()

    # Check important factual information
    reference_words = reference.split()

    important_words = [
        word.strip(".,₹")
        for word in reference_words
        if len(word.strip(".,₹")) > 3
    ]

    matches = sum(
        1
        for word in important_words
        if word in predicted
    )

    score = matches / max(len(important_words), 1)

    return score


def optimize_module(trainset):

    optimizer = dspy.BootstrapFewShot(
        metric=metric,
        max_bootstrapped_demos=BOOTSTRAP_MAX_DEMOS,
        max_rounds=BOOTSTRAP_MAX_ROUNDS
    )

    module = ProductPredict()

    optimized_module = optimizer.compile(
        module,
        trainset=trainset
    )

    return optimized_module