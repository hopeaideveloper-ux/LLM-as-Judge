import dspy

from config import MODEL_NAME


def configure_dspy():

    lm = dspy.LM(
        f"openai/{MODEL_NAME}"
    )

    dspy.configure(
        lm=lm
    )

    return lm