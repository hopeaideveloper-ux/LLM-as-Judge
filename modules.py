import dspy


class ProductPredict(dspy.Module):

    def __init__(self):
        super().__init__()

        self.predict = dspy.Predict(
            "question, product_data -> answer"
        )

    def forward(self, question, product_data):

        return self.predict(
            question=question,
            product_data=product_data
        )