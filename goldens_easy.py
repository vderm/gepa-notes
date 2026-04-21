from deepeval.dataset.golden import Golden

# Straightforward factual Q&A — unambiguous single-answer questions.
# Good for a quick sanity check that the pipeline is working.

GOLDENS = [
    Golden(
        input="What is the capital of France?",
        expected_output="Paris",
    ),
    Golden(
        input="What is the chemical symbol for water?",
        expected_output="H2O",
    ),
    Golden(
        input="How many continents are there on Earth?",
        expected_output="Seven",
    ),
    Golden(
        input="Who wrote the play Hamlet?",
        expected_output="William Shakespeare",
    ),
    Golden(
        input="What is the speed of light in a vacuum?",
        expected_output="Approximately 299,792,458 metres per second (about 3 × 10^8 m/s)",
    ),
    Golden(
        input="What is the largest planet in our solar system?",
        expected_output="Jupiter",
    ),
    Golden(
        input="In what year did the First World War end?",
        expected_output="1918",
    ),
    Golden(
        input="What does DNA stand for?",
        expected_output="Deoxyribonucleic acid",
    ),
]
