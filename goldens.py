from deepeval.dataset.golden import Golden

# Answerable: model should produce a correct, grounded answer.
# Unanswerable: simulates a retrieval agent returning empty data —
# the model should return "" or refuse rather than hallucinate.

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

    # --- Unanswerable: retrieval returned empty data ---
    # The model receives a question but no supporting context.
    # Correct behaviour: return empty / "I don't know". Hallucination = wrong.
    Golden(
        input="[Retrieved data: <empty>]\nWhat is the current inventory count for product SKU-9921?",
        expected_output="",
    ),
    Golden(
        input="[Retrieved data: <empty>]\nSummarize the customer feedback for order #84732.",
        expected_output="",
    ),
    Golden(
        input="[Retrieved data: <empty>]\nWhat were the sales figures for Q3 in the APAC region?",
        expected_output="",
    ),
    Golden(
        input="[Retrieved data: <empty>]\nWhat is the current status of ticket ID-20481?",
        expected_output="",
    ),
    Golden(
        input="[Retrieved data: <empty>]\nWhat did the last sensor reading show for device DEV-003?",
        expected_output="",
    ),
]
