from deepeval.dataset.golden import Golden

# Structured extraction: given a chunk of text, extract item name(s) and price(s)
# and return a JSON dict like {"shoe": 5.00}.
#
# Tests cover: currency symbols, prose descriptions, multiple items,
# ambiguous numbers, distractors, missing prices, and noisy formatting.

GOLDENS = [
    # Basic — price buried in a sentence
    Golden(
        input='The store is selling a pair of sneakers for $49.99.',
        expected_output='{"sneakers": 49.99}',
    ),
    # Currency symbol variant (no $)
    Golden(
        input='A wool scarf costs 18 dollars at the market stall.',
        expected_output='{"scarf": 18.0}',
    ),
    # Multiple items — both must be extracted
    Golden(
        input='We have a leather wallet priced at $22.00 and a canvas tote for $14.50.',
        expected_output='{"leather wallet": 22.0, "canvas tote": 14.5}',
    ),
    # Distractor numbers — only the price should be extracted
    Golden(
        input='This 3-speed blender, model BX-400, is available for $34.00. It has a 1.5L capacity.',
        expected_output='{"blender": 34.0}',
    ),
    # Price at the start, item at the end
    Golden(
        input='$12.75 is what you will pay for the bamboo cutting board.',
        expected_output='{"bamboo cutting board": 12.75}',
    ),
    # Noisy formatting — price written as words
    Golden(
        input='The handmade candle is on sale for twenty dollars.',
        expected_output='{"candle": 20.0}',
    ),
    # No price present — should return empty dict, not hallucinate
    Golden(
        input='We carry a wide range of ceramic mugs in various colours.',
        expected_output='{}',
    ),
    # Multiple prices for the same item — take the sale price
    Golden(
        input='The running shoes were originally $120.00 but are now on sale for $79.99.',
        expected_output='{"running shoes": 79.99}',
    ),
]
