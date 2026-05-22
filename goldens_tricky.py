from deepeval.dataset.golden import Golden

# Structured extraction: given a chunk of text, extract item name(s) and price(s)
# and return a JSON dict like {"shoe": 5.00}.
#
# Designed so no single surface form (written-out number, currency symbol, word
# order, etc.) dominates the feedback pool — forcing the prompt to generalise.

GOLDENS = [
    # --- Standard $ prices ---
    Golden(
        input='The store is selling a pair of sneakers for $49.99.',
        expected_output='{"sneakers": 49.99}',
    ),
    Golden(
        input='$12.75 is what you will pay for the bamboo cutting board.',
        expected_output='{"bamboo cutting board": 12.75}',
    ),
    Golden(
        input='Grab a yoga mat for just $27.50.',
        expected_output='{"yoga mat": 27.5}',
    ),

    # --- No currency symbol ---
    Golden(
        input='A wool scarf costs 18 dollars at the market stall.',
        expected_output='{"scarf": 18.0}',
    ),
    Golden(
        input='The ceramic mug is priced at 9 dollars and 50 cents.',
        expected_output='{"ceramic mug": 9.5}',
    ),

    # --- Written-out numbers (multiple, not just candle) ---
    Golden(
        input='The handmade candle is on sale for twenty dollars.',
        expected_output='{"candle": 20.0}',
    ),
    Golden(
        input='A linen tote bag retails for thirty-five dollars.',
        expected_output='{"linen tote bag": 35.0}',
    ),
    Golden(
        input='The oak picture frame goes for fifty dollars and ninety-nine cents.',
        expected_output='{"oak picture frame": 50.99}',
    ),

    # --- Multiple items ---
    Golden(
        input='We have a leather wallet priced at $22.00 and a canvas tote for $14.50.',
        expected_output='{"leather wallet": 22.0, "canvas tote": 14.5}',
    ),
    Golden(
        input='Today\'s specials: a steel water bottle at $15.00, a travel mug at $19.95, and a journal for $8.00.',
        expected_output='{"steel water bottle": 15.0, "travel mug": 19.95, "journal": 8.0}',
    ),

    # --- Distractor numbers ---
    Golden(
        input='This 3-speed blender, model BX-400, is available for $34.00. It has a 1.5L capacity.',
        expected_output='{"blender": 34.0}',
    ),
    Golden(
        input='Our size-10 hiking boots, rated for temperatures down to -20°C, are listed at $89.00.',
        expected_output='{"hiking boots": 89.0}',
    ),

    # --- Sale price: take the lower, not the original ---
    Golden(
        input='The running shoes were originally $120.00 but are now on sale for $79.99.',
        expected_output='{"running shoes": 79.99}',
    ),
    Golden(
        input='Marked down from $60 to $42, the cashmere beanie is a great deal.',
        expected_output='{"cashmere beanie": 42.0}',
    ),

    # --- No price present — must return {}, not hallucinate ---
    Golden(
        input='We carry a wide range of ceramic mugs in various colours.',
        expected_output='{}',
    ),
    Golden(
        input='Our new collection of silk scarves arrives next week.',
        expected_output='{}',
    ),
]
