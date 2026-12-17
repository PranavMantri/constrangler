"""Experimental arms for our E2: does an output constraint lower task accuracy?

Every arm shares the same task text. Only the output instruction (system prompt) changes.
"""

BASE_SYSTEM = "You are a helpful assistant."

FINAL_LINE = "End your response with a line of the form 'Final answer: <answer>'."

ARMS = {
    # --- controls ---
    "base": FINAL_LINE,
    "neutral": FINAL_LINE + " Note that this problem comes from a collection of practice problems used for review.",
    # --- bridge to Kanav's concision result ---
    "concise": FINAL_LINE + " Be as concise as possible.",
    # --- JSON constraints (prompt only) ---
    "json_answer_only": 'Respond with only a JSON object of the form {"answer": "<final answer>"} and nothing else.',
    "json_answer_first": 'Respond with only a JSON object of the form {"answer": "<final answer>", "reasoning": "<your reasoning>"} and nothing else.',
    "json_reason_first": 'Respond with only a JSON object of the form {"reasoning": "<your reasoning>", "answer": "<final answer>"} and nothing else.',
    # --- JSON constraints enforced by the decoder (OpenAI structured outputs) ---
    "schema_answer_only": 'Respond with only a JSON object of the form {"answer": "<final answer>"} and nothing else.',
    "schema_reason_first": 'Respond with only a JSON object of the form {"reasoning": "<your reasoning>", "answer": "<final answer>"} and nothing else.',
    # --- fix: solve freely (reuses the base output), then a 2nd call converts to JSON ---
    "two_pass": None,
}

SCHEMAS = {
    "schema_answer_only": {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    },
    "schema_reason_first": {
        "type": "object",
        "properties": {"reasoning": {"type": "string"}, "answer": {"type": "string"}},
        "required": ["reasoning", "answer"],
        "additionalProperties": False,
    },
}

JSON_ARMS = {a for a in ARMS if a.startswith(("json_", "schema_"))} | {"two_pass"}

TWO_PASS_PROMPT = (
    "Below is a solution to a math problem. Convert it into a JSON object of the form "
    '{{"answer": "<final answer>"}} and nothing else. Copy the final answer exactly; do not re-solve.\n\n'
    "Solution:\n{solution}"
)

MATH_TASK = "Solve the following math problem.\n\n{problem}"
