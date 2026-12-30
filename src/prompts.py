"""Prompts used for training and evaluation."""

DIRECT_PROMPT = """Use the financial evidence to answer the question.
Return only the final numerical answer. Express ratios as decimals.

Evidence:
{evidence}

Question:
{question}
"""

PROGRAM_PROMPT = """Generate a calculation program using add(a, b), subtract(a, b),
multiply(a, b) or divide(a, b). Use one or two operations.
Write numeric values directly, without $ signs or variable names.
For a two-step program, use #0 for the first result and separate
the operations with a comma and space.
Express ratios and percentages as decimals, for example 0.25 for 25%.
Return only the calculation program.

Evidence:
{evidence}

Question:
{question}
"""
