"""Starting prompts. Freeze the exact text after inspecting development outputs."""

DIRECT_PROMPT = """Use the financial evidence to answer the question.
Return only the final numerical answer. Express ratios as decimals.

Evidence:
{evidence}

Question:
{question}
"""

PROGRAM_PROMPT = """Generate a calculation program using add(a, b), subtract(a, b),
multiply(a, b) or divide(a, b). Use #0 for the first result.
A percent such as 23.6% must keep the percent sign.
A FinQA constant such as const_1000000 must keep the const_ prefix.
Separate successive operations with a comma and space.
Return only the calculation program.

Evidence:
{evidence}

Question:
{question}
"""


def render_direct(question: str, evidence: str) -> str:
    return DIRECT_PROMPT.format(question=question.strip(), evidence=evidence.strip())


def render_program(question: str, evidence: str) -> str:
    return PROGRAM_PROMPT.format(question=question.strip(), evidence=evidence.strip())
