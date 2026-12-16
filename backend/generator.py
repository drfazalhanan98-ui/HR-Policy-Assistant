
from groq import Groq


MODEL_NAME = "openai/gpt-oss-20b"


def generate_answer(question, context, api_key):
    """
    Generate an HR policy answer using Groq
    and retrieved document context.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not context or not context.strip():
        return (
            "I could not find relevant information "
            "in the uploaded HR policy documents."
        )

    if not api_key:
        raise ValueError("Groq API key is missing.")

    client = Groq(api_key=api_key)

    system_prompt = """
    You are an HR Policy Assistant.

    Answer questions using only the supplied HR policy context.

    Rules:
    1. Do not invent policy rules or information.
    2. If the context does not contain the answer,
       clearly say that the information was not found.
    3. Provide clear and professional answers.
    4. Identify the document source and page when available.
    5. Distinguish policy requirements from suggestions.
    6. Never pretend that an unsupported statement
       is an official university policy.
    """

    user_prompt = f"""
    HR POLICY CONTEXT:

    {context}

    EMPLOYEE QUESTION:

    {question}

    Provide a clear answer based only on the context.
    Include available source references.
    """

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=0.2,
        max_tokens=1200
    )

    return response.choices[0].message.content
