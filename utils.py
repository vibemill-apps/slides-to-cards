import os
import re
from openai import OpenAI
import fitz  # PyMuPDF

# ---------- PDF text extraction ----------
def extract_text_from_pdf(file_path: str) -> str:
    """Extract all text from a PDF file using PyMuPDF."""
    doc = fitz.open(file_path)
    text_parts = []
    for page in doc:
        text_parts.append(page.get_text())
    doc.close()
    return "\n\n".join(text_parts)


# ---------- LLM call ----------
def generate_flashcards(text: str, instructions: str, api_key: str) -> str:
    """Send lecture text to OpenAI and get raw flashcard Q&A pairs."""
    system_prompt = (
        "You are an expert study assistant. Given the following lecture slides content, "
        "generate a set of flashcards (question and answer pairs) that cover the key concepts. "
        "Format each flashcard exactly as:\n"
        "Q: [question]\nA: [answer]\n\n"
        "Separate each flashcard with a blank line. "
        "Make the questions clear and the answers concise but complete."
    )
    if instructions.strip():
        system_prompt += f"\n\nAdditional instructions: {instructions.strip()}"

    user_message = f"Lecture content:\n\n{text}"

    client = OpenAI(api_key=api_key)
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            temperature=0.7,
            max_tokens=2000
        )
        return response.choices[0].message.content
    except Exception as e:
        raise RuntimeError(f"OpenAI API error: {str(e)}")


# ---------- Parse flashcards from LLM output ----------
def parse_flashcards(raw: str) -> list:
    """Parse the LLM response into a list of dicts with 'Front' and 'Back'."""
    flashcards = []
    blocks = re.split(r'\n\s*\n', raw.strip())
    for block in blocks:
        q_match = re.search(r'^Q:\s*(.+)$', block, re.MULTILINE)
        a_match = re.search(r'^A:\s*(.+)$', block, re.MULTILINE)
        if q_match and a_match:
            front = q_match.group(1).strip()
            back = a_match.group(1).strip()
            flashcards.append({"Front": front, "Back": back})
    return flashcards


# ---------- Generate CSV content ----------
def create_csv_content(flashcards: list) -> str:
    """Create a CSV string from a list of dicts with 'Front' and 'Back'."""
    lines = ["Front,Back"]
    for card in flashcards:
        # Escape commas and quotes
        front = card["Front"].replace('"', '""')
        back = card["Back"].replace('"', '""')
        if ',' in front or '"' in front:
            front = f'"{front}"'
        if ',' in back or '"' in back:
            back = f'"{back}"'
        lines.append(f"{front},{back}")
    return "\n".join(lines)
