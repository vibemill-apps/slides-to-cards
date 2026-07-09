import gradio as gr
import os
from utils import extract_text_from_pdf, generate_flashcards, parse_flashcards, create_csv_content
from openai import OpenAI
import tempfile

# ---------- Core generation function ----------
def generate_from_input(pdf_file, text_input, instructions):
    # Determine source text
    if pdf_file is not None:
        try:
            text = extract_text_from_pdf(pdf_file.name)
        except Exception as e:
            return None, f"Error reading PDF: {str(e)}"
    elif text_input.strip():
        text = text_input.strip()
    else:
        return None, "Please upload a PDF or paste lecture content."

    if not text:
        return None, "No text could be extracted from the input."

    # Check API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None, "Please set OPENAI_API_KEY in this Space's secrets to enable inference."

    try:
        flashcards_str = generate_flashcards(text, instructions, api_key)
        flashcards = parse_flashcards(flashcards_str)
        if not flashcards:
            return None, "Could not parse any flashcards from the response. The AI may have returned an unexpected format."
        # Create CSV content for download
        csv_content = create_csv_content(flashcards)
        # Return dataframe and CSV file path
        # Write CSV to a temporary file for download
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write(csv_content)
            csv_path = f.name
        return flashcards, csv_path
    except Exception as e:
        return None, f"An error occurred: {str(e)}"

# ---------- Build UI ----------
with gr.Blocks(title="FlashSlide – PDF to Flashcards", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🧠 FlashSlide
        **Convert lecture slides to Anki-ready flashcards in seconds.**
        Upload a PDF (or paste text) and get a curated deck of Q&A pairs. Edit, review, and export as CSV.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            pdf_input = gr.File(label="Upload PDF (slides)", file_types=[".pdf"], file_count="single")
            text_input = gr.Textbox(label="Or paste lecture content here", lines=6, placeholder="Paste text from slides, notes, or textbook chapters...")
            instructions = gr.Textbox(label="Extra instructions (optional)", lines=2, placeholder="e.g., 'Focus on definitions' or 'Make 15 cards'")
            generate_btn = gr.Button("✨ Generate Flashcards", variant="primary")

        with gr.Column(scale=2):
            output_table = gr.Dataframe(
                headers=["Front", "Back"],
                datatype=["str", "str"],
                label="Generated Flashcards (editable)",
                interactive=True,
                wrap=True
            )
            download_btn = gr.DownloadButton("⬇️ Export as CSV", variant="secondary")
            error_box = gr.Markdown(visible=False)  # hidden for now

    # Examples
    gr.Examples(
        examples=[
            [
                None,
                "Photosynthesis is the process by which plants convert light energy into chemical energy. It occurs in chloroplasts. The overall equation is 6CO2 + 6H2O -> C6H12O6 + 6O2. There are two stages: light-dependent reactions (produce ATP and NADPH) and Calvin cycle (fixes CO2 into glucose). Key pigments: chlorophyll a, chlorophyll b, carotenoids.",
                "Generate 5 flashcards covering key terms and the overall equation."
            ],
            [
                None,
                "Mitosis: prophase, metaphase, anaphase, telophase. Cytokinesis follows. In prophase, chromosomes condense. In metaphase, they align at the equator. In anaphase, sister chromatids separate. In telophase, nuclear membranes reform. Cell cycle: G1, S, G2, M.",
                ""
            ]
        ],
        inputs=[pdf_input, text_input, instructions],
        outputs=[output_table, download_btn],
        fn=generate_from_input,
        cache_examples=False
    )

    # Wire up generate button
    def on_generate(pdf, text, instr):
        flashcards, csv_path_or_error = generate_from_input(pdf, text, instr)
        if isinstance(flashcards, list):
            # Success
            return gr.update(value=flashcards, visible=True), gr.update(value=csv_path_or_error, visible=True), gr.update(value="", visible=False)
        else:
            # Error: flashcards is None, csv_path_or_error is error string
            return gr.update(value=[], visible=False), gr.update(value=None, visible=False), gr.update(value=f"❌ {csv_path_or_error}", visible=True)

    generate_btn.click(
        fn=on_generate,
        inputs=[pdf_input, text_input, instructions],
        outputs=[output_table, download_btn, error_box]
    )

    # Download button: we need to pass the file path from the output
    # We'll use the .click event to link to the file; but download_btn expects a string path or bytes.
    # Since we update download_btn's value in the output, it should work.

if __name__ == "__main__":
    demo.launch()
# not sure why
# adjust
# fix later
# works
# not sure why
