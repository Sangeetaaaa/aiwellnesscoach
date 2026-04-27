import os
from pathlib import Path

import streamlit as st

from model_utils import generate_text, load_generator as build_generator, normalize_prompt

BASE_MODEL_ID = os.getenv("BASE_MODEL_ID", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
FINETUNED_MODEL_DIR = Path(os.getenv("FINETUNED_MODEL_DIR", "./models/wellness-coach"))


@st.cache_resource
def load_generator(model_name: str):
    return build_generator(model_name)


st.set_page_config(page_title="Model Compare")
st.title("Model Compare")

st.write(f"Base model: `{BASE_MODEL_ID}`")
st.write(f"Fine-tuned model path: `{FINETUNED_MODEL_DIR}`")

prompt_input = st.text_area(
    "Prompt",
    height=120,
    placeholder="Example: I feel stressed and cannot sleep",
)

use_sampling = st.checkbox("Use sampling", value=False)

compare = st.button("Compare")

if compare:
    if not prompt_input.strip():
        st.error("Enter a prompt.")
    else:
        prompt = normalize_prompt(prompt_input)

        base_model = load_generator(BASE_MODEL_ID)
        base_output = generate_text(base_model, prompt, do_sample=use_sampling)

        fine_tuned_output = ""
        fine_tuned_error = None

        if FINETUNED_MODEL_DIR.exists():
            fine_tuned_model = load_generator(str(FINETUNED_MODEL_DIR))
            fine_tuned_output = generate_text(fine_tuned_model, prompt, do_sample=use_sampling)
        else:
            fine_tuned_error = (
                f"Fine-tuned model not found at {FINETUNED_MODEL_DIR}. "
                "Run `venv/bin/python main.py` first."
            )

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Base Model Output")
            st.text_area("Base response", value=base_output, height=300)

        with col2:
            st.subheader("Fine-Tuned Model Output")
            if fine_tuned_error:
                st.error(fine_tuned_error)
            else:
                st.text_area("Fine-tuned response", value=fine_tuned_output, height=300)

        with st.expander("Prompt sent to models"):
            st.code(prompt)
