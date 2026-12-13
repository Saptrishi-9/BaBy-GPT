"""Chat UI for the GPT-2 small model instruction-fine-tuned from scratch.

Run locally with:   streamlit run app.py
"""

import os

import streamlit as st
import torch

from model import EOS_ID, GPT_CONFIG_124M, build_prompt, clean_response, generate_stream, load_model, tokenizer

CHECKPOINT = os.environ.get("CHECKPOINT_PATH", "gpt2-small-instruction-sft.pth")

st.set_page_config(page_title="GPT-2 from Scratch: Instruction Chat", page_icon="🤖")


@st.cache_resource(show_spinner="Loading the fine-tuned model...")
def get_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return load_model(CHECKPOINT, device), device


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Generation settings")
    temperature = st.slider("Temperature", 0.0, 1.5, 0.0, 0.05,
                            help="0 = greedy (most reliable). 0.7-1.0 gives more variety.")
    use_top_k = st.checkbox("Use top-k sampling", value=False)
    top_k = st.slider("Top-k", 1, 100, 40, disabled=not use_top_k)
    max_new_tokens = st.slider("Max new tokens", 16, 512, 256, 16)

    st.divider()
    input_text = st.text_area("Optional input",
                              help="Extra text the instruction works on, e.g. a sentence to rewrite. "
                                   "Goes into the '### Input:' section of the prompt.")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("GPT-2 small (124M) built from scratch and fine-tuned on 1,100 instruction examples. "
               "Good at short tasks; weak on facts and maths. Each message is a separate, single-turn "
               "instruction: the model does not see the chat history.")

st.title("🤖 GPT-2 from Scratch")
st.caption("Type an instruction. Put the text it should work on in **Optional input** in the sidebar.")

if not os.path.exists(CHECKPOINT):
    st.error(f"Checkpoint not found: `{CHECKPOINT}`. Put `gpt2-small-instruction-sft.pth` next to "
             f"`app.py`, or set the `CHECKPOINT_PATH` environment variable.")
    st.stop()

model, device = get_model()
st.sidebar.caption(f"Running on **{device.upper()}**")

# ---------------------------------------------------------------- chat
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if instruction := st.chat_input("e.g. Rewrite the sentence using a simile."):
    shown = instruction if not input_text.strip() else f"{instruction}\n\n> **Input:** {input_text.strip()}"
    st.session_state.messages.append({"role": "user", "content": shown})
    with st.chat_message("user"):
        st.markdown(shown)

    prompt = build_prompt(instruction.strip(), input_text.strip())
    token_ids = torch.tensor([tokenizer.encode(prompt, allowed_special={"<|endoftext|>"})], device=device)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        new_ids = []
        for i, tok in enumerate(generate_stream(model, token_ids, max_new_tokens,
                                                GPT_CONFIG_124M["context_length"],
                                                temp_val=temperature,
                                                top_k=top_k if use_top_k else None,
                                                eos_id=EOS_ID)):
            new_ids.append(tok)
            text = tokenizer.decode(new_ids)
            if "###" in text.replace("### Response:", ""):   # model started a new section: stop
                break
            if i % 4 == 0:
                placeholder.markdown(clean_response(text) + " ▌")
        answer = clean_response(tokenizer.decode(new_ids)) or "_(empty response)_"
        placeholder.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
