# LLM from Scratch: GPT-2 Instruction Chat

A GPT-2 style language model built from scratch in PyTorch, following Sebastian Raschka's
*Build a Large Language Model (From Scratch)*. The model was first pretrained on Tiny Shakespeare,
then loaded with OpenAI's GPT-2 small weights and instruction fine-tuned. A Streamlit app wraps it
in a chat window.

## What's inside

| Chapter | What was built |
|---|---|
| 2. Text data | Regex tokenizer, then GPT-2 BPE (`tiktoken`), sliding-window dataset and dataloader, token and positional embeddings |
| 3. Attention | Self-attention, causal masking, dropout, multi-head attention |
| 4. GPT model | LayerNorm, GELU, feed-forward, transformer block with shortcut connections, the full `GPTModel` (124M parameters with weight tying) |
| 5. Pretraining | Training loop, loss and perplexity, temperature and top-k sampling. Trained from scratch on Tiny Shakespeare (best val loss 4.51 at epoch 5), then loaded the OpenAI GPT-2 small weights into the same architecture |
| 7. Instruction fine-tuning | Alpaca-style prompts, a custom collate function with padding masked to `-100`, and 2 epochs of fine-tuning GPT-2 small on 1,100 instruction examples |

## Project files

| File | Description |
|---|---|
| `f1.ipynb` | The notebook containing all the chapter work |
| `model.py` | Model architecture and generation helpers used by the app |
| `app.py` | Streamlit chat interface |
| `input.txt` | Tiny Shakespeare corpus |
| `instruction-data.json` | The 1,100 instruction examples |
| `loss_curve.png`, `instruction_loss_curve.png` | Training curves |

![Instruction fine-tuning loss](instruction_loss_curve.png)

## Running the chat app

1. Clone the repository and create a virtual environment:
   ```bash
   git clone <repo-url>
   cd <repo-folder>
   python -m venv venv
   venv\Scripts\activate          # Windows
   # source venv/bin/activate     # macOS / Linux
   ```
2. Install the dependencies. If you have an NVIDIA GPU, install the CUDA build of PyTorch first
   (see [pytorch.org](https://pytorch.org/get-started/locally/)):
   ```bash
   pip install -r requirements.txt
   ```
3. Get the fine-tuned weights. The checkpoint `gpt2-small-instruction-sft.pth` (~700 MB) is too large
   for GitHub and is not in this repository. You can recreate it by running the chapter 7 cells in
   `f1.ipynb` and saving the result with
   `torch.save(model.state_dict(), "gpt2-small-instruction-sft.pth")`. Put the file next to `app.py`,
   or point the `CHECKPOINT_PATH` environment variable at it.
4. Start the app:
   ```bash
   streamlit run app.py
   ```

Type an instruction in the chat box. If the instruction needs text to work on, such as a sentence
to rewrite, put that text in the **Optional input** box in the sidebar. The sidebar also has
controls for temperature, top-k and the maximum number of new tokens. Temperature 0 (greedy
decoding) gives the most reliable answers.

## Example outputs

| Instruction | Input | Response |
|---|---|---|
| What is the opposite of 'hot'? | | The opposite of 'hot' is 'cold'. |
| Rewrite the sentence using a simile. | The car is very fast. | The car is as fast as a snail. |

## Limitations

This is a 124M-parameter model fine-tuned on about 1,000 examples. It handles short tasks such as
synonyms, antonyms and simple rewrites, but it often gets facts, maths and longer answers wrong.
Each message is a separate single-turn instruction, so the model does not remember earlier
messages in the chat.

## Acknowledgements

- Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024
- OpenAI for the GPT-2 weights; the instruction dataset is from the book
