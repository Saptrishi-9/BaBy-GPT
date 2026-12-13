"""GPT-2 architecture built from scratch (chapters 3-4) plus the helpers used for
instruction fine-tuning (chapter 7).

Layer and attribute names match the saved checkpoints, so
`model.load_state_dict(torch.load("gpt2-small-instruction-sft.pth"))` works.
"""

import torch
import torch.nn as nn
import tiktoken

GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": True,
}

EOS_ID = 50256  # <|endoftext|>


class MultiheadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout_rate, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout_rate)
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        queries = self.W_query(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        keys = self.W_key(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = self.W_value(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        scores = queries @ keys.transpose(2, 3)
        scores.masked_fill_(self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)
        weights = self.dropout(torch.softmax(scores / keys.shape[-1] ** 0.5, dim=-1))
        context = (weights @ values).transpose(1, 2).contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context)


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.scale * (x - mean) / (var + self.eps) ** 0.5 + self.shift


class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(((2 / torch.pi) ** 0.5) * (x + 0.044715 * (x ** 3))))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mha = MultiheadAttention(cfg["emb_dim"], cfg["emb_dim"], cfg["context_length"],
                                      cfg["drop_rate"], cfg["n_heads"], cfg["qkv_bias"])
        self.feed_forward = FeedForward(cfg)
        self.layer_norm1 = LayerNorm(cfg["emb_dim"])
        self.layer_norm2 = LayerNorm(cfg["emb_dim"])
        self.dropout = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        shortcut = x
        x = self.dropout(self.mha(self.layer_norm1(x))) + shortcut
        shortcut = x
        x = self.dropout(self.feed_forward(self.layer_norm2(x))) + shortcut
        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        x = self.tok_emb(in_idx) + self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = self.drop_emb(x)
        x = self.final_norm(self.trf_blocks(x))
        return self.out_head(x)


# ---------------------------------------------------------------- helpers

tokenizer = tiktoken.get_encoding("gpt2")


def format_input(entry):
    """Alpaca-style prompt, exactly as used during fine-tuning."""
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text


def build_prompt(instruction, input_text=""):
    """Full prompt the model sees, ending where the response should start."""
    return format_input({"instruction": instruction, "input": input_text}) + "\n\n### Response:\n"


def generate_stream(model, token_ids, max_tokens, context_size, temp_val=0.0, top_k=None, eos_id=EOS_ID):
    """Same sampling logic as `generate` from chapter 5, but yields each new
    token id as soon as it is produced (batch size 1)."""
    for _ in range(max_tokens):
        input_tokens = token_ids[:, -context_size:]
        with torch.no_grad():
            logits = model(input_tokens)
        logits_new = logits[:, -1]
        if top_k is not None:
            values, _ = torch.topk(logits_new, top_k)
            threshold = values[:, -1:]
            logits_new = torch.where(logits_new < threshold, -torch.inf, logits_new)
        if temp_val > 0:
            probas = torch.softmax(logits_new / temp_val, dim=-1)
            next_token = torch.multinomial(probas, num_samples=1)
        else:
            next_token = torch.argmax(logits_new, dim=-1, keepdim=True)
        if eos_id is not None and next_token.item() == eos_id:
            break
        token_ids = torch.cat((token_ids, next_token), dim=1)
        yield next_token.item()


def clean_response(text):
    """Keep only the answer: drop a repeated '### Response:' header and cut at
    any later '###' section the model starts on its own."""
    text = text.replace("### Response:", "")
    return text.split("###")[0].strip()


def load_model(checkpoint_path, device):
    model = GPTModel(GPT_CONFIG_124M)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model
