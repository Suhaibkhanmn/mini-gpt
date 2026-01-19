import torch
from model import MiniGPT
from tokenizer import CharTokenizer

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load("checkpoints/mini_gpt.pt", map_location=device)

    stoi = ckpt["stoi"]
    itos = ckpt["itos"]
    config = ckpt["config"]

    tok = CharTokenizer(stoi=stoi, itos=itos)

    model = MiniGPT(vocab_size=len(stoi), **config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    prompt = "who is alice?"
    idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)

    out = model.generate(idx, max_new_tokens=400, temperature=0.9, top_k=50)
    print(tok.decode(out[0].tolist()))

if __name__ == "__main__":
    main()
