import os
import time
import torch
from tokenizer import CharTokenizer
from model import MiniGPT
from utils import set_seed, get_batch, estimate_loss

def main():
    set_seed(1337)

    data_path = os.path.join("data", "input_tiny.txt")  # Tiny file for super fast practice
    block_size = 64  # Much smaller for speed
    batch_size = 32  # Smaller batch
    max_iters = 500  # Very few iterations for quick test
    eval_interval = 100
    lr = 3e-4
    weight_decay = 0.1
    dropout = 0.1

    n_layer = 2  # Tiny model
    n_head = 2   # Tiny model
    n_embd = 128  # Tiny model - super fast on CPU

    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(data_path, "r", encoding="utf-8") as f:
        text = f.read()

    tok = CharTokenizer.build(text)
    ids = torch.tensor(tok.encode(text), dtype=torch.long)

    n = int(0.9 * len(ids))
    train_data = ids[:n]
    val_data = ids[n:]

    model = MiniGPT(
        vocab_size=tok.vocab_size,
        block_size=block_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    print(f"Starting training on {device}...")
    print(f"Total iterations: {max_iters}")
    print("-" * 80)
    
    start_time = time.time()
    print_interval = 50  # Print progress every 50 iterations
    last_print_time = start_time
    
    for it in range(1, max_iters + 1):
        xb, yb = get_batch(train_data, block_size, batch_size, device)
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Print progress more frequently
        if it % print_interval == 0 or it == 1 or it <= 10:
            current_time = time.time()
            elapsed_time = current_time - start_time
            progress = (it / max_iters) * 100
            
            # Calculate iterations per second (more accurate after a few iterations)
            if it > 1:
                recent_time = current_time - last_print_time
                it_per_sec = print_interval / recent_time if recent_time > 0 else 0
            else:
                it_per_sec = it / elapsed_time if elapsed_time > 0 else 0
            
            remaining_iters = max_iters - it
            # Only show ETA after we have enough data (after 100 iterations)
            if it > 100 and it_per_sec > 0:
                eta_seconds = remaining_iters / it_per_sec
                eta_minutes = eta_seconds / 60
                eta_str = f"ETA: {eta_minutes:.1f}m"
            else:
                eta_str = "ETA: calculating..."
            
            # Simple progress bar
            bar_length = 40
            filled = int(bar_length * it / max_iters)
            bar = "█" * filled + "░" * (bar_length - filled)
            
            print(f"[{it:5d}/{max_iters}] [{bar}] {progress:5.1f}% | "
                  f"Loss: {loss.item():.4f} | "
                  f"Speed: {it_per_sec:.1f} it/s | "
                  f"Time: {elapsed_time/60:.1f}m | "
                  f"{eta_str}", end="\r")
            
            last_print_time = current_time

        # Detailed evaluation every eval_interval
        if it % eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data, block_size, batch_size, device)
            elapsed_time = time.time() - start_time
            progress = (it / max_iters) * 100
            print(f"\niter {it:5d}/{max_iters} ({progress:5.1f}%): "
                  f"train loss {losses['train']:.4f}, val loss {losses['val']:.4f} | "
                  f"Time: {elapsed_time/60:.1f}m")
    
    print("\n" + "-" * 80)

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "stoi": tok.stoi,
            "itos": tok.itos,
            "config": {
                "block_size": block_size,
                "n_layer": n_layer,
                "n_head": n_head,
                "n_embd": n_embd,
                "dropout": dropout,
            },
        },
        os.path.join("checkpoints", "mini_gpt.pt"),
    )
    print("Saved to checkpoints/mini_gpt.pt")

if __name__ == "__main__":
    main()
