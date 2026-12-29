"""Check that PyTorch sees the GPU and time one seed-model training step.

  uv run python scripts/check_gpu.py
"""

import time

import torch


def main():
  print(f"torch {torch.__version__}, cuda: {torch.cuda.is_available()}", end="")
  if not torch.cuda.is_available():
    print("  -> install CUDA wheels with `uv sync` (pytorch-cu128 index)")
    return
  print(f", {torch.cuda.get_device_name(0)}, "
        f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
  dev = torch.device("cuda")
  lstm = torch.nn.LSTM(7, 256, batch_first=True).to(dev)
  head = torch.nn.Linear(256, 48).to(dev)
  opt = torch.optim.Adam(list(lstm.parameters()) + list(head.parameters()))
  x = torch.randn(256, 240, 7, device=dev)
  y = torch.randn(256, 48, device=dev)
  for i in range(25):
    if i == 5:
      torch.cuda.synchronize()
      t0 = time.time()
    opt.zero_grad()
    _, (h, _) = lstm(x)
    loss = torch.mean((head(h[-1]) - y) ** 2)
    loss.backward()
    opt.step()
  torch.cuda.synchronize()
  dt = (time.time() - t0) / 20
  print(f"seed LSTM(256) train step, batch 256 x 240 h: {dt * 1000:.1f} ms "
        f"(~{dt * 46_700 / 256:.0f} s/epoch at stride 3, ~{dt * 140_000 / 256:.0f} s at stride 1)")


if __name__ == "__main__":
  main()
