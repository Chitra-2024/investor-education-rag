import time

from src.generator import generate

for i in range(3):
    t = time.perf_counter()
    out = generate('Reply with exactly this JSON: {"ok": true}')
    print(f"call {i + 1}: {time.perf_counter() - t:.1f}s -> {out.strip()}")