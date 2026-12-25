from time import perf_counter
import torch
from budget import estimate
from .common import CONFIG, REPORT, atomic, config, read, source
from .stack import build


def check(name):
    start = perf_counter()
    torch.manual_seed(17)
    pattern = config().patterns[name]
    result = dict(model=name, source=source(name), pattern=pattern)
    for device in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []):
        model = build(name).to(device)
        count = sum(p.numel() for p in model.parameters())
        assert len({id(b.mixer) for b in model.blocks}) == 12
        ids = torch.randint(0, 815, (2, 129), device=device)
        model(ids[:, :41], usable=815).square().mean().backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        ).item()
        assert norm > 0 and all(
            p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
        )
        atol, rtol = (1e-5, 1e-4) if device == "cpu" else (2e-4, 1e-3)
        with torch.inference_mode():
            model.eval()
            full = model(ids)
            cache = model.cache(2, 129)
            errors = []

            def compare(z, w):
                errors.append((z - w).abs().max().item())
                torch.testing.assert_close(z, w, atol=atol, rtol=rtol)

            for end in (1, 3, 4, 31, 32, 33, 65, 127, 128, 129):
                z, _ = model.prefill(ids[:, cache.pos : end], cache)
                compare(z, full[:, end - 1])
            cache.reset()
            compare(model.prefill(ids.flip(0)[:, :3], cache)[0], full.flip(0)[:, 2])
            compare(model(ids[:1, :33]), full[:1, :33])
            live = {}
            cache = model.cache(1, 2048)
            for n in [1, 3, 4, 31, 32, 33, 128, 512, 2048]:
                expected, size = estimate(read(CONFIG), pattern, n)
                parts = cache.contributions(n)
                assert expected == count and sum(parts.values()) == size
                live[str(n)] = parts
            result[device] = dict(
                params=count,
                grad_norm=norm,
                bytes=live,
                max_error=max(errors),
                atol=atol,
                rtol=rtol,
            )
    result["elapsed_s"] = perf_counter() - start
    atomic(REPORT / f"check-{name}.json", result)
    print(result)
