#!/usr/bin/env python3
"""Prefill / decode throughput probe for an OpenAI-compatible SGLang server.

Per run: streams one chat completion with a unique (cache-busting) prompt of ~N tokens.
  prefill tok/s = prompt_tokens / TTFT   (TTFT = time to first streamed token;
                                          includes queueing + one decode step)
  decode  tok/s = (completion_tokens - 1) / (t_last - t_first)
Token counts come from the server's `usage`, not estimates.

  ./bench.py --host sparky.lan --sizes 10000 50000 100000 --runs 2
"""
import argparse, json, random, statistics, time, urllib.request

WORDS = ("lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor "
         "incididunt ut labore et dolore magna aliqua enim ad minim veniam quis nostrud "
         "exercitation ullamco laboris nisi aliquip ex ea commodo consequat duis aute irure "
         "reprehenderit voluptate velit esse cillum fugiat nulla pariatur").split()


def make_prompt(approx_tokens, seed):
    rnd = random.Random(seed)
    # ~1.3 tokens per random lowercase word; calibrated afterwards from usage
    n_words = int(approx_tokens / 1.3)
    body = " ".join(rnd.choice(WORDS) + str(rnd.randint(0, 999)) if i % 7 == 0 else rnd.choice(WORDS)
                    for i in range(n_words))
    return (f"[run {seed}] Below is a long block of filler text. Ignore its content.\n\n{body}\n\n"
            "Task: write a 300-word essay about the history of the bicycle.")


def run(base, model, prompt, max_tokens, thinking):
    body = {"model": model, "stream": True, "max_tokens": max_tokens, "temperature": 0.7,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": thinking},
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter(); t_first = t_last = None; usage = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if d.get("content") or d.get("reasoning_content"):
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
    if not usage or t_first is None:
        raise RuntimeError("no usage/tokens in stream")
    p, c = usage["prompt_tokens"], usage["completion_tokens"]
    ttft = t_first - t0
    dec = (c - 1) / (t_last - t_first) if c > 1 and t_last > t_first else float("nan")
    return p, c, ttft, p / ttft, dec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="sparky.lan"); ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default=None)
    ap.add_argument("--sizes", type=int, nargs="+", default=[10000, 50000, 100000])
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--thinking", action="store_true", help="leave thinking on (default: off)")
    a = ap.parse_args()
    base = f"http://{a.host}:{a.port}"
    model = a.model or json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"]
    print(f"server {base}  model {model}\n")
    print(f"{'target':>8} {'run':>3} {'prompt':>8} {'compl':>6} {'TTFT s':>8} {'prefill t/s':>12} {'decode t/s':>11}")

    # warm-up (short) so first-request compile/graph effects don't pollute run 1
    run(base, model, make_prompt(500, 0), 32, a.thinking)
    seed = 1000
    for size in a.sizes:
        res = []
        for i in range(a.runs):
            seed += 1
            # calibrate on first run: scale prompt so usage.prompt_tokens ~= size
            scale = res[0][0] / size if res else None
            approx = int(size / scale) if scale else size
            r = run(base, model, make_prompt(approx, seed), a.max_tokens, a.thinking)
            res.append(r)
            print(f"{size:>8} {i+1:>3} {r[0]:>8} {r[1]:>6} {r[2]:>8.1f} {r[3]:>12.0f} {r[4]:>11.1f}", flush=True)
        print(f"{'':>8} {'avg':>3} {statistics.mean(x[0] for x in res):>8.0f} {statistics.mean(x[1] for x in res):>6.0f} "
              f"{statistics.mean(x[2] for x in res):>8.1f} {statistics.mean(x[3] for x in res):>12.0f} "
              f"{statistics.mean(x[4] for x in res):>11.1f}\n", flush=True)


if __name__ == "__main__":
    main()
