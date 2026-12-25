# TenGear Chat

A website like chatgpt for running the 162M Parameter model locally.

Weights: https://huggingface.co/alexwmson/TenGear-llm. The training run of the model can be found at [ten-gear/llmtraining](https://github.com/ten-gear/llmtraining). The website uses [`TenGear`](https://www.npmjs.com/package/tengear) v0.4.1.

## Run

You need Node 20 and npm. The page uses WebGPU by default but falls back to the TypeScript CPU backend.

```bash
npm install
npm run dev
```

## Model

| | |
| --- | --- |
| Parameters | 162,373,248 |
| Shape | vocab 50,304, width 768, 12 layers, 12 heads, context 1,024 |
| Decode | cached keys and values. Each new token is one forward |
| Sampling | temperature softmax over the last position |
| Tokenizer | GPT-2 byte-pair encoding. Token 50256 is `<\|endoftext\|>` and ends a turn |
| Turns | `role` newline `content`, joined by newlines, matching the Smol-SmolTalk format |
