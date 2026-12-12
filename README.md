# Lobotomy-pt

A browser chat for the 162M TenGear GPT-2. The page downloads the published weights, runs the model with TenGear, and writes the reply one token at a time.

Weights: https://huggingface.co/alexwmson/TenGear-llm. The training run is [ten-gear/llmtraining](https://github.com/ten-gear/llmtraining). The runtime is [`tengear`](https://www.npmjs.com/package/tengear) ^0.3.0.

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
