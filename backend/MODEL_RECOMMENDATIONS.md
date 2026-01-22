# Open-Source LLM Model Recommendations

This project supports free, open-source LLMs from Hugging Face. No API keys required!

## Recommended Models

### For CPU (Slower but works on any machine)
- **`google/flan-t5-base`** (250M params) - Fastest, good for testing
- **`google/flan-t5-large`** (780M params) - Good balance, default choice
- **`google/flan-t5-xl`** (3B params) - Better quality, needs more RAM

### For GPU (Much faster)
- **`google/flan-t5-xl`** (3B params) - Best quality/speed balance
- **`google/flan-t5-xxl`** (11B params) - Highest quality, needs 24GB+ VRAM
- **`mosaicml/mpt-7b-instruct`** - Alternative instruction-tuned model

## Why FLAN-T5?

- **Instruction-tuned**: Designed for following complex instructions
- **Structured outputs**: Good at generating JSON and structured responses
- **Free**: No API costs, runs locally
- **Well-supported**: Works well with LangChain

## Model Size vs Performance

| Model | Size | RAM Needed | Speed (CPU) | Speed (GPU) | Quality |
|-------|------|------------|-------------|-------------|---------|
| flan-t5-base | 250M | 2GB | Fast | Very Fast | Good |
| flan-t5-large | 780M | 4GB | Medium | Fast | Better |
| flan-t5-xl | 3B | 8GB | Slow | Medium | Best |
| flan-t5-xxl | 11B | 24GB | Very Slow | Fast | Excellent |

## Configuration

In your `.env` file:

```env
LLM_PROVIDER=huggingface
LLM_MODEL=google/flan-t5-large
LLM_DEVICE=auto  # Uses GPU if available, otherwise CPU
LLM_MAX_LENGTH=512
```

## First Run

The first time you run the application, the model will be downloaded from Hugging Face (can be 1-3GB depending on model). This is a one-time download.

## Troubleshooting

**Out of Memory?**
- Use a smaller model: `google/flan-t5-base`
- Set `LLM_DEVICE=cpu` to avoid GPU memory issues
- Reduce `LLM_MAX_LENGTH` (e.g., 256 instead of 512)

**Model not found?**
- Check the model ID on Hugging Face: https://huggingface.co/models
- Make sure you have internet connection for first download

**Too slow?**
- Use GPU if available: `LLM_DEVICE=cuda`
- Use a smaller model
- Reduce `LLM_MAX_LENGTH`
