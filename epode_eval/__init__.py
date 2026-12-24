"""epode_eval: evaluation of chat and base language models (any Hugging Face model, any OpenAI-compatible server, or an in-process model).

    python -m epode_eval.run --hf PATH_OR_ID --tasks ifeval,gsm8k,math500 --out results/my_model
    python -m epode_eval.run --openai http://127.0.0.1:8000/v1 --model NAME --tasks all --out results/my_model
"""
__version__ = "0.3.0"
