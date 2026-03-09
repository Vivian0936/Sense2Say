from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"

__all__ = ["load_mistral_model"]


def load_mistral_model(use_cache: bool = True, **pipeline_kwargs):
    """
    Load Mistral-7B-Instruct-v0.3 and return a text-generation pipeline.

    Extra keyword arguments (e.g. temperature, max_new_tokens, do_sample)
    are forwarded to the HuggingFace pipeline constructor, so each step can
    bake in its own sampling settings without redefining this boilerplate.

    Examples
    --------
    # Step 2/4 style — pass sampling params at call time:
    pipe = load_mistral_model()
    out = pipe(prompt, max_new_tokens=256, do_sample=False, temperature=0.0)

    # Step 5 style — bake params into the pipeline:
    pipe = load_mistral_model(max_new_tokens=256, temperature=0.3, use_cache=False)
    out = pipe(prompt, truncation=True, return_full_text=False)
    """
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype="auto",
        device_map="auto",
        pad_token_id=tokenizer.pad_token_id,
    )
    model.config.use_cache = use_cache

    return pipeline("text-generation", model=model, tokenizer=tokenizer, **pipeline_kwargs)
