import json
import re
from typing import Dict, List
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer

__all__ = [
    "load_mistral_model",
    "refine_concepts_with_mistral",
    "build_mapping",
    "replace_graph_nodes"
]



# ---------------------------
# 0. Load Mistral Model
# ---------------------------
def load_mistral_model():
    # Load model & tokenizer
    model_id = "mistralai/Mistral-7B-Instruct-v0.3"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype="auto",
        device_map="auto",
        pad_token_id=tokenizer.pad_token_id
    )

    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
    return pipe


# ---------------------------
# 1. LLM call:
# ---------------------------
def refine_concepts_with_mistral(pipe, original_nodes: List[str], dialogue_context: str) -> Dict[str, str]:
    """
    call Mistral api to change original concept to precise phrase
    return a dict: {original concept: precise phrase}
    """

    # system_prompt = (
    #     "You are a knowledge graph curator. "
    #     "Rewrite each concept into a precise, self-contained English noun phrase. "
    #     "Better not exceed 3 words. "
    #     "Don't use uppercase letters. "
    #     "Return ONLY a JSON object, with keys as the original concepts and values as the refined noun phrases.\n\n"

    #     "### Examples\n"
    #     "Dialogue context:\n"
    #     "1. I love to play basketball with my friends.\n"
    #     "2. Really? Do you play in a school team?\n\n"
    #     "Original nodes:\n"
    #     "- basketball\n- friends\n- school\n- team\n\n"
    #     "Expected JSON:\n"
    #     "{\n"
    #     "  \"basketball\": \"basketball_game\",\n"
    #     "  \"team\": \"school_team\"\n"
    #     "}\n\n"

    #     "Dialogue context:\n"
    #     "I'm excited for the game this Friday, our soccer team has been training hard.\n\n"
    #     "Original nodes:\n"
    #     "- team\n\n"
    #     "Expected JSON:\n"
    #     "{\n"
    #     "  \"team\": \"soccer_team\"\n"
    #     "}\n\n"

    #     "Dialogue context:\n"
    #     "We're throwing a party for my dad's birthday this Saturday.\n\n"
    #     "Original nodes:\n"
    #     "- party\n\n"
    #     "Expected JSON:\n"
    #     "{\n"
    #     "  \"party\": \"birthday_party\"\n"
    #     "}\n\n"

    #     "### Now do the following:\n"
    # )

    with open("intermedia_data/prompt_examples_block.txt", "r", encoding="utf-8") as f:
        examples_text = f.read().strip()

    system_prompt = (
        "You are a knowledge graph curator.\n"
        "Your task: rewrite each concept into a precise, self-contained English noun phrase.\n"
        "- Default: keep the original word unchanged.\n"
        "- Only add 1-2 context-relevant words if the original word alone is too vague, incomplete, or ambiguous.\n"
        "- Do NOT guess or add information that is not explicitly in the dialogue context.\n"
        "- Avoid uppercase letters.\n"
        "Return ONLY a JSON object, with keys as the original concepts and values as the refined noun phrases.\n\n"
        f"{examples_text}\n"
        "### Now do the following:\n"
    )
    user_prompt = (
        f"Dialogue context:\n{dialogue_context}\n\n"
        f"Original nodes:\n" + "\n".join(f"- {node}" for node in original_nodes)
    )

    full_prompt = f"<s>[INST] {system_prompt}\n\n{user_prompt} [/INST]"

    response = pipe(
        full_prompt,
        max_new_tokens=256,
        do_sample=False,
        temperature=0.0,
        return_full_text=False
    )[0]["generated_text"]

    json_text = re.search(r"\{.*\}", response, re.DOTALL)
    if json_text:
        refined_mapping = json.loads(json_text.group())
    else:
        raise ValueError(f"LLM response not in JSON format: {response}")

    return refined_mapping


# ---------------------------
# 2. generate mapping + central words
# ---------------------------
# def build_mapping(refined_mapping: Dict[str, str]) -> (Dict[str, str], List[str]):
def build_mapping(refined_mapping: Dict[str, str]):
    mapping = {k: refined_mapping[k].replace(" ", "_") for k in refined_mapping}
    central_words = list(mapping.values())
    return mapping, central_words


# ---------------------------
# 3. replace central graph
# ---------------------------
def replace_graph_nodes(central_graph: List[str], mapping: Dict[str, str]) -> List[str]:
    replaced_graph = []
    for triple in central_graph:
        replaced = triple
        for old, new in mapping.items():
            replaced = re.sub(rf"\b{old}\b", new, replaced)
        replaced_graph.append(replaced)
    return replaced_graph


# ---------------------------
# 4. demo
# ---------------------------
if __name__ == "__main__":
    pipe = load_mistral_model()

    dialogue_context = (
        "1. I just got elected to be the President of the club.\n"
        "2. Wow, that's amazing. What is your role?\n"
        "3. I provide financial support to the members."
    )
    original_nodes = ["president", "club", "support", "member", "role"]

    refined_mapping = refine_concepts_with_mistral(pipe, original_nodes, dialogue_context)
    print("Raw LLM refined mapping:", refined_mapping)

    mapping, central_words = build_mapping(refined_mapping)
    print("Mapping:", mapping)
    print("Central Words:", central_words)

    central_graph = [
        "govern_nation ─[/r/CapableOf]→ president",
        "club_member ─[/r/RelatedTo]→ club",
        "club_member ─[/r/RelatedTo]→ group",
        "club_member ─[/r/RelatedTo]→ person",
        "govern_country ─[/r/CapableOf]→ president",
        "student_club ─[/r/RelatedTo]→ weapon",
        "leader ─[/r/RelatedTo]→ president",
        "column ─[/r/RelatedTo]→ support",
        "character ─[/r/RelatedTo]→ person",
        "beating ─[/r/UsedFor]→ club",
        "financial_support ─[/r/RelatedTo]→ column",
        "financial_support ─[/r/RelatedTo]→ help",
        "leadership_role ─[/r/RelatedTo]→ character",
        "play_golf ─[/r/UsedFor]→ club"
    ]

    replaced_graph = replace_graph_nodes(central_graph, mapping)
    print("\nReplaced Central Graph:")
    for triple in replaced_graph:
        print(triple)
