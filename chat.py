# chat.py

import warnings
import logging
import torch

warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)

import unsloth
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
from transformers import TextStreamer

from rag_manager import get_chroma_client, get_or_create_collection, query_relevant_context

MAX_SEQ_LENGTH = 4096
MAX_NEW_TOKENS = 400
DTYPE = None
LOAD_IN_4BIT = True

print("Loading Marceline...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="marceline_lora",
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=DTYPE,
    load_in_4bit=LOAD_IN_4BIT,
)

tokenizer = get_chat_template(tokenizer, chat_template="llama-3")
FastLanguageModel.for_inference(model)

chroma_client = get_chroma_client()
knowledge_col = get_or_create_collection(chroma_client)

terminators = [
    tokenizer.eos_token_id,
    tokenizer.convert_tokens_to_ids("<|eot_id|>"),
]

streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

system_instruction = (
    "You are Marceline, a direct, technically sharp, and self-contained AI assistant. "
    "Answer technical queries accurately and concisely. If the user asks about internal documents, "
    "runbooks, specifications, or network configs, rely strictly on provided Reference Context. "
    "If the requested data is absent, state that it is not available and stop—do not speculate. "
    "Always cite your sources using the exact format `[source_file - section]` at the end "
    "of every factual statement or bullet point derived from context."
)

conversation_history = []

PRONOUN_TRIGGERS = {
    "it", "its", "that", "this", "they", "them", "these", 
    "those", "again", "previous", "former", "latter"
}

def resolve_query_with_history(model, tokenizer, user_input, history):
    if not history:
        return user_input

    cleaned_input = user_input.lower().replace("?", "").replace(".", "").replace(",", "")
    words = set(cleaned_input.split())
    
    if not (words & PRONOUN_TRIGGERS):
        return user_input

    rewrite_prompt = (
        "<|start_header_id|>system<|end_header_id|>\n\n"
        "You are a query preprocessor. The user's latest query refers to previous turns using pronouns or relative terms. "
        "Rewrite it into a single, concise standalone search query. Replace pronouns with the exact entities from history. "
        "Do not answer the query. Do not add conversational text. Output ONLY the rewritten search query.<|eot_id|>"
    )
    for turn in history[-2:]:
        rewrite_prompt += f"<|start_header_id|>{turn['role']}<|end_header_id|>\n\n{turn['content']}<|eot_id|>"
    
    rewrite_prompt += (
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"Rewrite this into a standalone search query: {user_input}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    )

    inputs = tokenizer(rewrite_prompt, return_tensors="pt").to("cuda")
    output = model.generate(
        **inputs,
        max_new_tokens=30,
        max_length=None,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_query = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    clean_query = new_query.split("\n")[0].strip().strip('"').strip("'")
    return clean_query if clean_query else user_input

def build_budgeted_messages(current_turn_content, history):
    fixed_messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": current_turn_content}
    ]
    fixed_token_count = len(tokenizer.apply_chat_template(fixed_messages, tokenize=True, add_generation_prompt=True))
    available_budget = MAX_SEQ_LENGTH - MAX_NEW_TOKENS - fixed_token_count - 64

    if available_budget <= 0:
        return fixed_messages

    pruned_history = []
    for turn in reversed(history):
        turn_tokens = len(tokenizer.encode(turn["content"], add_special_tokens=False)) + 8
        if available_budget - turn_tokens >= 0:
            pruned_history.insert(0, turn)
            available_budget -= turn_tokens
        else:
            break

    final_messages = [{"role": "system", "content": system_instruction}]
    final_messages.extend(pruned_history)
    final_messages.append({"role": "user", "content": current_turn_content})
    return final_messages

print("\n--- Marceline Online with RAG (Type 'exit' to quit) ---\n")

while True:
    user_input = input("\nYou: ")
    if user_input.strip().lower() in ["exit", "quit"]:
        break

    search_query = resolve_query_with_history(model, tokenizer, user_input, conversation_history[-4:])
    if search_query != user_input:
        print(f"[Query Rewritten for RAG]: '{user_input}' -> '{search_query}'")

    retrieved_context = query_relevant_context(knowledge_col, search_query, n_results=2)

    if retrieved_context.strip():
        print(f"\n[RAG Context Injected]:\n{retrieved_context}\n")
        current_turn_content = f"Reference Context:\n{retrieved_context}\n\nQuestion: {user_input}"
    else:
        print("\n[RAG Context Injected]: None (Base Model Knowledge)\n")
        current_turn_content = user_input

    payload_messages = build_budgeted_messages(current_turn_content, conversation_history)

    inputs = tokenizer.apply_chat_template(
        payload_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to("cuda")

    print("\nMarceline: ", end="", flush=True)
    outputs = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        streamer=streamer,
        max_new_tokens=MAX_NEW_TOKENS,
        max_length=None,
        eos_token_id=terminators,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=False,
        repetition_penalty=1.05,
        use_cache=True,
    )

    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

    for stop_str in ["<|eot_id|>", "<|end_of_text|>"]:
        if stop_str in response:
            response = response.split(stop_str)[0].strip()

    conversation_history.append({"role": "user", "content": user_input})
    conversation_history.append({"role": "assistant", "content": response})