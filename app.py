# -*- coding: utf-8 -*-
"""
Created on Wed Mar 11 20:17:48 2026

@author: Hp
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Load model and tokenizer
model_name = "microsoft/DialoGPT-medium"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Set pad_token to eos_token (required for DialoGPT)
tokenizer.pad_token = tokenizer.eos_token

# Chat history (to maintain context)
chat_history_ids = None

print("Chatbot ready! Type 'quit' to exit.")
while True:
    # Get user input
    user_input = input("You: ")
    if user_input.lower() == 'quit':
        break

    # Encode user input + eos_token, and create attention mask (all ones because no padding)
    new_input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors='pt')
    attention_mask = torch.ones_like(new_input_ids)

    # Append to chat history if exists
    if chat_history_ids is not None:
        bot_input_ids = torch.cat([chat_history_ids, new_input_ids], dim=-1)
        # Also concatenate attention masks
        bot_attention_mask = torch.cat([torch.ones_like(chat_history_ids), attention_mask], dim=-1)
    else:
        bot_input_ids = new_input_ids
        bot_attention_mask = attention_mask

    # Generate response (now with attention mask to avoid warning)
    chat_history_ids = model.generate(
        bot_input_ids,
        attention_mask=bot_attention_mask,
        max_length=1000,
        pad_token_id=tokenizer.eos_token_id,
        no_repeat_ngram_size=3,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=0.8
    )

    # Decode and print response (only the newly generated part)
    response = tokenizer.decode(chat_history_ids[:, bot_input_ids.shape[-1]:][0], skip_special_tokens=True)
    print(f"Bot: {response}") 
    
    import logging
    logging.getLogger("transformers").setLevel(logging.ERROR)