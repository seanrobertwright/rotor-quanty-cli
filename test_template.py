from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-e4b-it")

messages = [
    {"role": "user", "content": "Search for dog"},
    {"role": "assistant", "content": "<tool_call> {\"name\": \"web\"} </tool_call>"},
    {"role": "tool", "content": "Dogs are cool"}
]
try:
    print(tokenizer.apply_chat_template(messages, tokenize=False))
except Exception as e:
    print("Error:", e)
