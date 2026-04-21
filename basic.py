import ollama

response = ollama.chat(
    model='llama3',  # or mistral, gemma, etc.
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Write a limerick about the Python programming language."}
    ]
)

print(response['message']['content'])