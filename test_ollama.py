import ollama


response = ollama.chat(
    model="llama3.2:3b",
    messages=[
        {
            "role": "user",
            "content": "Explain what a Data Analyst does."
        }
    ]
)


print(response["message"]["content"])