import ollama
from pydantic import BaseModel, Field
import json

def search_kb(question:str):
    """
    Load the whole knowledge base from the JSON file.
    (This is a mock function for demonstration purposes, we don't search)
    """
    with open("kb.json", "r") as f:
        return json.load(f)
    
tools = [
    {
        "type": "function",
        "function": {
            "name": "search_kb",
            "description": "Get the answer to the user's question from the knowledge base.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                },
                "required": ["question"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    }
]

system_prompt = "You are a helpful assistant that answers questions from the knowledge base about our e-commerce store."
user_prompt = ""
user_prompt = input("Ask any questions about e-commerce store: ")
if user_prompt =="":
    print("Invalid question.Exiting ...")
    exit()

print("Please wait for response . It may take some time.")
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_prompt},
]


response = ollama.chat(
    model = "qwen2.5",
    messages= messages,
    tools = tools
)

def call_functions(name, arguments):
    if name == "search_kb":
        return search_kb(**arguments)
    

if "tool_calls" in response["message"]:
    for tool_call in response["message"]["tool_calls"]:
        function_name = tool_call["function"]["name"]
        arguments = tool_call["function"]["arguments"]
        if function_name == "search_kb":
            print(f"Calling function '{function_name}' with arguments: {arguments}")
            result = call_functions(function_name,arguments)

            messages.append({
                "role": "tool",
                "name": function_name,
                "content":json.dumps(result),
            })


class KBResponse(BaseModel):
    answer: str = Field(description="The answer to the user's question.")
    source: int = Field(description="The record id of the answer.")


response1 = ollama.chat(
    model = "qwen2.5",
    messages=messages,
    tools = tools,
    format=KBResponse.model_json_schema()
    
)

model_result = json.loads(response1["message"]["content"])

print(f"Model Answer: {model_result["answer"]}")
if model_result["source"] == -1:
    print("This is a general question. No source provided")
else:
    print(f"Resource: {model_result["source"]}")






