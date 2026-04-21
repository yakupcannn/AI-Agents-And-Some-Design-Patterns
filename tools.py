import ollama
from pydantic import BaseModel, Field
import json
import requests 


def get_weather(latitude: str, longitude: str) -> json:
    # This is a placeholder function. In a real implementation, you would call a weather API.
    response = requests.get(
        f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}&current=temperature_2m,wind_speed_10m&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m"
    )
    data = response.json()
    return data["current"]


#print(get_weather("40.7128", "-74.0060"))  # Example coordinates for New York City

# Define the tool for the language model
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current temperature for provided coordinates in celsius.",
            "parameters": {
                "type": "object",
                "properties": {
                    "latitude": {"type": "number"},
                    "longitude": {"type": "number"},
                },
                "required": ["latitude", "longitude"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    }
]

system_prompt = "You are a helpful assistant that provides weather information."
city  = ""
city = input("Enter a city to get the weather: ")
if city == "":
    print("No city entered. Exiting.")
    exit()
print(f"Getting weather for {city}...")
user_prompt = f"Get weather for {city}"

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_prompt},
]

response = ollama.chat(
    model='qwen2.5',
    messages=messages,
    tools=tools,
)


def call_functions(name, args):
    if name == "get_weather":
        return get_weather(**args)
    

if "tool_calls" in response["message"]:
    for tool_call in response["message"]["tool_calls"]:
        print("Tool call:", tool_call)
        function_name = tool_call["function"]["name"]
        arguments = tool_call["function"]["arguments"]
        if function_name == "get_weather":
            print(f"Calling function '{function_name}' with arguments: {arguments}")
            result = call_functions(function_name, arguments)

            # Append tool result to messages
            messages.append({
                "role": "tool",
                "name": function_name,
                "content":json.dumps(result),
            })

class WeatherResponse(BaseModel):
    temperature: float = Field(
        description="The current temperature in celsius for the given location."
    )
    response: str = Field(
        description="A natural language response to the user's question."
    )


response1 = ollama.chat(
    model='qwen2.5',
    messages=messages,
    tools=tools,
    format=WeatherResponse.model_json_schema()
)

model_result = json.loads(response1["message"]["content"])
print(f"{model_result['response']}")