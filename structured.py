from pydantic import BaseModel
import ollama
import json

# Define a structured data model for a calendar event
class CalendarEvent(BaseModel):
    name: str
    date: str
    participants: list[str]

# Create a prompt that instructs the model to generate a calendar event in the defined structure
response = ollama.chat(
    model='llama3',
    messages=[
        {"role": "system", "content": "You are a helpful assistant that creates calendar events."},
        {"role": "user", "content": "Create a calendar event for a team meeting on September 30th with Alice, Bob, and Charlie."}
    ],
    format=CalendarEvent.model_json_schema()
)
content = json.loads(response['message']['content'])

print("="*20)
print("Name of the event:", content["name"])
print("Date of the event:", content["date"])
print("Participants:", content["participants"])
print("="*20)