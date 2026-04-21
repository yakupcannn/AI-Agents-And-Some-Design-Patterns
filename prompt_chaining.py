from datetime import datetime
from pydantic import BaseModel, Field
import ollama
from typing import Optional
import json
from datetime import date

model = "qwen2.5"

class EventExtraction(BaseModel):
    """First LLM call: Extract basic event information"""
    description :str = Field(description="Raw description of the event")
    is_calendar_event : bool = Field(description="Whether this text describes a calendar event")
    confidence_score: float = Field(description="Confidence score between 0 and 1")


class EventDetails(BaseModel):
    """Second LLM call: Parse particular event details"""
    name:str = Field(description= "Name of the event")
    date:str = Field(description= "Date and time of the event. Use ISO 8601 (YYYY:MM:DD) to format this value.")
    duration_minutes: int = Field(description="Expected duration in minutes")
    participants: list[str] = Field(description="List of participants")


class EventInformation(BaseModel):
    """Third LLM call: Generate confirmation message"""
    confirmation_message: str = Field(description="Natural language confirmation message")
    calendar_link: Optional[str] = Field(
        description="Generated calendar link if applicable"
    )



def extract_event_info(user_input:str) -> EventExtraction:
    """First LLM call to determine if input is a calendar event"""
    today = datetime.now()
    date_context = f"Today is {today.strftime('%A, %B %d, %Y')}."

    messages = [
        {"role": "user", "content": user_input},
       {"role": "system", "content": f"""
    CURRENT_DATE: {date_context}

    You MUST use CURRENT_DATE as the only reference for today's date.

    You are an information extraction system.

    Definition of a calendar event:
    - A planned activity with a specific date or time

    Follow these steps STRICTLY:

    1. Extract date/time expressions from the input
    2. Resolve them into absolute dates using CURRENT_DATE
    3. If the resolved date is before CURRENT_DATE:
    - Try to interpret it as the next future occurrence
    - If not possible, mark as NOT an event
    4. Extract structured event data

    Rules:
    - Do NOT assume today's date
    - Do NOT hallucinate missing fields
    - If missing, return null
    - If vague (e.g., "sometime"), mark as NOT an event

    Output:
    - Return ONLY valid JSON
    - No explanation
    """}
    ]


    response = ollama.chat(
        model = model,
        messages=messages,
        format = EventExtraction.model_json_schema()
    )
    return json.loads(response["message"]["content"])

def parse_event_details(description:str) -> EventDetails:
    """Second LLM call to extract specific event details"""

    today = datetime.now()
    date_context = f"Today is {today.strftime('%y/%m/%d')}."
    
    messages = [{
                "role": "system",
                "content": f"{date_context}. Extract detailed event information. When dates reference 'next Tuesday' or similar relative dates, use this current date as reference.",
            },
            {"role": "user", "content": description}
    ]
    response = ollama.chat(
        model = model,
        messages = messages,
        format = EventDetails.model_json_schema()
    )

    return json.loads(response["message"]["content"])


def generate_confirmation(event_details:EventDetails) -> EventInformation:
    """Third LLM call to generate a confirmation message"""
    print(event_details)
    date_obj = date.fromisoformat(event_details["date"])
    event = f"Event Name:{event_details["name"]}. This event is gonna be on {date_obj}.Approximate duration time is{event_details["duration_minutes"]}.Participants are {event_details["participants"]}"
    print("=======================")
    messages = [
            {
                "role": "system",
                "content": f"Generate a natural confirmation message for the event.Greet them with {event_details["participants"]}and Sign off with Yakupcan",
            },
            {"role": "user", "content": f"{event}"}
        ]
    
    response = ollama.chat(
        model = model,
        messages = messages,
        format = EventInformation.model_json_schema()
    )

    return json.loads(response["message"]["content"])


# --------------------------------------------------------------
# Chain the functions together
# --------------------------------------------------------------

def process_calendar_request(user_input:str) -> Optional[EventInformation]:
    """Main function implementing the prompt chain with gate check"""

    # First LLM call: Extract basic info
    initial_extraction = extract_event_info(user_input)

    print(initial_extraction)
    
    # Gate check: Verify if it's a calendar event with sufficient confidence
    if (
        not initial_extraction["is_calendar_event"]
        or initial_extraction["confidence_score"] < 0.7
    ):
        print(f"Gate check failed - is_calendar_event: {initial_extraction["is_calendar_event"]}, confidence: {initial_extraction["confidence_score"]:.2f}")
        return None
    

    # Second LLM call: Get detailed event information
    event_details = parse_event_details(initial_extraction["description"])

    # Third LLM call: Generate confirmation
    confirmation = generate_confirmation(event_details)

    print("Calendar request processing completed successfully")
    return confirmation


# TESTS 
# --------------------------------------------------------------

# --------------------------------------------------------------
# Step 4: Test the chain with a valid input
# --------------------------------------------------------------

user_input = "Let's schedule a 1h team meeting at 2pm on 2026/4/11 with Alice and Bob to discuss the project roadmap."


result = process_calendar_request(user_input)
if result:
    print(f"Confirmation: {result["confirmation_message"]}")
    if result["calendar_link"]:
        print(f"Calendar Link: {result["calendar_link"]}")
else:
    print("This doesn't appear to be a calendar event request.")


# --------------------------------------------------------------
# Step 5: Test the chain with an invalid input
# --------------------------------------------------------------
"""
user_input = "Can you send an email to Alice and Bob to discuss the project roadmap?"

result = process_calendar_request(user_input)
if result:
    print(f"Confirmation: {result["confirmation_message"]}")
    if result["calendar_link"]:
        print(f"Calendar Link: {result["calendar_link"]}")
else:
    print("This doesn't appear to be a calendar event request.")
"""

