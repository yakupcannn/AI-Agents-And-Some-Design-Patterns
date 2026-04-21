from typing import Optional, Literal
from pydantic import BaseModel, Field
import logging
import ollama
import json

# Basic Log Config
logging.basicConfig(
    level = logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    
)
# Log instance
logger = logging.getLogger(__name__)
# Model (you can change any models that are in the Ollama )
model = "qwen2.5"

# Format Classes
class CalendarRequestType(BaseModel):
    """Router LLM call: Determine the type of calendar request"""
    request_type : Literal["create","modify","unknown"] = Field(description="Type of calendar request being made"),
    confidence_score :float = Field(description="Confidence score between 0 and 1"),
    description: str = Field(description="Clear description of the request")


class NewEventDetails(BaseModel):
    """Details for creating new event"""
    name: str = Field(description="Name of the event")
    date: str = Field(description="Date of the event (ISO 8601)")
    time: str = Field(description= "Time of the event (H:M:S) format")

    duration_minutes: int = Field(description="Duration in minutes")
    participants: list[str] = Field(description="List of participants")


class Change(BaseModel):
    """Details for changing an existing event"""
    field:str = Field(description="Field to change")
    new_value:str = Field("New value for the field")


class ModifyEventDetails(BaseModel):
    """Details for modifying an existing event"""
    event_identifier: str = Field(
        description="Description to identify the existing event"
    )
    changes: list[Change] = Field(description="List of changes to make")
    participants_to_add: list[str] = Field(description="New participants to add")
    participants_to_remove: list[str] = Field(description="Participants to remove")


class CalendarResponse(BaseModel):
    """Final response format"""

    success: bool = Field(description="Whether the operation was successful")
    message: str = Field(description="User-friendly response message")
    calendar_link: Optional[str] = Field(description="Calendar link if applicable")

# Routes the calendar request based on user prompt
def route_calendar_request(user_input: str) -> CalendarRequestType:
    logger.info("Routing calendar request")

    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Determine if this is a request to create a new calendar event or modify an existing one"
        },
            {"role": "user", "content": user_input}
        ],
        format=CalendarRequestType.model_json_schema()
    )

    result = json.loads(response["message"]["content"])

    print(result)

    # Confidence guardrail
    if result["confidence_score"] < 0.7:
        result["request_type"] = "unknown"

    logger.info(
        f"Request routed as: {result["request_type"]} "
        f"with confidence: {result["confidence_score"]}"
    )

    return result

# Handles new event procedure, We are really strict about the rules and put some examples (few shot prompt)
def handle_new_event(description: str) -> CalendarResponse:
    logger.info("Processing new event request")

    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "system",
                "content":"""
                Extract event details from the user input.

                Return ONLY information explicitly stated.

                Rules:
                - Do NOT infer or guess missing details
                - If a field is not mentioned, return null
                - Do NOT create participants, dates, or times that are not provided
                - Be strict and literal

                Example:
                Input: "Schedule lunch"
                Output:
                {
                "name": "lunch",
                "date": null,
                "time": null,
                "participants": null
                }

                Input: "Meeting with John tomorrow at 3pm"
                Output:
                {
                "name": "Meeting",
                "date": "tomorrow",
                "time": "3pm",
                "participants": ["John"]
                }
            """
            },
            {"role": "user", "content": description},
        ],
        format=NewEventDetails.model_json_schema()
    )

    details = json.loads(response["message"]["content"])
    logger.info(f"Extracted event: {details}")

    # Validate required fields
    missing_fields = []
    if not details.get("name"):
        missing_fields.append("event name")
    if not details.get("date"):
        missing_fields.append("date")

    if missing_fields:
        return CalendarResponse(
            success=False,
            message=f"I need more details: {', '.join(missing_fields)}",
            calendar_link=None,
        )

    return CalendarResponse(
        success=True,
        message=f"Created new event '{details['name']}' on {details['date']} at {details['time']}",
        calendar_link=f"calendar://new?event={details['name']}",
    )


# Handles modify event
def handle_modify_event(description: str) -> CalendarResponse:
    """Process an event modification request"""
    logger.info("Processing event modification request")
    response = ollama.chat(
        model = model,
        messages = [
            {
                "role": "system",
                "content": "Extract details for modifying an existing calendar event.",
            },
            {"role": "user", "content": description},

        ],
        format = ModifyEventDetails.model_json_schema()
    )
    details = json.loads(response["message"]["content"])
    logger.info(f"Extracted event: {details}")

    return CalendarResponse(
        success=True,
        message=f"Modified event '{details['event_identifier']}' with the requested changes",
        calendar_link=f"calendar://modify?event={details['event_identifier']}",
    )

# Main function
def process_calendar_request(input:str) -> CalendarResponse:

    result = route_calendar_request(input)
    if result:
        if result["confidence_score"] < 0.7:
            logger.warning(f"Low confidence score: {result["confidence_score"]}")
            return None


        print(f"Response: {result}")
        if result["request_type"] == "create":
            calendar_response = handle_new_event(input)
        elif result["request_type"] == "modify":
            calendar_response = handle_modify_event(input)
        else:
            logger.warning(f"Unknown type. {result["request_type"]} not supported")
            return 
        print(calendar_response.message)


# Main 
new_event_input = input("Please enter a prompt about the new calendar event or modify existing ones: ")
process_calendar_request(new_event_input)

