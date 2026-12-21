from google import genai
from pydantic import BaseModel, Field, ValidationError, model_validator
from typing import Union, Literal
import json

class SpamDetails(BaseModel):
    reason: str = Field(description="The reason why the content is considered spam.")
    spam_type: Literal["phishing", "scam", "unsolicited promotion", "other"] = Field(description="The type of spam.")

class NotSpamDetails(BaseModel):
    summary: str = Field(description="A brief summary of the content.")
    is_safe: bool = Field(description="Whether the content is safe for all audiences.")

class ModerationResult(BaseModel):
    status: Literal["spam", "not_spam"]
    decision: Union[SpamDetails, NotSpamDetails]
    @model_validator(mode="after")
    def check_status_matches_decision(self):
        if self.status == "spam" and not isinstance(self.decision, SpamDetails):
            raise ValueError("status is 'spam' but decision is not SpamDetails")
        if self.status == "not_spam" and not isinstance(self.decision, NotSpamDetails):
            raise ValueError("status is 'not_spam' but decision is not NotSpamDetails")
        return self
client = genai.Client()

prompt = """
Please moderate the following content and provide a decision.
Content: 'Hi there! Your delivery is ready. Please check your front door for the package. Thanks'
"""
text = ModerationResult.model_json_schema()
json_str = json.dumps(text, indent=2)
print(f"ModerationResult schema: {json_str}")

def moderate_with_retry(prompt: str, max_retries: int = 2) -> ModerationResult:
    current_prompt = prompt
    last_error = None

    for attempt in range(max_retries + 1):
        interaction = client.interactions.create(
            model="gemini-helium",
            input=current_prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": ModerationResult.model_json_schema(),
            },
        )
        try:
            return ModerationResult.model_validate_json(interaction.output_text)
        except ValidationError as e:
            last_error = e
            print(f"Attempt {attempt + 1} failed validation: {e}")
            current_prompt = (
                f"{prompt}\n\n"
                f"Your previous output failed validation with this error:\n{e}\n"
                f"Please fix it and make sure `status` matches the `decision` schema."
            )

    raise RuntimeError(
        f"Moderation failed after {max_retries + 1} attempts."
    ) from last_error


result = moderate_with_retry(prompt)
print(result)
