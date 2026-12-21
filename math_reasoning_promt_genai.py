from google import genai
from pydantic import BaseModel, Field, ValidationError, model_validator
from typing import Union, Literal
import json


class MathReasoning(BaseModel):
    class step(BaseModel):
        explanation: str = Field(description="Explanation of the reasoning step.")
        output: str = Field(description="Output of the reasoning step.")

    steps: list[step] = Field(description="A list of reasoning steps leading to the final answer.")
    final_answer: str = Field(description="The final answer derived from the reasoning steps.")

client = genai.Client()


math_tutor_prompt = '''
    You are a helpful math tutor. You will be provided with a math problem,
    and your goal will be to output a step by step solution, along with a final answer.
    For each step, just provide the output as an equation use the explanation field to detail the reasoning.
'''

question = "how can I solve 8x + 7 = -23"

input = math_tutor_prompt + "\n\n" + question

response = client.interactions.create(
    model="gemini-helium",
    input=input,
    response_format={
        "type": "text",
        "mime_type": "application/json",
        "schema": MathReasoning.model_json_schema()
    }
)

result = MathReasoning.model_validate_json(response.output_text)
print(result)
print(response.output_text)

from IPython.display import Math, display
def print_math_response(response):
    result = json.loads(response)
    steps = result['steps']
    final_answer = result['final_answer']
    for i in range(len(steps)):
        print(f"Step {i+1}: {steps[i]['explanation']}\n")
        display(Math(steps[i]['output']))
        print("\n")
        
    print("Final answer:\n\n")
    display(Math(final_answer))

print_math_response(response.output_text)
print("\n\n")