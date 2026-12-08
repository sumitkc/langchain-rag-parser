import os
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel


# the part of the JSON the model generates
class Answer(BaseModel):
    answer: str


# the full JSON we return: the model's answer plus usage info we compute ourselves
class AnswerResult(BaseModel):
    answer: str
    tokens_used: int
    cost_usd: float


# gpt-4o-mini pricing in USD per 1M tokens
MODEL = "gpt-4o-mini"
INPUT_PRICE_PER_M = 0.15
OUTPUT_PRICE_PER_M = 0.60


# load the environment variables from the .env file
load_dotenv()

# initialize the OpenAI client with the API key from the environment variable
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# send a test message to the OpenAI API to verify that the client is working
response = client.chat.completions.parse(
    model=MODEL,
    messages=[
        {
            "role": "user",
            "content": "What is the capital of France?"
        }
    ],
    response_format=Answer,
)

# the reply is validated and parsed into an Answer object
parsed = response.choices[0].message.parsed

# token counts and cost come from the API's usage data, not from the model
usage = response.usage
cost = (
    usage.prompt_tokens * INPUT_PRICE_PER_M
    + usage.completion_tokens * OUTPUT_PRICE_PER_M
) / 1_000_000

result = AnswerResult(
    answer=parsed.answer,
    tokens_used=usage.total_tokens,
    cost_usd=round(cost, 6),
)
print(result.model_dump_json(indent=2))


# send a test message to the OpenAI API to verify that the client is working
# keep the whole conversation so the model remembers earlier turns
# messages = []

# print("Chat with the model. Type 'exit' or press Enter on an empty line to quit.\n")

# while True:
#     user_input = input("You: ").strip()
#     if not user_input or user_input.lower() in ("exit", "quit"):
#         break

#     messages.append({"role": "user", "content": user_input})

#     response = client.chat.completions.create(
#         model="gpt-4o-mini",
#         messages=messages,
#     )

#     # the full reply comes back at once as text
#     text = response.choices[0].message.content
#     print(f"AI: {text}\n")

#     # add the reply to the history so the next request has the context
#     messages.append({"role": "assistant", "content": text})