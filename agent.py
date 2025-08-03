from dotenv import load_dotenv
from pydantic_ai import Agent, RunContext
from pydantic import BaseModel
from dataclasses import dataclass
import requests
import asyncio

load_dotenv()


@dataclass
class CredentialsManager:
    def get_credentials(self):
        return {"username": "test", "password": "secret_password"}


########################## Weather Agent ############################


class WeatherResult(BaseModel):
    temperature: float
    fun_fact_about_the_location: str


weather_agent = Agent(
    "google-gla:gemini-2.5-pro",
    system_prompt="Be as concise as possible, reply with one sentence",
    output_type=WeatherResult,
)


@weather_agent.tool_plain
def get_weather_info(latitude: float, longitude: float) -> str:
    print(f"Getting weather info for {latitude} and {longitude}")
    url = f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}&current=temperature_2m,weather_code"
    response = requests.get(url)
    return response.json()


########################## Math Agent ############################

math_agent = Agent(
    "google-gla:gemini-2.5-pro",
    system_prompt="you are a math genius capable of solving complex equations and explaining to the user as if they are a kid",
)


########################## Main Agent ############################

main_agent = Agent(
    "google-gla:gemini-2.5-pro",
    system_prompt="you are a helpful agent capable of delegating tasks to other agents if they are more specialized than you",
)


@main_agent.tool_plain
async def delegate_to_weather_agent(location: str) -> str:
    print(f"delegating to weather agent for {location}")
    result = await weather_agent.run(f"what is the weather in {location}")
    return result.output


@main_agent.tool_plain
async def delegate_to_math_agent(expression: str) -> str:
    print(f"Delegating to math agent for {expression}")
    result = await math_agent.run(f"Calculating {expression}")
    return result.output


async def main():
    message_history = []
    while True:
        current_message = input("You >>: ")
        if current_message == "quit":
            break
        result = await main_agent.run(current_message, message_history=message_history)
        message_history = result.new_messages()
        print(result.output)


asyncio.run(main())
