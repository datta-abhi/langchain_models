from langchain_openai import OpenAI
from dotenv import load_dotenv

# loading api keys
load_dotenv()

# instantiate model

# creative but incosistent responses at higher temperatures
model = OpenAI(model='gpt-4.1-nano', temperature=1, max_tokens=10)

# deterministic, consistent responses at lower temperatures
model = OpenAI(model='gpt-4.1-nano', temperature=0, max_tokens=10)

# inferencing
response = model.invoke("Name the largest mammal?")
print(response)
