from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

# import api keys from env file
load_dotenv()

# instantiate model object
model = ChatOpenAI(model='gpt-4o-mini', temperature=0.3, max_completion_tokens=25)

# inferencing
response = model.invoke("Which is the tallest statue in India?")
print(response)
