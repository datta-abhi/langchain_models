from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

# import api keys from env file
load_dotenv()

# instantiate model object
model = ChatGoogleGenerativeAI(model='gemini-2.5-flash', temperature=0.3)

# inferencing
response = model.invoke("Which is the tallest statue in India?")
print(response.content)
