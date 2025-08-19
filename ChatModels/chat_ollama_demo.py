from langchain_ollama.chat_models import ChatOllama

# instantiate model object
model = ChatOllama(model="llama3.2", temperature=0, num_predict=20)

# inferencing
response = model.invoke("Which is the tallest statue in India?")
print(response.content)
