from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

# fetching api keys from env file
load_dotenv()

# input query
query = "How is the weather of Antarctica?"
query_list = ["Delhi is capital of India.",
              "Delhi has the highest pollution in the world.",
              "Kolkata was the capital during British."]

# instantiate embedding model
embed_model = OpenAIEmbeddings(model= 'text-embedding-3-small', dimensions=64)

# embed single query
query_vector = embed_model.embed_query(query)
print(query_vector)

# embed docs (list of querries)
query_vector_list = embed_model.embed_documents(query_list)
print(query_vector_list)