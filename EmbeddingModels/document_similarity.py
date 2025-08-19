import numpy as np
from langchain_ollama import OllamaEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

# input query
query = "How is the weather of Antarctica?"
query_list = ["Delhi is capital of India. It has the highest pollution in the world.",
              "Antarctica is the southernmost and coldest continent.",
              "Sahara desert has the hottest weather in the world."]


# instantiate embedding model
embed_model = OllamaEmbeddings(model= 'nomic-embed-text')

# embed single query
query_vector = embed_model.embed_query(query)
print(np.array(query_vector).shape)

# embed docs (list of querries)
query_docs = embed_model.embed_documents(query_list)
print(np.array(query_docs).shape)

# finding most similar vector by cosine similarity
scores = cosine_similarity(query_docs,[query_vector])
print(scores)

max_index = np.argmax(np.array(scores))
print("Most relevant doc is: ",query_list[max_index])
