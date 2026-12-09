from functools import lru_cache # need this whenever we want to cache the result of a function call, just to make it faster to call
from pinecone import Pinecone, ServerlessSpec # need this to connect to Pinecone vector database
from openai import OpenAI
from app.config import settings # to get the API keys and other configuration settings from the .env file

@lru_cache()
def clients(): # just to check pinecone and openai keys are set in the environment variables, and return the clients for OpenAI and Pinecone
    if not settings.openai_api_key or not settings.pinecone_api_key:
        raise ValueError("OpenAI and Pinecone API keys must be set in the environment variables.")
    return OpenAI(api_key=settings.openai_api_key), Pinecone(api_key=settings.pinecone_api_key)


def ensure_index(): # check if the Pinecone index exists, and create if doesn't. it's imp for storing and retrieving embeddings for the chatbot.
    _, pc = clients()
    if not pc.has_index(settings.pinecone_index):
        pc.create_index(name=settings.pinecone_index, dimension=1536, metric='cosine', spec=ServerlessSpec(cloud='aws', region='us-east-1'))
    return pc.Index(settings.pinecone_index) 


def embed(texts): # accept the text and returns the embeddings for the text using OpenAI embeddings model. 
    ai, _ = clients()
    return [x.embedding for x in ai.embeddings.create(model=settings.openai_embed_model, input=texts).data]


# This function is used to search the knowledge base (KB) for relevant information based on a query. It takes a query string and an optional parameter top_k, which specifies the number of top results to return (default is 5). The function first ensures that the Pinecone index exists by calling ensure_index(). Then, it generates an embedding for the query using the embed() function. Next, it queries the Pinecone index with the generated embedding to retrieve the top_k matches, including their metadata. Finally, it returns a list of dictionaries containing the page number, text, score (rounded to 3 decimal places), and source for each match that has a score greater than or equal to 0.30.
def search_kb(query, top_k=5):
    index = ensure_index()
    vector = embed([query])[0]
    result = index.query(vector=vector, top_k=top_k, include_metadata=True)
    return [{'page': m.metadata.get('page'), 'text': m.metadata.get('text',''), 'score': round(m.score,3), 'source': 'Gale Encyclopedia (2002)'} for m in result.matches if m.score >= 0.30]