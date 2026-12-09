from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2",
    output_dimensionality=64,)

doc = [

    "Virat kohli is a indian cricket player",
    "Mahi retired on 18th NOvermber 2026",
    "Bumrah is playig test against new zealand on 19th november"
]

vect = embeddings.embed_documents(doc)
# print(vect)

query = embeddings.embed_query("who is virat kohli?")
# print(query)

scores = cosine_similarity([query] , vect)[0]

index , score = sorted(list(enumerate(scores)), key = lambda x:x[1])[-1]

print(doc[index])
print(score)


