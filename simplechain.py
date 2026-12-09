from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

load_dotenv()

query = PromptTemplate(

    template='summarize the given {topic} in 5 sentences and please make tgem listed numerically like 1. 2 and so on \n ' ,
    input_variables=['topic']
)

model = GoogleGenerativeAI(model = 'gemini-2.5-flash')

parser = StrOutputParser()

chain = query | model | parser 

result = chain.invoke({'topic': 'cricket'})

print(result)

