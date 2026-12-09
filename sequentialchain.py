from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

load_dotenv()

query1 = PromptTemplate(

    template='Give me 5 facts about the  the given {topic} and make them listed numerically like 1. 2 and so on \n ' ,
    input_variables=['topic']
)
query2 = PromptTemplate(

    template='Summarize the following text into 2 sentences:\n {text}',
    input_variables=['text']
)



model = GoogleGenerativeAI(model = 'gemini-2.5-flash')

parser = StrOutputParser()

chain = {'text': query1 | model | parser} | query2 | model | parser

result = chain.invoke({'topic': 'cricket: the game '})

print(result)

chain.get_graph().print_ascii()