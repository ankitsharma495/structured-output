## most important one 
from langchain_openrouter import ChatOpenRouter
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openrouter import ChatOpenRouter
from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parsers import PydanticOutputParser , StrOutputParser
from langchain_core.runnables import RunnableParallel , RunnableBranch , RunnableLambda
from pydantic import BaseModel , Field
from typing import Literal
load_dotenv()



model = ChatOpenRouter(model = 'auto')



 
parser = StrOutputParser()

class Feedback(BaseModel):

    sentiment : Literal['positive' , 'negative'] = Field(description='give the sentiment of the feedback ')


parser2 =  PydanticOutputParser(pydantic_object=Feedback)  

prompt1 = PromptTemplate(
    template='indetify the sentiment of the folliwng {feedback} \n {format_instruction}',
    input_variables= ['feedback'],
    partial_variables={'format_instruction': parser2.get_format_instructions()}
)


classifier_chain = prompt1 | model | parser2


prompt2 = PromptTemplate(

    template='Give me response when feedback is positive \n {feedback}',
    input_variables=['feedback']

)

prompt3 = PromptTemplate(

    template='Give me response when feedback is negative \n {feedback}',
    input_variables=['feedback']
)

branch_chain = RunnableBranch(

    #(condition , chain )

    (lambda x:x.sentiment == 'positive' , prompt2 | model | parser),
    (lambda x:x.sentiment == 'negative' , prompt3 | model | parser),
    RunnableLambda(lambda x:"cound not find any sentiment")
)

text = 'I purchased this product around two weeks ago, and honestly, my experience has been quite mixed. The product looks good and the build quality is decent for the price. It was easy to set up, and initially, everything worked perfectly. However, after just 5 days, I started experiencing random shutdowns. The battery backup is also much lower than advertised. I contacted customer support twice, but both times I received generic responses without any actual solution. The delivery was on time, which was a plus, but overall, I am disappointed with the purchase. I expected much better quality and customer service. I would probably not recommend this product unless the company fixes these issues.'


chain = classifier_chain | branch_chain

result = chain.invoke({'feedback': text})

print(result)
