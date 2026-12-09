## NOT SUITABLE FOR DATA VALIDATION SO WE USE PYDANTIC 

from typing import TypedDict , Annotated
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model = 'gemini-2.5-flash')

class Review(TypedDict):

    summary:Annotated[str, 'this will be a overall summary of the whole review ']
    sentiment: Annotated[str, 'the verall sentiment of the review , whethere it is positive or negative or neutral']

structure_oyput = model.with_structured_output(Review)

result = structure_oyput.invoke("""I purchased this product around two weeks ago, and honestly, my experience has been quite mixed. The product looks good and the build quality is decent for the price. It was easy to set up, and initially, everything worked perfectly. However, after just 5 days, I started experiencing random shutdowns. The battery backup is also much lower than advertised. I contacted customer support twice, but both times I received generic responses without any actual solution. The delivery was on time, which was a plus, but overall, I am disappointed with the purchase. I expected much better quality and customer service. I would probably not recommend this product unless the company fixes these issues.""")

# print(result)
print(result['sentiment'])