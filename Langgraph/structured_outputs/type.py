from langchain_openai import ChatOpenAI
from dotenv import load_dotenv  
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional, Union
load_dotenv()

llm = ChatOpenAI(model="gpt-3.5-turbo")

class Country(BaseModel):
    """Information about a country."""

    name : str = Field(description="The name of the country")
    language : str = Field(description="language of the country")
    capital : str = Field(description="The capital city of the country")

structured_llm = llm.with_structured_output(Country)
print(structured_llm.invoke("Give me information about India"))
