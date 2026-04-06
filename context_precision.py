import os
import pytest
import requests
from langchain_openai import ChatOpenAI
from ragas import SingleTurnSample
from ragas.llms.base import LangchainLLMWrapper
from ragas.metrics import LLMContextPrecisionWithoutReference


# method to calculate context precision
@pytest.mark.asyncio
async def test_context_precision():

    # 1. Create object of class for that specific metric.
    # 2. Feed data
    # 3. Score

    # Using the below ChatOpenAI class we can talk to the OPENAI LLM
    # From below temperature is a parameter which tells how elaborated my answer should be, when we put '0' it would give answer without elaborating more
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    # RAGAS framework cannot understand the object of Langchai LLM so we need to convert the LLM object to RAGAS below that step.
    langchain_llm = LangchainLLMWrapper(llm)

    # Below is the class for CONTEXT_PRECISION in RAGAS library, we should create object for this.
    # WithoutReference in the below method means get me CONTEXT_PRECISION without GROUND_TRUTH
    # power of LLM + method metric ->score
    context_precision = LLMContextPrecisionWithoutReference(llm=langchain_llm)

    # Feeding Data
    # When the conversation is for the first time it is SinglTurnSample
    question = "How many articles are there in the Selenium webdriver python course?"
    responseDict = requests.post("https://rahulshettyacademy.com/rag-llm/ask",
                  json={
                      "question": question,
                      "chat_history": [
                      ]
                  }).json()
    print(responseDict)

    sample = SingleTurnSample(
        user_input=question,
        response=responseDict["answer"],
        retrieved_contexts=[responseDict["retrieved_docs"][0]["page_content"], responseDict["retrieved_docs"][1]["page_content"],
                            responseDict["retrieved_docs"][2]["page_content"], responseDict["retrieved_docs"][3]["page_content"]]
        )


    #Score calculation
    score = await context_precision.single_turn_ascore(sample)
    print(score)
    assert score > 0.8






