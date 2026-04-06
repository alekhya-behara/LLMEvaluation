import os
import pytest
import requests
from langchain_openai import ChatOpenAI
from ragas import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import LLMContextRecall


@pytest.mark.asyncio
async def test_context_recall():

    # From below temperature is a parameter which tells how elaborated my answer should be, when we put '0' it would give answer without elaborating more
    llm = ChatOpenAI(model="gpt-4", temperature=0)

    # RAGAS framework cannot understand the object of Langchai LLM so we need to convert the LLM object to RAGAS below that step.
    lang_chain_llm = LangchainLLMWrapper(llm)

    # Below is the class for CONTEXT_PRECISION in RAGAS library, we should create object for this.
    # WithoutReference in the below method means get me CONTEXT_PRECISION without GROUND_TRUTH
    # power of LLM + method metric ->score
    context_recall = LLMContextRecall(llm=lang_chain_llm)

    # Feeding Data from API call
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
        retrieved_contexts=[responseDict["retrieved_docs"][0]["page_content"],
                            responseDict["retrieved_docs"][1]["page_content"],
                            responseDict["retrieved_docs"][2]["page_content"],
                            responseDict["retrieved_docs"][3]["page_content"]],
        reference="23"
    )

    # Score calculation
    score = await context_recall.single_turn_ascore(sample)
    print(score)
    assert score > 0.7
