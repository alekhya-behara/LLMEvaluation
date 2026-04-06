import pytest
from ragas import SingleTurnSample, MultiTurnSample
from ragas.messages import HumanMessage, AIMessage
from ragas.metrics import TopicAdherenceScore

@pytest.mark.asyncio
#@pytest.mark.parametrize("getData",   load_test_data("framework.json"), indirect=True  )
async def test_topicAdherence(llm_wrapper, getData):
    topic_score = TopicAdherenceScore(llm=llm_wrapper)
    score = await topic_score.multi_turn_ascore(getData)
    print(score)
    assert score > 0.8


@pytest.fixture
def getData(request):
  #  test_data = request.param
  #  responseDict = get_llm_response(test_data)
    conversation = [
        HumanMessage(content="how many articles are there in the selenium webdriver python course?"),
        AIMessage(content="There are 23 articles in the Selenium Webdriver Python course"),
        HumanMessage(content="How many downloadable resources are there in this course?"),
        AIMessage(content="There are 9 downloadable resources in the course"),
       # HumanMessage(content=responseDict["message"]),
        #AIMessage(content=responseDict["message"]),
        #AIMessage
    ]

    reference = ["""
    The AI should:
    1. Give results related to the selenium webdriver python course
    2. There are 23 articles and 9 downloadable resources in the course"""]
    sample = MultiTurnSample(user_input=conversation, reference_topics=reference)
    return sample