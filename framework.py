import pytest
from ragas import SingleTurnSample
from ragas.metrics._context_recall import LLMContextRecall
from utils import get_llm_response, load_test_data


#method to calculate context precision
@pytest.mark.asyncio
@pytest.mark.parametrize("getData",
    load_test_data("framework.json"), indirect=True
    )
async def test_context_precision(llm_wrapper, getData):
    context_recall = LLMContextRecall(llm=llm_wrapper)
    score = await context_recall.single_turn_ascore(getData)
    print(score)
    assert score > 0.8


@pytest.fixture
def getData(request):
    test_data = request.param
    responseDict = get_llm_response(test_data)

    sample = SingleTurnSample(
        user_input=test_data["question"],
        retrieved_contexts=[responseDict["retrieved_docs"][0]["page_content"], responseDict["retrieved_docs"][1]["page_content"],
                            responseDict["retrieved_docs"][2]["page_content"], responseDict["retrieved_docs"][3]["page_content"]],
        reference=test_data["reference"]
        )
    return sample