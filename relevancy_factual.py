import pytest
from ragas import SingleTurnSample, EvaluationDataset, evaluate
from ragas.metrics import ResponseRelevancy, FactualCorrectness
from utils import load_test_data, get_llm_response

@pytest.mark.parametrize("getData",
                         load_test_data("relevancy_factual.json"), indirect=True)
@pytest.mark.asyncio
async def test_relevancy_factual(llm_wrapper,getData):
    metrics = [ResponseRelevancy(llm=llm_wrapper),
               FactualCorrectness(llm=llm_wrapper)]

   #It takes SingleTurnSample input and convert it into the RAGAS dataset format
    eval_dataset = EvaluationDataset([getData])
    results = evaluate(dataset=eval_dataset, metrics=metrics, raise_exceptions=True)
    print(results)


@pytest.fixture
def getData(request):
    test_data = request.param
    responseDict = get_llm_response(test_data)
    sample = SingleTurnSample(
        user_input=test_data["question"],
        response=responseDict["answer"],
        retrieved_contexts=[doc["page_content"] for doc in responseDict.get("retrieved_docs")],
        reference=test_data["reference"]
    )
    return sample