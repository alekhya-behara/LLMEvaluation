import os
from langchain_community.document_loaders import DirectoryLoader, UnstructuredWordDocumentLoader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.testset import TestsetGenerator
import nltk

nltk.data.path.append("/Users/v0b050y/Documents/nltk_data/")

#We have created an LLM object and in line 10 we are converting it into RAGAS understandable format by writing a wrapper class
llm = ChatOpenAI(model="gpt-4", temperature=0)
lang_chain_llm = LangchainLLMWrapper(llm)

# We have created an object for embedding model using class OpenAIEmbeddings, to convert data into vector format
# and again we are using EmbeddingWrapper to covert it into RAGAS understandable format
embed=OpenAIEmbeddings()

# Loading documents folder to the DirectoryLoader
loader=DirectoryLoader(
    path="/Users/v0b050y/Documents/fs11/",
    glob="**/*.docx",
    loader_cls=UnstructuredWordDocumentLoader
)
docs=loader.load()

generate_embeddings=LangchainEmbeddingsWrapper(embed)


# There is class TestsetGenerator which generates TestSets
generator=TestsetGenerator(llm=lang_chain_llm, embedding_model=generate_embeddings)
dataset=generator.generate_with_langchain_docs(docs, testset_size=20)
print(dataset.to_list())
print(dataset.to_csv("/Users/v0b050y/Documents/fs11-TestData/test-data.csv"))
