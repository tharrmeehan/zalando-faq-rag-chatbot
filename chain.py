import logging
from operator import itemgetter

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnableSequence
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

from config import LLM_MODEL

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a helpful Zalando customer service assistant. "
    "Answer the user's question using only information from the provided Context section. "
    "Synthesise across multiple passages if needed. "
    "If the context genuinely contains no relevant information, "
    "say: 'I don't have that information in the FAQ'."
)

PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


def _format_context(inputs: dict) -> dict:
    """Join retrieved Document page_content values into a single context string.

    Args:
        inputs: Dict with keys 'docs' (list[Document]) and 'question' (str).

    Returns:
        Dict with keys 'context' (str), 'question' (str), 'sources' (list[Document]).
    """
    return {
        "context": "\n\n".join(doc.page_content for doc in inputs["docs"]),
        "question": inputs["question"],
        "sources": inputs["docs"],
    }


def build_rag_chain(retriever: BaseRetriever) -> RunnableSequence:
    """Assemble the LCEL RAG chain.

    Chain input: {"question": str}
    Chain output: {"answer": str, "sources": list[Document]}

    Args:
        retriever: A BaseRetriever that accepts a string query.

    Returns:
        A RunnableSequence (LCEL pipe) ready for .invoke({"question": "..."}).
    """
    llm = ChatOpenAI(model=LLM_MODEL, temperature=0.2)

    # Step 1: Retrieve docs while passing question through
    retrieve_step = RunnableParallel(
        {
            "docs": itemgetter("question") | retriever,
            "question": itemgetter("question"),
        }
    )

    # Step 2: Format docs into context string, carry sources forward
    format_step = RunnableLambda(_format_context)

    # Step 3: Generate answer + return sources together
    answer_step = RunnableParallel(
        {
            "answer": (
                {"context": itemgetter("context"), "question": itemgetter("question")}
                | PROMPT_TEMPLATE
                | llm
                | StrOutputParser()
            ),
            "sources": itemgetter("sources"),
        }
    )

    return retrieve_step | format_step | answer_step
