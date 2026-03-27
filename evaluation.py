from langchain_core.runnables import Runnable

from ragas import EvaluationDataset, evaluate
from ragas.metrics.collections import AnswerRelevancy, Faithfulness


def collect_results(questions: list[str], chain: Runnable) -> list[dict]:
    """Run the RAG chain for each question and collect RAGAS-formatted samples.

    Args:
        questions: List of question strings to evaluate.
        chain: An LCEL chain whose .invoke({"question": str}) returns
               {"answer": str, "sources": list[Document]}.

    Returns:
        List of dicts with keys user_input, response, retrieved_contexts —
        ready for EvaluationDataset.from_list().
    """
    samples = []
    for question in questions:
        result = chain.invoke({"question": question})
        samples.append(
            {
                "user_input": question,
                "response": result["answer"],
                "retrieved_contexts": [
                    doc.page_content for doc in result["sources"]
                ],
            }
        )
    return samples


def score_results(samples: list[dict]) -> "pandas.DataFrame":
    """Run RAGAS Faithfulness and AnswerRelevancy over the collected samples.

    Args:
        samples: Output of collect_results() — list of RAGAS sample dicts.

    Returns:
        A pandas DataFrame with one row per question and columns:
        user_input, response, retrieved_contexts, faithfulness, answer_relevancy.
    """
    dataset = EvaluationDataset.from_list(samples)
    result = evaluate(
        dataset,
        metrics=[Faithfulness(), AnswerRelevancy()],
    )
    return result.to_pandas()
