from __future__ import annotations

import logging
from typing import Callable

from langchain_core.runnables import Runnable


logger = logging.getLogger(__name__)


def collect_results(
    questions: list[str],
    chain: Runnable,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[dict]:
    """Run the RAG chain for each question and collect RAGAS-formatted samples.

    Args:
        questions: List of question strings to evaluate.
        chain: An LCEL chain whose .invoke({"question": str}) returns
               {"answer": str, "sources": list[Document]}.
        on_progress: Optional callback called after each question with
                     (completed: int, total: int). Defaults to None.

    Returns:
        List of dicts with keys user_input, response, retrieved_contexts —
        ready for EvaluationDataset.from_list().
    """
    samples = []
    total = len(questions)
    for i, question in enumerate(questions):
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
        if on_progress is not None:
            on_progress(i + 1, total)
    return samples


def score_results(samples: list[dict]) -> "pandas.DataFrame":
    """Run RAGAS Faithfulness and AnswerRelevancy over the collected samples.

    Args:
        samples: Output of collect_results() — list of RAGAS sample dicts.

    Returns:
        A pandas DataFrame with one row per question and columns:
        user_input, response, retrieved_contexts, faithfulness, answer_relevancy.
    """
    from ragas import EvaluationDataset, evaluate
    from ragas.metrics.collections import AnswerRelevancy, Faithfulness

    dataset = EvaluationDataset.from_list(samples)
    result = evaluate(
        dataset,
        metrics=[Faithfulness(), AnswerRelevancy()],
    )
    return result.to_pandas()
