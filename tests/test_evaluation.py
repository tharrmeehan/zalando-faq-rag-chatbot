from unittest.mock import MagicMock

from langchain_core.documents import Document

from evaluation import collect_results


def _make_chain(answer: str, sources: list[Document]):
    """Return a mock chain whose .invoke() returns a fixed result."""
    chain = MagicMock()
    chain.invoke.return_value = {"answer": answer, "sources": sources}
    return chain


def test_collect_results_returns_one_sample_per_question():
    """collect_results produces one dict per question."""
    chain = _make_chain("42 days.", [Document(page_content="Returns take 42 days.")])
    samples = collect_results(["How long do returns take?"], chain)
    assert len(samples) == 1


def test_collect_results_sample_has_required_ragas_keys():
    """Each sample has user_input, response, and retrieved_contexts."""
    chain = _make_chain("42 days.", [Document(page_content="Returns take 42 days.")])
    sample = collect_results(["How long do returns take?"], chain)[0]
    assert "user_input" in sample
    assert "response" in sample
    assert "retrieved_contexts" in sample


def test_collect_results_maps_question_and_answer():
    """user_input equals the question; response equals the chain answer."""
    chain = _make_chain("42 days.", [Document(page_content="Returns take 42 days.")])
    sample = collect_results(["How long do returns take?"], chain)[0]
    assert sample["user_input"] == "How long do returns take?"
    assert sample["response"] == "42 days."


def test_collect_results_extracts_page_content_as_contexts():
    """retrieved_contexts is a list of page_content strings from sources."""
    docs = [
        Document(page_content="Returns take 42 days."),
        Document(page_content="Free returns for all customers."),
    ]
    chain = _make_chain("42 days.", docs)
    sample = collect_results(["How long do returns take?"], chain)[0]
    assert sample["retrieved_contexts"] == [
        "Returns take 42 days.",
        "Free returns for all customers.",
    ]


def test_collect_results_handles_multiple_questions():
    """collect_results processes all questions in order."""
    chain = MagicMock()
    chain.invoke.side_effect = [
        {"answer": "Answer 1", "sources": [Document(page_content="ctx1")]},
        {"answer": "Answer 2", "sources": [Document(page_content="ctx2")]},
    ]
    samples = collect_results(["Q1", "Q2"], chain)
    assert len(samples) == 2
    assert samples[0]["user_input"] == "Q1"
    assert samples[1]["user_input"] == "Q2"


def test_collect_results_empty_sources_gives_empty_contexts():
    """An empty sources list produces an empty retrieved_contexts list."""
    chain = _make_chain("I don't have that information in the FAQ.", [])
    sample = collect_results(["Random question"], chain)[0]
    assert sample["retrieved_contexts"] == []


def test_collect_results_calls_on_progress_callback():
    """on_progress is called once per question with (completed, total)."""
    chain = MagicMock()
    chain.invoke.side_effect = [
        {"answer": "A1", "sources": [Document(page_content="ctx1")]},
        {"answer": "A2", "sources": [Document(page_content="ctx2")]},
    ]
    calls = []
    collect_results(["Q1", "Q2"], chain, on_progress=lambda c, t: calls.append((c, t)))
    assert calls == [(1, 2), (2, 2)]
