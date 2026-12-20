from tot.evaluator import is_empty_answer, rouge_l_f1
from tot.protocol.parity import FreebaseParityAdapter


def test_empty_denotation_matches_finished_empty_text_metrics():
    assert is_empty_answer([])
    assert is_empty_answer("")
    assert is_empty_answer("∅")
    assert rouge_l_f1([], "") == 1.0
    assert rouge_l_f1([], "some answer") == 0.0


def test_null_label_is_not_silently_treated_as_empty_denotation():
    assert not is_empty_answer("null")
    assert not is_empty_answer(["null"])


def test_freebase_prediction_requires_the_complete_entity_set():
    gold = ["m.a", "m.b", "m.c"]
    labels = {"m.a": "A", "m.b": "B", "m.c": "C"}
    score = lambda pred: FreebaseParityAdapter.evaluate_prediction(
        prediction=pred, gold=gold, resolve_label=labels.get)["exact_match"]
    assert score(["C", "m.a", "B"])
    assert not score(["A"])
    assert not score("m.a")
    assert not score(["A", "B", "C", "extra"])


def test_freebase_aliases_are_scoped_to_one_entity_and_zero_is_an_answer():
    gold = [{"answer_id": "m.a", "answer": "Shared"},
            {"answer_id": "m.b", "answer": "Shared"}]
    assert not FreebaseParityAdapter.evaluate_prediction(prediction=["Shared"], gold=gold)["exact_match"]
    assert FreebaseParityAdapter.evaluate_prediction(prediction=["m.a", "m.b"], gold=gold)["exact_match"]
    assert FreebaseParityAdapter.evaluate_prediction(prediction=[0], gold=["0"])["exact_match"]
    assert not FreebaseParityAdapter.evaluate_prediction(prediction=[], gold=[0])["exact_match"]
    assert FreebaseParityAdapter.evaluate_prediction(prediction=[1], gold=[1.0])["exact_match"]


def test_entity_identifiers_and_names_are_not_numeric_literals():
    score = FreebaseParityAdapter.evaluate_prediction
    assert not score(prediction=["m.A"], gold=["m.a"])["exact_match"]
    assert not score(prediction=["7"], gold=[{"answer_id": "m.movie", "answer": "007"}])["exact_match"]
    assert not score(prediction=["7"], gold=["007"])["exact_match"]
    assert score(prediction=["007"], gold=[{"answer_id": "m.movie", "answer": "007"}])["exact_match"]


def test_offline_prediction_gold_preserves_entities_aliases_and_empty_answers():
    from tot.protocol.parity import parity_adapter_registry
    raw = {"answers": [{"answer_id": "m.language", "answer": "Tamil Language", "aliases": ["Tamil"]}]}
    row = {"answer": ["Tamil Language"], "_offline_raw": raw}
    gold = parity_adapter_registry.prediction_gold("freebase_denotation", row)
    assert gold is raw["answers"]
    score = lambda prediction: FreebaseParityAdapter.evaluate_prediction(prediction=prediction, gold=gold)
    assert score(["Tamil", "Tamil Language"])["exact_match"]
    assert not score(["Tamil", "unrelated"])["exact_match"]
    assert not score([])["exact_match"]
    assert parity_adapter_registry.prediction_gold("freebase_denotation", {"answer": ["stale"], "_offline_raw": {"answers": []}}) == []
    assert parity_adapter_registry.prediction_gold("freebase_denotation", {"answer": [0]}) == [0]
    assert parity_adapter_registry.prediction_gold("kqapro_exact", {"answer": "typed", "_offline_raw": raw}) == "typed"


def test_prediction_gold_selects_the_same_webqsp_parse_as_denotation():
    from tot.protocol.parity import parity_adapter_registry
    answers = [{"AnswerArgument": "m.a", "EntityName": "A"}]
    raw = {"Parses": [{"Answers": [{"AnswerArgument": "m.other"}]}, {"Sparql": "SELECT", "Answers": answers}]}
    assert parity_adapter_registry.prediction_gold("freebase_denotation", {"_offline_raw": raw}) is answers
