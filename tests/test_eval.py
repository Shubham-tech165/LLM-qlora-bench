from scripts.eval import score_prediction, summarize_results


def test_score_prediction_strips_fences_and_normalizes_sql():
    pred = "```sql\nSELECT   name\nFROM users;\n```"
    target = "select name from users"
    result = score_prediction(pred, target)
    assert result["non_empty"] is True
    assert result["exact_match"] is True


def test_score_prediction_handles_empty_output():
    result = score_prediction("   ", "SELECT 1")
    assert result["non_empty"] is False
    assert result["exact_match"] is False


def test_summarize_results_rates():
    scores = [
        {"non_empty": True, "exact_match": True},
        {"non_empty": True, "exact_match": False},
    ]
    summary = summarize_results("test_run", scores, [0.1, 0.3])
    assert summary["num_examples"] == 2
    assert summary["exact_match_rate"] == 0.5
    assert summary["latency_p50_s"] == 0.2
