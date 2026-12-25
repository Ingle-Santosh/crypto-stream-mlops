from orchestration.scheduler import Job, build_jobs, run_due_jobs


def test_failing_job_does_not_block_others_and_is_retried():
    calls = []

    def fail():
        calls.append("bad")
        raise RuntimeError("boom")

    jobs = [Job("bad", 60, fail), Job("good", 120, lambda: calls.append("good"))]
    run_due_jobs(jobs, now=0)
    run_due_jobs(jobs, now=30)
    assert calls == ["bad", "good"]
    run_due_jobs(jobs, now=60)
    assert calls == ["bad", "good", "bad"]


def test_all_jobs_are_registered():
    assert [j.name for j in build_jobs()] == [
        "refresh-features",
        "evaluate-predictions",
        "retrain-on-drift",
    ]
