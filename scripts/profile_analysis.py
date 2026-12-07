"""Profile the local analysis step with cProfile (no network, no DB server).

Profiles what runs after the model has answered, using the same functions the
worker and the API use:

1. citation check (shared.citations.check_items, as in the analysis worker)
2. storing the checked items (app.events._analysis_items + Database.apply_analysis,
   as the API does on the analysis "finished" event), in a temporary SQLite file
3. building the result: GET /jobs/{id}/result (evidence quotes from stored turns,
   grouping by topic) and GET /jobs/{id}/emotion-timeline, called as functions

Input is a saved, fictional fixture (tests/fixtures/profile_input.json): about
3000 turns with roles and a model response with about 500 findings and 3
questions citing random turn IDs, some invalid. It is generated once from a
fixed seed if missing (or with --regenerate) and should then be committed, so
later runs profile exactly the same input.

Prints the total time, the top functions by cumulative time, and a sha256 of
the output JSON: an optimization must leave that hash unchanged.

Run from the repository root:
    .venv/bin/python scripts/profile_analysis.py
"""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import io
import json
import pstats
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "services" / "api")]

from app.db import Database, NewJob, NewTurn  # noqa: E402
from app.events import _analysis_items  # noqa: E402
from app.routes import get_emotion_timeline, get_result  # noqa: E402
from shared.citations import check_items  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "profile_input.json"
SEED = 20261207
GENERATOR_VERSION = 1
TURN_COUNT = 3000
FINDING_COUNT = 500
QUESTION_COUNT = 3

JOB_ID = "00000000-0000-4000-8000-000000000001"
OWNER = "profiler"
FIXED_TIME = "2026-12-07T09:00:00.000+00:00"

TOPICS = ["work", "relationships", "family", "self-worth", "health", "anger", "coping", "daily life",
          "work stress", "Family", "  Daily   Life ", "sleep"]
FEELINGS = ["frustration", "relief", "sadness", "anxiety", "hope", "anger", "shame", "happiness",
            "mixed", "unclear", "Relief", ""]
WORDS = ("the week deadline sister walk coffee manager tired calm plan call weekend garden train "
         "message dinner project meeting quiet morning list late early small step friend room "
         "heavy light honest sure maybe again finally always never today yesterday").split()


# ---- fixture ------------------------------------------------------------------


def _sentence(rng: random.Random, low: int, high: int) -> str:
    words = [rng.choice(WORDS) for _ in range(rng.randint(low, high))]
    return " ".join(words).capitalize() + rng.choice([".", ".", "?", "!"])


def generate_fixture(seed: int = SEED) -> dict[str, Any]:
    """Fictional session and model response; deterministic for a given seed."""
    rng = random.Random(seed)

    turns, clock, role = [], 0.0, "therapist"
    for i in range(1, TURN_COUNT + 1):
        if i > 1 and rng.random() > 0.15:  # mostly alternating, sometimes the same speaker twice
            role = "client" if role == "therapist" else "therapist"
        start = round(clock + rng.uniform(0.2, 1.5), 2)
        end = round(start + rng.uniform(1.5, 12.0), 2)
        clock = end
        turns.append({"turn_id": f"t{i}", "speaker": role, "start": start, "end": end,
                      "text": " ".join(_sentence(rng, 4, 18) for _ in range(rng.randint(1, 3)))})

    client_ids = [t["turn_id"] for t in turns if t["speaker"] == "client"]
    therapist_ids = [t["turn_id"] for t in turns if t["speaker"] == "therapist"]

    def client_cites() -> list[str]:
        return rng.sample(client_ids, rng.randint(1, 3))

    findings: list[dict[str, Any]] = []
    for _ in range(FINDING_COUNT):
        finding = {"topic": rng.choice(TOPICS), "feeling": rng.choice(FEELINGS),
                   "client_turn_ids": client_cites(), "explanation": _sentence(rng, 8, 20)}
        r = rng.random()
        if r < 0.06:    # cites a therapist turn as client evidence
            finding["client_turn_ids"].append(rng.choice(therapist_ids))
        elif r < 0.10:  # cites a turn that does not exist
            finding["client_turn_ids"].append(f"t{TURN_COUNT + rng.randint(1, 500)}")
        elif r < 0.12:  # cites nothing
            finding["client_turn_ids"] = []
        elif r < 0.14:  # missing explanation
            finding["explanation"] = ""
        elif r < 0.17 and findings:  # repeated by an overlapping window
            finding = dict(rng.choice(findings))
        findings.append(finding)

    questions = [
        {"question": _sentence(rng, 8, 14), "reason": _sentence(rng, 6, 12), "client_turn_ids": client_cites()},
        {"question": _sentence(rng, 8, 14), "reason": _sentence(rng, 6, 12), "client_turn_ids": client_cites()},
        {"question": _sentence(rng, 8, 14), "reason": _sentence(rng, 6, 12),
         "client_turn_ids": [client_ids[0], f"t{TURN_COUNT + 999}"]},  # one invalid ID
    ][:QUESTION_COUNT]

    return {
        "description": "Fictional profiling input generated by scripts/profile_analysis.py; not real data.",
        "seed": seed,
        "generator_version": GENERATOR_VERSION,
        "session": {"title": "Fictional profiling session", "youtube_url": "https://www.youtube.com/watch?v=AAAAAAAAAAA",
                    "start_seconds": 0, "duration_seconds": round(clock + 1, 2), "turns": turns},
        "model_response": {"findings": findings, "follow_up_questions": questions, "insufficient_evidence": False},
    }


def load_fixture(regenerate: bool) -> dict[str, Any]:
    if regenerate or not FIXTURE.exists():
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(generate_fixture(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"Generated {FIXTURE.relative_to(ROOT)} (seed {SEED}); commit it so later runs use the same input.")
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


# ---- the profiled step ----------------------------------------------------------


def prepare_db(fixture: dict[str, Any], directory: Path) -> Database:
    """Not profiled: a temp SQLite database with the job waiting for its analysis result."""
    session = fixture["session"]
    db = Database(directory / "profile.db")
    db.init_schema()
    db.create_job(
        NewJob(
            job_id=JOB_ID, owner=OWNER, title=session["title"], source_type="transcript",
            youtube_url=session["youtube_url"], start_seconds=session["start_seconds"],
            duration_seconds=session["duration_seconds"], media_kind=None,
            stage="analysis", status="waiting", status_reason="Waiting for analysis.",
            roles_confirmed_at=FIXED_TIME, analysis_queued_at=FIXED_TIME,
        ),
        [NewTurn(speaker=t["speaker"], start_seconds=t["start"], end_seconds=t["end"], text=t["text"],
                 speaker_label="Speaker 0" if t["speaker"] == "therapist" else "Speaker 1")
         for t in session["turns"]],
    )
    return db


def run_step(fixture: dict[str, Any], db: Database) -> str:
    """Citation check, store items, build result and timeline; returns the output as canonical JSON."""
    roles_by_turn = {t["turn_id"]: t["speaker"] for t in fixture["session"]["turns"]}
    checked = check_items(fixture["model_response"], roles_by_turn)

    applied = db.apply_analysis(
        JOB_ID, result_key=f"results/{JOB_ID}.json", analyzer="stub", model="profile-fixture",
        prompt_version="profile", cache_hit=False, llm_calls=0,
        insufficient_evidence=checked.insufficient_evidence, items=_analysis_items(checked),
        reason="Profiling run.",
    )
    if not applied:
        raise RuntimeError("analysis result was not applied; is the job waiting for analysis?")

    result = get_result(JOB_ID, owner=OWNER, db=db)
    timeline = get_emotion_timeline(JOB_ID, owner=OWNER, db=db)
    output = {
        "checked": checked.to_dict(),
        "result": result.model_dump(mode="json", by_alias=True),
        "emotion_timeline": timeline.model_dump(mode="json", by_alias=True),
    }
    return json.dumps(output, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


# ---- main -------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--regenerate", action="store_true", help="rebuild the fixture from the fixed seed")
    parser.add_argument("--top", type=int, default=15, help="functions to list by cumulative time")
    parser.add_argument("--save-output", type=Path, help="also write the output JSON here, to diff later")
    args = parser.parse_args()

    fixture = load_fixture(args.regenerate)
    session = fixture["session"]
    response = fixture["model_response"]
    print(f"Input: {len(session['turns'])} turns, {len(response['findings'])} findings, "
          f"{len(response['follow_up_questions'])} questions (seed {fixture['seed']})")

    with tempfile.TemporaryDirectory(prefix="profile-analysis-") as tmp:
        # 1) Plain timing, without profiler overhead.
        db = prepare_db(fixture, Path(tmp) / "plain")
        started = time.perf_counter()
        plain_output = run_step(fixture, db)
        plain_seconds = time.perf_counter() - started

        # 2) The same step under cProfile, on a fresh database.
        db = prepare_db(fixture, Path(tmp) / "profiled")
        profiler = cProfile.Profile()
        started = time.perf_counter()
        profiler.enable()
        output = run_step(fixture, db)
        profiler.disable()
        profiled_seconds = time.perf_counter() - started

    if output != plain_output:
        raise SystemExit("The two runs produced different output; the step is not deterministic.")

    parsed = json.loads(output)
    print(f"Output: {len(parsed['checked']['findings'])} findings and "
          f"{len(parsed['checked']['follow_up_questions'])} questions kept, "
          f"{len(parsed['checked']['rejected'])} rejected, "
          f"{parsed['checked']['duplicates_removed']} duplicates removed, "
          f"{len(parsed['emotion_timeline']['points'])} timeline points")
    print(f"Total time: {plain_seconds:.3f} s (without profiler), {profiled_seconds:.3f} s (under cProfile)")

    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumulative").print_stats(args.top)
    print(f"\nTop {args.top} functions by cumulative time:")
    print(stream.getvalue().strip())

    if args.save_output:
        args.save_output.write_text(output + "\n", encoding="utf-8")
        print(f"\nOutput JSON written to {args.save_output}")
    print(f"\nOutput sha256: {hashlib.sha256(output.encode('utf-8')).hexdigest()}")


if __name__ == "__main__":
    main()
