"""Handles analysis.jobs messages: confirmed transcript -> checked analysis -> job.events."""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from datetime import UTC, datetime
from typing import Any

from shared import queues
from shared.analysis import AnalysisError, Analyzer, ExchangeTurn, build_exchanges
from shared.analysis_prompt import PROMPT_VERSION
from shared.citations import CheckedAnalysis, check_items
from shared.publisher import RabbitPublisher
from shared.storage import ObjectNotFound, Storage, StorageError

logger = logging.getLogger(__name__)

CACHE_PREFIX = "results/cache/"
ROLES = ("therapist", "client")


class AnalysisJobError(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def result_key(job_id: str) -> str:
    return f"results/{job_id}.json"


def analysis_cache_key(turns: list[dict[str, Any]], cache_identity: str) -> str:
    """sha256 of the confirmed turns (with roles) + analyzer identity (model, prompt, settings)."""
    canonical = json.dumps(
        [[t["turn_id"], t["speaker"], t["start"], t["end"], t["text"]] for t in turns],
        ensure_ascii=False, separators=(",", ":"),
    )
    digest = hashlib.sha256(f"{canonical}|{cache_identity}".encode()).hexdigest()
    return f"{CACHE_PREFIX}{digest}.json"


def parse_confirmed_turns(document: Any) -> list[dict[str, Any]]:
    turns = document.get("turns") if isinstance(document, dict) else None
    if not isinstance(turns, list) or not turns:
        raise AnalysisJobError("Confirmed transcript is invalid")
    parsed = []
    for turn in turns:
        try:
            item = {"turn_id": str(turn["turn_id"]), "speaker": turn["speaker"],
                    "start": float(turn["start"]), "end": float(turn["end"]), "text": str(turn["text"])}
        except (KeyError, TypeError, ValueError):
            raise AnalysisJobError("Confirmed transcript is invalid") from None
        if item["speaker"] not in ROLES:
            raise AnalysisJobError("Confirmed transcript has unconfirmed speaker roles")
        parsed.append(item)
    if not any(t["speaker"] == "client" for t in parsed):
        raise AnalysisJobError("Transcript has no client turns")
    return parsed


class AnalysisJobHandler:
    """Callable message handler. Counts LLM calls and cache hits since startup."""

    def __init__(self, storage: Storage, publisher: RabbitPublisher, analyzer: Analyzer) -> None:
        self._storage = storage
        self._publisher = publisher
        self._analyzer = analyzer
        self.llm_calls = 0
        self.cache_hits = 0

    def __call__(self, body: bytes) -> None:
        try:
            payload = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            payload = None
        job_id = payload.get("job_id") if isinstance(payload, dict) else None
        if not isinstance(job_id, str) or not job_id:
            logger.error("Dropping analysis message without a job_id")
            return

        try:
            self._process(job_id, payload.get("transcript_key"))
        except AnalysisError as exc:
            self.llm_calls += exc.calls
            logger.warning("Analysis job %s failed after %d LLM calls: %s", job_id, exc.calls, exc.reason)
            self._event(job_id, "failed", exc.reason, llm_calls=exc.calls)
        except AnalysisJobError as exc:
            logger.warning("Analysis job %s failed: %s", job_id, exc.reason)
            self._event(job_id, "failed", exc.reason)
        except StorageError as exc:
            logger.error("Analysis job %s failed: %s", job_id, exc)
            self._event(job_id, "failed", "Storage error while analyzing; please retry")
        except Exception as exc:
            logger.exception("Analysis job %s failed unexpectedly", job_id)
            self._event(job_id, "failed", f"Internal error while analyzing ({type(exc).__name__})")

    def _process(self, job_id: str, transcript_key: Any) -> None:
        try:
            job_id = str(uuid.UUID(job_id))
        except ValueError:
            raise AnalysisJobError("Invalid analysis job message") from None
        if not isinstance(transcript_key, str) or not transcript_key:
            raise AnalysisJobError("Invalid analysis job message")

        self._event(job_id, "running", "Analyzing the confirmed transcript.")
        try:
            document = self._storage.get_json(transcript_key)
        except ObjectNotFound:
            raise AnalysisJobError("Confirmed transcript not found in storage") from None
        except ValueError:
            raise AnalysisJobError("Confirmed transcript is invalid") from None
        turns = parse_confirmed_turns(document)

        identity = self._analyzer.cache_identity
        key = analysis_cache_key(turns, identity)
        checked = self._cached(key)
        cache_hit = checked is not None
        calls = 0
        if checked is None:
            exchanges = build_exchanges([ExchangeTurn(t["turn_id"], t["speaker"], t["text"]) for t in turns])
            output = self._analyzer.analyze(exchanges)
            calls = output.calls
            self.llm_calls += calls
            checked = check_items(output.to_dict(), {t["turn_id"]: t["speaker"] for t in turns})
            self._storage.put_json(key, {
                "cache_identity": identity,
                "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "analysis": checked.to_dict(),
            })
        else:
            self.cache_hits += 1

        output_key = result_key(job_id)
        self._storage.put_json(output_key, {
            "job_id": job_id,
            "analyzer": self._analyzer.name,
            "model": self._analyzer.model,
            "prompt_version": PROMPT_VERSION,
            "cache_identity": identity,
            "source": "cache" if cache_hit else "llm",
            "llm_calls": calls,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            **checked.to_dict(),
        })

        kept, rejected = len(checked.findings), len(checked.rejected)
        questions = len(checked.follow_up_questions)
        logger.info(
            "Job %s analyzed via %s: %d findings, %d questions kept, %d rejected, %d duplicates "
            "(llm_calls=%d cache_hits=%d)",
            job_id, "cache" if cache_hit else self._analyzer.name, kept, questions, rejected,
            checked.duplicates_removed, self.llm_calls, self.cache_hits,
        )
        reason = (f"{kept} findings and {questions} questions kept, "
                  f"{rejected} items rejected by the citation check"
                  f"{' (from cache)' if cache_hit else ''}.")
        self._event(job_id, "finished", reason, result_key=output_key, cache_hit=cache_hit,
                    analyzer=self._analyzer.name, llm_calls=calls)

    def _cached(self, key: str) -> CheckedAnalysis | None:
        if not self._storage.exists(key):
            return None
        try:
            return CheckedAnalysis.from_dict(self._storage.get_json(key)["analysis"])
        except (ValueError, KeyError, TypeError):
            logger.warning("Ignoring corrupt analysis cache entry %s", key)
            return None

    def _event(self, job_id: str, status: str, reason: str, **extra: Any) -> None:
        self._publisher.publish(
            queues.JOB_EVENTS,
            {"job_id": job_id, "stage": "analysis", "status": status, "reason": reason, **extra},
        )
