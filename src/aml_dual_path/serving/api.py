"""FastAPI real-time scoring & SAR investigation service for the AML Dual-Path stack.

Exposes:
- ``GET /health``: readiness probe reporting model feature count, state backend (redis/memory),
  SHAP status, and SAR queue size.
- ``POST /score``: scores one transaction with M1 LightGBM, applies the escalation router,
  attaches top-k TreeSHAP feature contributions, and persists escalated alerts to SQLite SAR.
- ``GET /sar/cases`` & ``GET /sar/stats``: analyst SAR queue query endpoints with SHAP context.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

from aml_dual_path.serving.contracts import SarCase, SarStore, TransactionEvent
from aml_dual_path.serving.fast_path import M1FastPathScorer, load_m1_metadata
from aml_dual_path.serving.redis_state_store import create_state_store
from aml_dual_path.serving.router import DualPathEscalationRouter, RouterConfig
from aml_dual_path.serving.sar_store import SqliteSarStore
from aml_dual_path.serving.shap_explainer import M1ShapExplainer


class ScoreRequest(BaseModel):
    """Typed transaction scoring request mirroring :class:`TransactionEvent`."""

    tx_id: int
    timestamp_epoch: int
    from_bank: str | int
    from_account: str
    to_bank: str | int
    to_account: str
    amount_received: float
    receiving_currency: str
    amount_paid: float
    payment_currency: str
    payment_format: str
    is_laundering: int | None = None
    pattern_bucket: str | None = None
    include_shap: bool = True
    top_k_shap: int = Field(default=5, ge=1, le=20)

    def to_event(self) -> TransactionEvent:
        return TransactionEvent(
            tx_id=self.tx_id,
            timestamp_epoch=self.timestamp_epoch,
            from_bank=self.from_bank,
            from_account=self.from_account,
            to_bank=self.to_bank,
            to_account=self.to_account,
            amount_received=self.amount_received,
            receiving_currency=self.receiving_currency,
            amount_paid=self.amount_paid,
            payment_currency=self.payment_currency,
            payment_format=self.payment_format,
            is_laundering=self.is_laundering,
            pattern_bucket=self.pattern_bucket,
        )


class ShapItemResponse(BaseModel):
    feature: str
    value: float
    shap_value: float


class ScoreResponse(BaseModel):
    tx_id: int
    timestamp_epoch: int
    m1_score: float
    escalated: bool
    escalation_reason: str
    feature_ms: float
    inference_ms: float
    shap_ms: float | None = None
    total_ms: float
    state_backend: str
    sar_case_written: bool
    shap_base_value: float | None = None
    shap_top_features: list[ShapItemResponse] | None = None


class SarCaseResponse(BaseModel):
    tx_id: int
    timestamp_epoch: int
    from_account: str
    to_account: str
    amount_paid: float
    payment_format: str
    m1_score: float
    m3_score: float | None
    fused_score: float
    escalation_reason: str
    status: str
    pattern_bucket: str | None
    shap_top_features: list[ShapItemResponse] | None = None


class HealthResponse(BaseModel):
    status: str
    model_features: int
    state_backend: str
    shap_enabled: bool
    events_seen: int
    sar_cases: int


def _sar_case_to_response(case: SarCase) -> SarCaseResponse:
    shap_items = (
        [ShapItemResponse(**item) for item in case.shap_top_features]
        if case.shap_top_features is not None
        else None
    )
    return SarCaseResponse(
        tx_id=case.tx_id,
        timestamp_epoch=case.timestamp_epoch,
        from_account=case.from_account,
        to_account=case.to_account,
        amount_paid=case.amount_paid,
        payment_format=case.payment_format,
        m1_score=case.m1_score,
        m3_score=case.m3_score,
        fused_score=case.fused_score,
        escalation_reason=case.escalation_reason,
        status=case.status,
        pattern_bucket=case.pattern_bucket,
        shap_top_features=shap_items,
    )


def create_app(
    scorer: M1FastPathScorer,
    router: DualPathEscalationRouter,
    sar_store: SarStore,
    explainer: M1ShapExplainer | None = None,
    state_backend: str = "memory",
) -> FastAPI:
    """Create the FastAPI application with injected scoring, routing, SHAP, and SAR dependencies."""
    app = FastAPI(title="AML Dual-Path Fast-Path Scoring API", version="1.0.0")

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        stats = sar_store.stats()
        return HealthResponse(
            status="ok",
            model_features=len(scorer.meta.features),
            state_backend=state_backend,
            shap_enabled=explainer is not None,
            events_seen=scorer.state.events_seen,
            sar_cases=int(stats["total_cases"]),
        )

    @app.post("/score", response_model=ScoreResponse)
    def score(req: ScoreRequest) -> ScoreResponse:
        event = req.to_event()
        m1_score, struct, vec, feat_ms, inf_ms = scorer.score_event_with_vector(event)
        escalated, reason = router.should_escalate(m1_score, struct)

        shap_ms: float | None = None
        shap_base: float | None = None
        shap_dicts: list[dict[str, float | str]] | None = None
        if req.include_shap and explainer is not None:
            exp = explainer.explain_vector(vec, top_k=req.top_k_shap)
            shap_ms = round(exp.shap_ms, 4)
            shap_base = round(exp.base_value, 6)
            shap_dicts = exp.top_features_as_dicts()

        sar_written = False
        if escalated or m1_score >= router.config.sar_alert_threshold:
            sar_store.upsert(
                SarCase(
                    tx_id=event.tx_id,
                    timestamp_epoch=event.timestamp_epoch,
                    from_account=event.from_account,
                    to_account=event.to_account,
                    amount_paid=float(event.amount_paid),
                    payment_format=event.payment_format,
                    m1_score=m1_score,
                    m3_score=None,
                    fused_score=m1_score,
                    escalation_reason=reason,
                    pattern_bucket=event.pattern_bucket,
                    shap_top_features=shap_dicts,
                )
            )
            sar_written = True

        total_ms = feat_ms + inf_ms + (shap_ms or 0.0)
        return ScoreResponse(
            tx_id=event.tx_id,
            timestamp_epoch=event.timestamp_epoch,
            m1_score=m1_score,
            escalated=escalated,
            escalation_reason=reason,
            feature_ms=round(feat_ms, 4),
            inference_ms=round(inf_ms, 4),
            shap_ms=shap_ms,
            total_ms=round(total_ms, 4),
            state_backend=state_backend,
            sar_case_written=sar_written,
            shap_base_value=shap_base,
            shap_top_features=[ShapItemResponse(**d) for d in shap_dicts] if shap_dicts else None,
        )

    @app.get("/sar/cases", response_model=list[SarCaseResponse])
    def list_sar_cases(
        limit: int = Query(default=50, ge=1, le=500),
        min_score: float = Query(default=0.0, ge=0.0, le=1.0),
    ) -> list[SarCaseResponse]:
        return [
            _sar_case_to_response(c) for c in sar_store.list_cases(limit=limit, min_score=min_score)
        ]

    @app.get("/sar/stats")
    def sar_stats() -> dict[str, Any]:
        return sar_store.stats()

    return app


def create_default_app() -> FastAPI:
    """Environment-configured FastAPI factory for ``uvicorn --factory`` and Docker Compose."""
    models_dir = Path(os.environ.get("AML_MODEL_DIR", "data/processed/HI-Small/models"))
    booster_path = models_dir / "m1_booster.txt"
    meta_path = models_dir / "m1_booster.meta.json"
    sar_db = Path(os.environ.get("AML_SAR_DB_PATH", "reports/phase4/sar_queue_api.sqlite"))
    redis_url = os.environ.get("REDIS_URL")

    meta = load_m1_metadata(meta_path)
    state_store, backend = create_state_store(meta.features, meta.cat_maps, redis_url=redis_url)
    scorer = M1FastPathScorer(booster_path, meta_path, num_threads=1, state_store=state_store)
    threshold = float(os.environ.get("AML_M1_THRESHOLD", str(meta.fpr_1pct_threshold)))
    router = DualPathEscalationRouter(
        RouterConfig(policy="topk", m1_threshold=threshold, sar_alert_threshold=threshold)
    )
    explainer = M1ShapExplainer(scorer.booster, meta.features, best_iteration=meta.best_iteration)
    return create_app(
        scorer=scorer,
        router=router,
        sar_store=SqliteSarStore(sar_db),
        explainer=explainer,
        state_backend=backend,
    )
