"""API contracts (Pydantic): what clients send and receive. They are also the OpenAPI schema in /docs."""

from datetime import UTC, datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class JobStatus(str, Enum):
    PENDING = "PENDING"                    # queued, waiting for a worker
    RUNNING = "RUNNING"                    # a worker is running the graph
    WAITING_APPROVAL = "WAITING_APPROVAL"  # paused by the HITL node, state saved in Redis
    DONE = "DONE"                          # finished (approved or not critical)
    REJECTED = "REJECTED"                  # the reviewer rejected the execution: nothing was run
    FAILED = "FAILED"                      # an exception or a timeout: the error is in `error`


FINAL_STATUSES = {JobStatus.DONE, JobStatus.REJECTED, JobStatus.FAILED}


class TaskRequest(BaseModel):
    task: str = Field(min_length=5, max_length=2000, description="Request for the multi-agent system",
                      examples=["Compará SoundMax Pro y AudioZen X: sentimiento, precio promedio y recomendación"])
    deliver_to: str | None = Field(
        default=None, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
        description="Email to send the report to. Sending is a side effect: it always needs human approval")
    conversation_id: str | None = Field(
        default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$",
        description="Continue an existing conversation (follow-up questions). Omit it to start a new one")


class TaskCreated(BaseModel):
    job_id: str
    conversation_id: str
    status: JobStatus
    status_url: str = Field(description="Poll this URL until the status is DONE, REJECTED or FAILED")


class RiskAssessment(BaseModel):
    """Output of the risk node: decides whether the task needs approval before running."""

    critical: bool
    reasons: list[str] = []
    products: list[str] = []
    estimated_llm_calls: int
    estimated_cost_usd: float
    needs_delivery_approval: bool = False


class ApprovalRequest(BaseModel):
    """What the reviewer sees while the job is in WAITING_APPROVAL (the value passed to interrupt())."""

    stage: Literal["execution", "delivery"]
    job_id: str | None = None
    question: str
    reasons: list[str] = []
    estimated_cost_usd: float | None = None
    draft: str | None = Field(default=None, description="Report to be sent (delivery stage)")
    deliver_to: str | None = None


class ApprovalDecision(BaseModel):
    """Body of POST /tasks/{job_id}/approve. It is the value interrupt() returns when the graph resumes."""

    approved: bool
    reviewer: str = Field(min_length=1, max_length=100, description="Who decides (kept for auditing)")
    comment: str | None = Field(default=None, max_length=1000)


class ApprovalRecord(ApprovalDecision):
    stage: Literal["execution", "delivery"]
    job_id: str | None = None
    decided_at: str = Field(default_factory=now_iso)


class ProductSummary(BaseModel):
    product: str
    avg_rating: float | None = None
    sentiment_score: float | None = None
    avg_price: float | None = None
    best_store: str | None = None


class TaskResult(BaseModel):
    final_answer: str | None = None
    flow: list[str] = Field(default=[], description="Agents chosen by the supervisor, in order")
    products: list[ProductSummary] = []
    sources: list[str] = Field(default=[], description="Documentation fragments the answer cites ([n] in the text)")
    delivered_to: str | None = None


class JobView(BaseModel):
    """Body of GET /tasks/{job_id}: the job record stored in Redis."""

    job_id: str
    conversation_id: str | None = None
    status: JobStatus
    task: str
    deliver_to: str | None = None
    created_at: str
    updated_at: str
    started_at: str | None = None
    finished_at: str | None = None
    run_seconds: float = Field(default=0, description="Time spent running the graph (all attempts, no waits)")
    risk: RiskAssessment | None = None
    approval_request: ApprovalRequest | None = None
    approvals: list[ApprovalRecord] = []
    result: TaskResult | None = None
    error: str | None = None
    trace_ids: list[str] = Field(default=[], description="Phoenix trace of each run (start and every resume)")


class ConversationTurn(BaseModel):
    job_id: str | None = None
    question: str
    answer: str | None = None
    at: str | None = None


class ConversationView(BaseModel):
    """Body of GET /conversations/{id}: read from the LangGraph checkpoint (it survives restarts)."""

    conversation_id: str
    turns: list[ConversationTurn] = []
    approvals: list[ApprovalRecord] = []
    active_job_id: str | None = Field(default=None, description="Job running on this conversation right now")
    next: list[str] = Field(default=[], description="Pending graph nodes (an approval waiting, for example)")
