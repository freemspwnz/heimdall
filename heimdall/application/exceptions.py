class HeimdallError(Exception):
    """The base exception for Heimdall."""


class EmbeddingsUnavailable(HeimdallError):
    """The embeddings are unavailable."""


class CrossEncoderUnavailable(HeimdallError):
    """The cross encoder is unavailable."""


class IngestError(HeimdallError):
    """The ingestion failed."""


class KnowledgeUnavailable(HeimdallError):
    """The knowledge is unavailable."""


class HttpError(HeimdallError):
    """The HTTP request failed."""


class UnknownRun(HeimdallError):
    """The run is unknown."""


class RunNotWaiting(HeimdallError):
    """The run is not waiting for a task."""


class TaskExpired(HeimdallError):
    """The worker took a task after its start deadline."""


class QueueManagerUnavailable(HeimdallError):
    """The queue manager or its result backend did not answer."""

    def __init__(
        self, message: str = "The queue manager or its result backend did not answer."
    ) -> None:
        super().__init__(message)
