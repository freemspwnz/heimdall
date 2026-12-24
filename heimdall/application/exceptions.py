class EmbeddingsUnavailable(Exception):
    pass


class CrossEncoderUnavailable(Exception):
    pass


class IngestError(Exception):
    pass


class KnowledgeUnavailable(Exception):
    pass


class HttpError(Exception):
    pass


class UnknownRun(Exception):
    pass


class RunNotWaiting(Exception):
    pass
