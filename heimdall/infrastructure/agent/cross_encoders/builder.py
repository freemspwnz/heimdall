from langchain_core.cross_encoders import BaseCrossEncoder

from heimdall.application.protocols import HttpClient, Logger

from ...settings import WorkerSettings
from .llamacpp import LlamaCppCrossEncoder
from .local import LocalCrossEncoder, load_cross_encoder


def build_cross_encoder(
    settings: WorkerSettings, http: HttpClient, logger: Logger
) -> BaseCrossEncoder:
    if settings.cross_encoder_type == "local":
        logger.debug(
            "building cross encoder, type: local, model: {}",
            settings.cross_encoder_model,
        )
        encoder = LocalCrossEncoder(
            model=load_cross_encoder(model_name=settings.cross_encoder_model),
            logger=logger,
        )
        encoder.score([("warmup", "warmup")])
        return encoder

    elif settings.cross_encoder_type == "llamacpp":
        logger.debug(
            "building cross encoder, type: llamacpp, model: {}",
            settings.cross_encoder_model,
        )
        return LlamaCppCrossEncoder(
            base_url=settings.cross_encoder_url,
            model=settings.cross_encoder_model,
            http=http,
            logger=logger,
        )

    else:
        raise ValueError(f"Unknown cross encoder type: {settings.cross_encoder_type}")
