"""Самостоятельный эксперимент без входов и выходов SFT."""

from kedro.pipeline import node, pipeline

from src.nodes.pretrain_encoder import pretrain_encoder_node


def create_pipeline():
    return pipeline(
        [
            node(
                pretrain_encoder_node,
                ["params:pretrain_encoder", "params:model", "params:paths", "params:data"],
                "encoder_report",
                name="pretrain_whisper_encoder",
            )
        ]
    )
