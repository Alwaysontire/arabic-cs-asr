"""synthesis: text_corpus -> cs_text -> synth_raw -> synth_dataset (+ отчёт)

    load_corpus ─> make_cs_text ─┐
    asr_dataset ─> select_prompts ┴> synthesize ─> roundtrip ─> synth_report

Стадии дорогие и независимые по ресурсам (LLM / TTS-сервер / GPU-судья),
поэтому каждая пишет результат на диск и запускается отдельно:
    kedro run --pipeline synthesis --from-nodes synthesize
    kedro run --pipeline synthesis --tags llm
"""

from __future__ import annotations
from kedro.pipeline import Pipeline, node, pipeline

from src.nodes.reporting import synth_report_node
from src.nodes.synthesis import (
    load_corpus_node,
    make_cs_text_node,
    roundtrip_node,
    select_prompts_node,
    synthesize_node,
)


def create_pipeline(**kwargs) -> Pipeline:
    """Собирает пайплайн синтетики"""

    return pipeline([
        node(
            load_corpus_node,
            inputs="params:synthesis",
            outputs="text_corpus",
            name="load_corpus",
            tags=["corpus"],
        ),
        node(
            make_cs_text_node,
            inputs=["text_corpus", "params:synthesis", "params:text"],
            outputs="cs_text",
            name="make_cs_text",
            tags=["llm"],
        ),
        node(
            select_prompts_node,
            inputs=["asr_dataset_optional", "params:synthesis"],
            outputs="speaker_prompts",
            name="select_prompts",
            tags=["tts"],
        ),
        node(
            synthesize_node,
            inputs=["cs_text", "speaker_prompts", "params:synthesis"],
            outputs="synth_raw",
            name="synthesize",
            tags=["tts"],
        ),
        node(
            roundtrip_node,
            inputs=["synth_raw", "params:synthesis", "params:text"],
            outputs=["synth_scored", "synth_dataset", "synth_stats"],
            name="roundtrip",
            tags=["roundtrip", "gpu"],
        ),
        node(
            synth_report_node,
            inputs=["synth_scored", "synth_stats", "params:reporting"],
            outputs="synth_report",
            name="synth_report",
            tags=["report"],
        ),
    ])
