"""Torch-free dataset key dictionaries and aggregation definitions.

Single source of truth shared by `tests.py` (which wires Datamaestro/xpmir
evaluation builders) and host-side analysis scripts like `results_table.py`.
"""

from __future__ import annotations

INDOMAIN_KEYS: dict[str, str] = {
    "msmarco_dev": "com.microsoft.msmarco.passage.dev.small",
    "trec2019": "com.microsoft.msmarco.passage.trec2019.judged",
    "trec2020": "com.microsoft.msmarco.passage.trec2020.judged",
}

BEIR_KEYS: dict[str, str] = {
    "scifact": "org.beir.scifact.test",
    "touche": "org.beir.webis.touche2020.v2",
    "fiqa": "org.beir.fiqa.test",
    "nfcorpus": "org.beir.nfcorpus.test",
    "arguana": "org.beir.arguana",
    "climate_fever": "org.beir.climate.fever",
    "dbpedia": "org.beir.dbpedia.entity.test",
    "fever": "org.beir.fever.test",
    "hotpotqa": "org.beir.hotpotqa.test",
    "nq": "org.beir.nq",
    "quora": "org.beir.quora.test",
    "scidocs": "org.beir.scidocs",
    "trec_covid": "org.beir.trec.covid",
}

BEIR13_DECONTAMINATED_KEYS: dict[str, str] = {
    "arguana_decontaminated": "ai.lighton.beir_decontaminated.arguana.test",
    "climate_fever_decontaminated": "ai.lighton.beir_decontaminated.climate_fever.test",
    "dbpedia_decontaminated": "ai.lighton.beir_decontaminated.dbpedia_entity.test",
    "fever_decontaminated": "ai.lighton.beir_decontaminated.fever.test",
    "fiqa_decontaminated": "ai.lighton.beir_decontaminated.fiqa.test",
    "hotpotqa_decontaminated": "ai.lighton.beir_decontaminated.hotpotqa.test",
    "nfcorpus_decontaminated": "ai.lighton.beir_decontaminated.nfcorpus.test",
    "nq_decontaminated": "ai.lighton.beir_decontaminated.nq.test",
    "quora_decontaminated": "ai.lighton.beir_decontaminated.quora.test",
    "scidocs_decontaminated": "ai.lighton.beir_decontaminated.scidocs.test",
    "scifact_decontaminated": "ai.lighton.beir_decontaminated.scifact.test",
    "touche_decontaminated": "ai.lighton.beir_decontaminated.webis_touche2020.test",
    "trec_covid_decontaminated": "ai.lighton.beir_decontaminated.trec_covid.test",
}

LOTTE_KEYS: dict[str, str] = {
    "lotte_writing": "edu.stanford.lotte.writing.test.search",
    "lotte_recreation": "edu.stanford.lotte.recreation.test.search",
    "lotte_science": "edu.stanford.lotte.science.test.search",
    "lotte_technology": "edu.stanford.lotte.technology.test.search",
    "lotte_lifestyle": "edu.stanford.lotte.lifestyle.test.search",
}

NANO_BEIR_IDS: list[str] = [
    "arguana",
    "climate-fever",
    "dbpedia-entity",
    "fever",
    "fiqa",
    "hotpotqa",
    "msmarco",
    "nfcorpus",
    "nq",
    "quora",
    "scidocs",
    "scifact",
    "webis-touche2020",
]

NANO_BEIR_KEYS: dict[str, str] = {
    f"nano_{name}": f"co.huggingface.nano-beir.{name}" for name in NANO_BEIR_IDS
}

LIMIT_KEYS: dict[str, str] = {
    "limit": "co.huggingface.limit",
    "limit_small": "co.huggingface.limit_small",
}

ROBUST04_KEYS: dict[str, str] = {
    "robust04": "gov.nist.trec.adhoc.robust.2004.withstore",
}

# (canonical_name, member_keys_or_sub_aggs, display_name, aliases)
AGGREGATION_SPECS: list[tuple[str, list[str], str, list[str]]] = [
    ("in_domain", list(INDOMAIN_KEYS.keys()), "In Domain", []),
    ("beir13", list(BEIR_KEYS.keys()), "BEIR13", []),
    (
        "beir13_decontaminated",
        list(BEIR13_DECONTAMINATED_KEYS.keys()),
        "BEIR13 Decontaminated",
        [],
    ),
    ("lotte", list(LOTTE_KEYS.keys()), "Lotte-S", ["lotte_search", "lotte-search"]),
    ("nano_beir", list(NANO_BEIR_KEYS.keys()), "Nano BEIR", []),
    ("limit", list(LIMIT_KEYS.keys()), "LIMIT", []),
    ("robust04", ["robust04"], "Robust04", []),
    (
        "minified",
        ["msmarco_dev", "trec2019", "trec2020", "scifact", "touche", "fiqa", "nfcorpus"],
        "minified",
        [],
    ),
    ("paper", ["in_domain", "beir13", "robust04", "lotte"], "Paper Tests", []),
    ("all_datasets", ["beir13", "in_domain", "robust04", "lotte"], "All Datasets", []),
]
