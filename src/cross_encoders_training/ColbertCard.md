---
language: en
license: apache-2.0
library_name: sentence-transformers
base_model: {{base}}
model_name: {{model_id}}
source: https://github.com/xpmir/cross-encoders
paper: https://arxiv.org/abs/2610.31932
tags:
- sentence-transformers
- multi-vector
- colbert
- late-interaction
- modernbert
- information-retrieval
- reranking
datasets:
- msmarco
- cross-encoder/ettin-reranker-v1-data
pipeline_tag: feature-extraction
---

# {{short_name}}

[![Paper](https://img.shields.io/badge/Paper-Arxiv-red)](https://arxiv.org/abs/2610.31932)
[![Collection](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Collection-yellow)](https://huggingface.co/collections/xpmir/mice)
[![GitHub](https://img.shields.io/badge/GitHub-Code-blue)](https://github.com/xpmir/cross-encoders)

This is a [Multi-Vector Encoder](https://www.sbert.net/docs/multi_vector_encoder/usage/usage.html) (ColBERT) model based on ModernBERT (`{{base}}`), trained using the [sentence-transformers](https://www.SBERT.net) library. It maps inputs to sequences of 128-dimensional token-level vectors and scores them with late interaction (MaxSim / MeanMaxSim), useful for semantic search and retrieval.

This model serves as a ColBERT late-interaction baseline for the **MICE** research project ("*MICE to Meet You: From Re-ranking Only to End-to-End Retrieval*"), trained under matched experimental conditions with the Ettin reranker family.

## Model Details

### Model Description
- **Model Type:** Multi-Vector Encoder (ColBERT Late Interaction)
- **Base model:** [`{{base}}`](https://huggingface.co/{{base}})
- **Total Parameters:** {{total_parameters}}
- **Maximum Sequence Length:** 7999 tokens (trained with max query length 32, max document length 512)
- **Output Dimensionality:** 128 dimensions
- **Similarity Function:** MeanMaxSim
- **Supported Modality:** Text
- **Prompts:** `[Q] ` for queries, `[D] ` for documents
- **Masking:** Document punctuation skiplist masking
- **Training Dataset:** [`cross-encoder/ettin-reranker-v1-data`](https://huggingface.co/datasets/cross-encoder/ettin-reranker-v1-data)
- **Language:** English
- **License:** Apache 2.0

### Model Sources

- **Paper:** [MICE to Meet You: From Re-ranking Only to End-to-End Retrieval](https://arxiv.org/abs/2610.31932)
- **Collection:** [MICE Models on Hugging Face](https://huggingface.co/collections/xpmir/mice)
- **Documentation:** [Sentence Transformers Documentation](https://sbert.net)
- **Documentation:** [Multi-Vector Encoder Documentation](https://www.sbert.net/docs/multi_vector_encoder/usage/usage.html)
- **Repository:** [cross-encoders on GitHub](https://github.com/xpmir/cross-encoders)

### Full Model Architecture

```
MultiVectorEncoder(
  (0): Transformer({'transformer_task': 'feature-extraction', 'modality_config': {'text': {'method': 'forward', 'method_output_name': 'last_hidden_state'}}, 'module_output_name': 'token_embeddings', 'architecture': 'ModernBertModel'})
  (1): Dense({'in_features': 512, 'out_features': 128, 'bias': False, 'activation_function': 'torch.nn.modules.linear.Identity', 'module_input_name': 'token_embeddings', 'module_output_name': 'token_embeddings'})
  (2): MultiVectorMask({'skiplist_words': ['!', '"', '#', '$', '%', '&', "'", '(', ')', '*', '+', ',', '-', '.', '/', ':', ';', '<', '=', '>', '?', '@', '[', '\\', ']', '^', '_', '`', '{', '|', '}', '~'], 'skiplist_tasks': ['document'], 'keep_only_token_ids': None})
  (3): Normalize({'module_input_name': 'token_embeddings', 'module_output_name': 'token_embeddings'})
)
```

## Usage

### Direct Usage (Sentence Transformers)

Install the Sentence Transformers library:

```bash
pip install -U sentence-transformers
```

Load the model and compute late-interaction similarity scores:

```python
from sentence_transformers import MultiVectorEncoder

# Download from the 🤗 Hub
model = MultiVectorEncoder("{{model_id}}")

# Run inference: each input becomes a sequence of per-token vectors
queries = [
    'Which planet is known as the Red Planet?',
]
documents = [
    "Venus is often called Earth's twin because of its similar size and proximity.",
    'Mars, known for its reddish appearance, is often referred to as the Red Planet.',
    'Saturn, famous for its rings, is sometimes mistaken for the Red Planet.',
]

# Prompts [Q] and [D] are applied automatically by encode_query / encode_document
query_embeddings = model.encode_query(queries)
document_embeddings = model.encode_document(documents)
print(query_embeddings[0].shape, document_embeddings[0].shape)
# (num_query_tokens, 128) (num_document_tokens, 128)

# Get the MeanMaxSim similarity scores
similarities = model.similarity(query_embeddings, document_embeddings)
print(similarities.shape)
# [1, 3]
```

## Training Details

### Training Strategy & Loss
- **Distillation Teacher:** [`mixedbread-ai/mxbai-rerank-large-v2`](https://huggingface.co/mixedbread-ai/mxbai-rerank-large-v2)
- **Dataset:** [`cross-encoder/ettin-reranker-v1-data`](https://huggingface.co/datasets/cross-encoder/ettin-reranker-v1-data) (143M query-document pairs across 39 subsets)
- **Loss Function:** Pearson Correlation Loss:
  $$L = 1 - r(\text{student}, \text{teacher})$$
  where $r$ is the sample Pearson correlation coefficient computed across batch score pairs with numerical epsilon $\varepsilon = 10^{-6}$.
- **Hyperparameters:**
  - Batch size: 256
  - Learning rate: $3 \times 10^{-5}$
  - Warmup steps: 20,000
  - Regularization: No L2 regularization on biases and LayerNorm parameters
  - Query sequence length: 32 tokens
  - Document sequence length: 512 tokens

### Framework Versions
- Python: 3.12.12
- Sentence Transformers: 6.0.1
- Transformers: 5.8.1
- PyTorch: 2.11.0+cu126
- Accelerate: 1.13.0
- Datasets: 5.0.0
- Tokenizers: 0.22.2

## Citation

### BibTeX

```bibtex
@misc{morand2026micetomeetyou,
      title={MICE to Meet You: From Re-ranking Only to End-to-End Retrieval},
      author={Victor Morand and Yuxuan Zong and Mathias Vast and Josiane Mothe and Benjamin Piwowarski},
      year={2026},
      eprint={2610.31932},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2610.31932},
}

@inproceedings{khattab2020colbert,
      title={ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT},
      author={Khattab, Omar and Zaharia, Matei},
      booktitle={Proceedings of the 43rd International ACM SIGIR Conference on Research and Development in Information Retrieval},
      pages={39--48},
      year={2020}
}
```
