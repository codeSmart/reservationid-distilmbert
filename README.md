---
pipeline_tag: text-classification
license: cc-by-nc-4.0
language:
- en
- es
- fr
base_model: distilbert-base-multilingual-cased
---

# reservationID-intent (DistilBERT multilingual)

A fine-tuned [`distilbert-base-multilingual-cased`](https://huggingface.co/distilbert-base-multilingual-cased) model that reads a message and tells you whether it **contains a reservation ID**.

It is a binary text classifier. A typical use is routing in a support chatbot: if a guest's message already includes a reservation ID, skip asking for it and go straight to lookup; if not, ask for it.

> **Model weights are not in this GitHub repo.** This repo holds the model's configuration and tokenizer files. The trained weights are on Hugging Face at [`codesmart20/reservationid-distilmbert`](https://huggingface.co/codesmart20/reservationid-distilmbert). The examples below load the full model from there.

## Labels

| id | label | meaning |
|----|-------|---------|
| 0 | `NO_RES_ID` | The message does not contain a reservation ID |
| 1 | `HAS_RES_ID` | The message contains a reservation ID |

The model says whether an ID is present. It does not extract or return the ID itself.

## Quick start

Install the dependencies:

```bash
pip install transformers torch
```

### With a pipeline

```python
from transformers import pipeline

clf = pipeline("text-classification", model="codesmart20/reservationid-distilmbert")

print(clf("Hi, my booking is HMX4K29QZ and I need to change the dates"))
# e.g. [{'label': 'HAS_RES_ID', 'score': ...}]

print(clf("Can I bring my dog to the apartment?"))
# e.g. [{'label': 'NO_RES_ID', 'score': ...}]
```

### With AutoModel (batching, probabilities, custom threshold)

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_id = "codesmart20/reservationid-distilmbert"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id).eval()

messages = [
    "Mi número de reserva es HMX4K29QZ",
    "Bonjour, à quelle heure est le check-in ?",
]

inputs = tokenizer(messages, padding=True, truncation=True, max_length=512, return_tensors="pt")
with torch.no_grad():
    probs = model(**inputs).logits.softmax(dim=-1)

has_id = probs[:, model.config.label2id["HAS_RES_ID"]]
for msg, p in zip(messages, has_id):
    print(f"{p:.3f}  {msg}")
```

Using the `HAS_RES_ID` probability directly lets you pick your own threshold, for example a higher one if a false "has ID" is more costly than asking the user again.

### Using the files in this repo

If you clone this repo, download the weights file from the Hugging Face repo into the same folder, then load it locally:

```python
from transformers import pipeline

clf = pipeline("text-classification", model="./reservationid-distilmbert")
```

If the Hugging Face repo is private, run `huggingface-cli login` first.

## Model details

| | |
|---|---|
| Base model | `distilbert-base-multilingual-cased` |
| Architecture | `DistilBertForSequenceClassification` |
| Task | Single-label (binary) sequence classification |
| Layers / heads | 6 transformer layers, 12 attention heads |
| Hidden size / FFN size | 768 / 3072 |
| Activation | GELU |
| Classifier dropout | 0.2 |
| Max input length | 512 tokens |
| Tokenizer | Cased WordPiece, 119,547-token multilingual vocab (no lowercasing) |
| Precision | float32 |
| Saved with | `transformers` 4.55.4 |
| Languages | English, Spanish, French |

The tokenizer is cased, so capitalization in IDs is kept as typed.

## Files in this repo

| File | What it is |
|---|---|
| `config.json` | Model architecture and the label mapping (`NO_RES_ID`, `HAS_RES_ID`) |
| `tokenizer.json` | Fast tokenizer definition (WordPiece vocab, normalizer, special-token template) |
| `tokenizer_config.json` | Tokenizer settings (`DistilBertTokenizer`, cased, max length 512) |
| `special_tokens_map.json` | Special tokens: `[CLS]`, `[SEP]`, `[PAD]`, `[MASK]`, `[UNK]` |
| `vocab.txt` | WordPiece vocabulary (119,547 tokens) |
| `.gitattributes` | Git LFS rules inherited from Hugging Face for large binary files |
| `README.md` | This file |

## Training and evaluation

Details on the training data, procedure and evaluation results are to be added.

## Limitations

- **Presence, not extraction.** The model classifies the whole message. To pull out the actual ID, pair it with a pattern match or a token-classification model.
- **Languages.** It is intended for English, Spanish and French. The multilingual base model knows many more languages, but behavior on other languages has not been documented.
- **Input length.** Messages longer than 512 tokens are truncated, so an ID near the end of a very long message could be missed.
- **ID formats.** The model learns what reservation IDs looked like in its training data. Formats it hasn't seen, or other codes that look similar (order numbers, phone numbers, promo codes), may be misclassified. Test on your own traffic before relying on it.
- **License.** Released under CC BY-NC 4.0, which does not allow commercial use.

## License

[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
