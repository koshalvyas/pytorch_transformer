# RNN Text Classifier — Design Document

**Project:** `pytorch-transformer`
**Version:** 1.0
**Methodology:** Agile (4 Sprints)
**Stack:** Python 3.10+, PyTorch, HuggingFace Datasets

---

## 1. Project Overview

A production-style, OOP-based bidirectional LSTM text classification system trained on the IMDb sentiment dataset. The project is organized into clean, single-responsibility classes following SOLID principles, with a modular pipeline separating data, model, training, and inference concerns.

**Goal:** Binary sentiment classification (Positive / Negative) on movie reviews.

---

## 2. Project Structure

```
pytorch-transformer/
│
├── docs/
│   └── design_document.md          ← This file
│
├── configs/
│   └── default.yaml                ← All hyperparameters (single source of truth)
│
├── src/
│   ├── __init__.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── vocabulary.py           ← Vocabulary class (token ↔ index mapping)
│   │   └── dataset.py              ← IMDbDataset class (load, tokenize, encode)
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   └── rnn_classifier.py       ← RNNClassifier class (Embedding + BiLSTM + FC)
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py              ← Trainer class (train loop, optimizer, scheduler)
│   │   └── evaluator.py            ← Evaluator class (metrics, confusion matrix)
│   │
│   └── utils/
│       ├── __init__.py
│       ├── config.py               ← Config dataclass (loads default.yaml)
│       └── logger.py               ← Logger utility (console + file logging)
│
├── tests/
│   ├── __init__.py
│   ├── test_vocabulary.py          ← Unit tests for Vocabulary
│   └── test_dataset.py             ← Unit tests for IMDbDataset
│
├── scripts/
│   └── train.py                    ← Entry point (wires all components)
│
├── requirements.txt
└── README.md
```

---

## 3. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                          train.py  (Entry Point)                │
│             Loads Config → Wires all components → Runs          │
└──────────────────────────────┬──────────────────────────────────┘
                               │
        ┌──────────────────────┼──────────────────────┐
        ▼                      ▼                      ▼
┌──────────────┐    ┌─────────────────┐    ┌──────────────────┐
│    Config    │    │   Vocabulary    │    │   RNNClassifier  │
│  (YAML I/O) │    │ (token ↔ index) │    │ Embed→LSTM→Linear│
└──────────────┘    └────────┬────────┘    └────────┬─────────┘
                             │                      │
                    ┌────────▼────────┐             │
                    │   IMDbDataset   │             │
                    │ (encode+collate)│             │
                    └────────┬────────┘             │
                             │                      │
                    ┌────────▼──────────────────────▼─────┐
                    │              Trainer                  │
                    │  (train loop, loss, backprop, save)  │
                    └────────────────┬─────────────────────┘
                                     │
                    ┌────────────────▼─────────────────────┐
                    │             Evaluator                 │
                    │  (accuracy, F1, confusion matrix)    │
                    └──────────────────────────────────────┘
```

---

## 4. Class Contracts

### 4.1 `Config` — `src/utils/config.py`
Loads `configs/default.yaml` into a typed Python dataclass.

| Attribute | Type | Default | Description |
|---|---|---|---|
| `max_vocab` | int | 20000 | Vocabulary size cap |
| `max_seq_len` | int | 256 | Max tokens per sequence |
| `embed_dim` | int | 128 | Embedding dimension |
| `hidden_dim` | int | 256 | LSTM hidden dimension |
| `n_layers` | int | 2 | LSTM layer count |
| `dropout` | float | 0.3 | Dropout probability |
| `batch_size` | int | 64 | Training batch size |
| `epochs` | int | 5 | Training epochs |
| `lr` | float | 1e-3 | Learning rate |
| `device` | str | auto | `cuda` / `cpu` |

**Methods:**
- `from_yaml(path) → Config` — static factory, reads YAML file
- `to_dict() → dict` — serializes config for logging

---

### 4.2 `Vocabulary` — `src/data/vocabulary.py`
Manages the token-to-index mapping.

**Attributes:** `token2idx`, `idx2token`, `max_size`

**Methods:**
| Method | Description |
|---|---|
| `build(texts, max_size)` | Builds vocab from a list of raw strings |
| `encode(text) → list[int]` | Tokenizes + maps tokens to indices |
| `decode(indices) → str` | Maps indices back to tokens |
| `save(path)` | Serializes vocab to JSON |
| `load(path)` | Loads vocab from JSON |
| `__len__()` | Returns vocab size |

**Special tokens:** `<pad>=0`, `<unk>=1`

---

### 4.3 `IMDbDataset` — `src/data/dataset.py`
Wraps HuggingFace IMDb dataset into a PyTorch `Dataset`.

**Constructor:** `IMDbDataset(split, vocab, max_seq_len)`

**Methods:**
| Method | Description |
|---|---|
| `__len__()` | Number of samples |
| `__getitem__(idx)` | Returns `(encoded_tensor, label_tensor)` |
| `collate_fn(batch)` | Static — pads batch to uniform length |
| `get_dataloader(batch_size, shuffle)` | Returns configured `DataLoader` |

---

### 4.4 `RNNClassifier` — `src/models/rnn_classifier.py`
The neural network model.

**Layers:** `Embedding → Dropout → BiLSTM → Dropout → Linear`

**Methods:**
| Method | Description |
|---|---|
| `forward(x) → logits` | Forward pass |
| `count_parameters() → int` | Returns trainable param count |
| `save(path)` | Saves model state dict |
| `load(path, device)` | Static — restores model from disk |

---

### 4.5 `Trainer` — `src/training/trainer.py`
Owns the training loop.

**Constructor:** `Trainer(model, optimizer, criterion, device, logger)`

**Methods:**
| Method | Description |
|---|---|
| `train_epoch(dataloader) → (loss, acc)` | Runs one training epoch |
| `fit(train_loader, val_loader, epochs)` | Full training run with validation |
| `save_checkpoint(path, epoch, metric)` | Saves best model checkpoint |

---

### 4.6 `Evaluator` — `src/training/evaluator.py`
Computes evaluation metrics independently from the training loop.

**Constructor:** `Evaluator(model, device)`

**Methods:**
| Method | Description |
|---|---|
| `evaluate(dataloader) → dict` | Returns `{loss, accuracy, f1, precision, recall}` |
| `confusion_matrix(dataloader)` | Prints confusion matrix to console |
| `predict(text, vocab) → (label, confidence)` | Single-sample inference |

---

### 4.7 `Logger` — `src/utils/logger.py`
Thin wrapper around Python's `logging` module.

**Methods:**
| Method | Description |
|---|---|
| `info(msg)` | Logs info level message |
| `warning(msg)` | Logs warning level |
| `log_metrics(epoch, metrics)` | Formats and logs epoch metrics row |
| `log_config(config)` | Logs all config values at startup |

---

## 5. Data Flow

```
Raw Text (str)
    │
    ▼  Vocabulary.encode()
Token IDs (list[int])  ──── truncate to max_seq_len
    │
    ▼  IMDbDataset.__getitem__()
Tensor (shape: [seq_len])
    │
    ▼  collate_fn()
Padded Batch Tensor (shape: [batch, max_seq_len])
    │
    ▼  RNNClassifier.forward()
Logits (shape: [batch, n_classes])
    │
    ▼  CrossEntropyLoss
Scalar Loss
```

---

## 6. Agile Sprint Plan

### Sprint 1 — Foundation (Files 1–4)
**Goal:** Project skeleton + configuration + logging
| # | File | Class | Key task |
|---|---|---|---|
| 1 | `configs/default.yaml` | — | Define all hyperparameters |
| 2 | `src/utils/config.py` | `Config` | YAML loader + dataclass |
| 3 | `src/utils/logger.py` | `Logger` | Logging setup |
| 4 | `src/__init__.py` + `src/utils/__init__.py` | — | Package init files |

**Sprint 1 Done Criteria:**
- `python -c "from src.utils.config import Config; c = Config.from_yaml('configs/default.yaml'); print(c)"` runs without error

---

### Sprint 2 — Data Pipeline (Files 5–7)
**Goal:** Vocabulary + Dataset + DataLoader
| # | File | Class | Key task |
|---|---|---|---|
| 5 | `src/data/vocabulary.py` | `Vocabulary` | Build vocab from texts, encode/decode |
| 6 | `src/data/dataset.py` | `IMDbDataset` | Load IMDb, encode, collate, DataLoader |
| 7 | `src/data/__init__.py` | — | Package init |

**Sprint 2 Done Criteria:**
- `Vocabulary` builds correctly from raw strings
- `IMDbDataset` returns `(tensor, label)` per item
- DataLoader batches are correctly padded

---

### Sprint 3 — Model + Training (Files 8–10)
**Goal:** Neural network + training/evaluation loop
| # | File | Class | Key task |
|---|---|---|---|
| 8 | `src/models/rnn_classifier.py` | `RNNClassifier` | Embedding → BiLSTM → Linear |
| 9 | `src/training/trainer.py` | `Trainer` | Train loop, gradient clipping, checkpointing |
| 10 | `src/training/evaluator.py` | `Evaluator` | Metrics, confusion matrix, inference |

**Sprint 3 Done Criteria:**
- Model forward pass produces correct output shape `[batch, 2]`
- Trainer runs one epoch without error
- Evaluator returns accuracy and F1

---

### Sprint 4 — Integration + Tests (Files 11–14)
**Goal:** Wire everything together + basic unit tests
| # | File | Purpose |
|---|---|---|
| 11 | `scripts/train.py` | Entry point: load config → build all objects → call `trainer.fit()` |
| 12 | `tests/test_vocabulary.py` | Unit tests: build, encode, decode, save/load |
| 13 | `tests/test_dataset.py` | Unit tests: item shape, label range, batch shape |
| 14 | `README.md` | Setup + run instructions |

**Sprint 4 Done Criteria:**
- `python scripts/train.py` runs full training end-to-end
- `python -m pytest tests/` passes all tests

---

## 7. File Creation Order Summary

| Sprint | File # | Path | Depends On |
|---|---|---|---|
| 1 | 1 | `configs/default.yaml` | Nothing |
| 1 | 2 | `src/utils/config.py` | File 1 |
| 1 | 3 | `src/utils/logger.py` | Nothing |
| 1 | 4 | `src/__init__.py`, all `__init__.py` stubs | Nothing |
| 2 | 5 | `src/data/vocabulary.py` | Nothing |
| 2 | 6 | `src/data/dataset.py` | File 5 |
| 3 | 7 | `src/models/rnn_classifier.py` | File 2 |
| 3 | 8 | `src/training/trainer.py` | Files 2, 3, 7 |
| 3 | 9 | `src/training/evaluator.py` | Files 2, 7 |
| 4 | 10 | `scripts/train.py` | All above |
| 4 | 11 | `tests/test_vocabulary.py` | File 5 |
| 4 | 12 | `tests/test_dataset.py` | Files 5, 6 |
| 4 | 13 | `README.md` | All above |

---

## 8. Design Principles Applied

| Principle | Where Applied |
|---|---|
| **Single Responsibility** | Each class owns exactly one concern (Vocab ≠ Dataset ≠ Model ≠ Trainer) |
| **Open/Closed** | `RNNClassifier` can be subclassed (e.g., `GRUClassifier`) without changing `Trainer` |
| **Dependency Injection** | `Trainer` receives `model`, `optimizer`, `logger` — never creates them internally |
| **Separation of Config** | All magic numbers live in `default.yaml`, zero hardcoding in class files |
| **Factory Methods** | `Config.from_yaml()`, `RNNClassifier.load()` — clean object construction |

---

## 9. Coding Conventions

- All classes use **type hints** on all methods
- All public methods have **docstrings** (one-liner minimum)
- File-level **module docstring** at top of every `.py` file
- Constants are `UPPER_SNAKE_CASE`, classes are `PascalCase`, methods are `snake_case`
- No hardcoded paths — all paths resolved relative to project root via `pathlib.Path`

