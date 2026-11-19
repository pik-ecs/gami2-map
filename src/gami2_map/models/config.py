"""Per-model settings for transformer_model.py, setfit_model.py and classical_model.py."""

# Search-space keys sampled on a log scale
TRANSFORMER_LOG_SCALE = frozenset({"learning_rate"})
SETFIT_LOG_SCALE = frozenset({"body_learning_rate"})
CLASSICAL_LOG_SCALE = frozenset({"C"})


TRANSFORMER = {
    "checkpoints": {
        "bert": {
            "checkpoint": "bert-base-uncased",
            "max_length": 512,
            "defaults": {
                "learning_rate": 2e-5,
                "weight_decay": 0.01,
                "warmup_ratio": 0.1,
                "batch_size": 16,
                # With early stopping, the most a fit trains for
                "epochs": 10,
            },
            "search_space": {"learning_rate": (1e-5, 5e-5)},
        },
        "scibert": {
            "checkpoint": "allenai/scibert_scivocab_uncased",
            "max_length": 512,
            "defaults": {
                "learning_rate": 2e-5,
                "weight_decay": 0.01,
                "warmup_ratio": 0.1,
                "batch_size": 16,
                # With early stopping, the most a fit trains for
                "epochs": 10,
            },
            "search_space": {"learning_rate": (1e-5, 5e-5)},
        },
        "bge-base": {
            "checkpoint": "BAAI/bge-base-en-v1.5",
            "max_length": 512,
            "defaults": {
                "learning_rate": 2e-5,
                "weight_decay": 0.01,
                "warmup_ratio": 0.1,
                "batch_size": 16,
                # With early stopping, the most a fit trains for
                "epochs": 10,
            },
            "search_space": {"learning_rate": (1e-5, 5e-5)},
        },
        "climatebert": {
            "checkpoint": "climatebert/distilroberta-base-climate-f",
            "max_length": 512,
            "defaults": {
                "learning_rate": 3e-5,
                "weight_decay": 0.1,
                "warmup_ratio": 0.06,
                "batch_size": 16,
                # With early stopping, the most a fit trains for
                "epochs": 10,
            },
            "search_space": {"learning_rate": (1e-5, 1e-4)},
        },
        # ModernBERT reads up to 8192 tokens; capped at 512 to match the other checkpoints
        "modernbert": {
            "checkpoint": "answerdotai/ModernBERT-base",
            "max_length": 512,
            # learning_rate, weight_decay and epochs follow the ModernBERT paper's GLUE fine-tuning
            # (Warner et al. 2024, Table 6: the most common choice across tasks; up to 10 epochs
            # with early stopping). It gives no batch size or warmup, so those match the others
            "defaults": {
                "learning_rate": 5e-5,
                "weight_decay": 5e-6,
                "warmup_ratio": 0.1,
                "batch_size": 16,
                # With early stopping, the most a fit trains for
                "epochs": 10,
            },
            # The learning rates the ModernBERT paper swept for fine-tuning
            "search_space": {"learning_rate": [1e-5, 3e-5, 5e-5, 8e-5]},
        },
    },
    # Weights the cross-entropy loss so the rare include class counts as much as exclude
    "class_weight": "balanced",
    "early_stopping_patience": None,
    "prune_from_epoch": None,
    # With pruning: how many trials finish before any can be pruned, so the median has
    # something to go on
    "prune_startup_trials": 5,
    # Optuna trials when --trials isn't given
    "default_trials": 20,
    # How tuning scores each trial when --split isn't given: "holdout" or "cv<n>"
    "default_split": "holdout",
}


# SetFit fine-tunes every embedder the same way, so the settings are shared and only the embedding model changes with --model
SETFIT = {
    "checkpoints": {
        # 384: the length mpnet was trained on (its own max_seq_length)
        "mpnet": {
            "checkpoint": "sentence-transformers/all-mpnet-base-v2",
            "max_length": 384,
        },
        # SPECTER: SciBERT trained on scientific papers (title + abstract); 512 is its own
        # max_seq_length
        "allenai-specter": {
            "checkpoint": "sentence-transformers/allenai-specter",
            "max_length": 512,
        },
        # BGE: a strong general-purpose embedder, same size as mpnet; 512 is its own
        # max_seq_length. Its query instruction is for retrieval only, so none is added
        "bge-base": {
            "checkpoint": "BAAI/bge-base-en-v1.5",
            "max_length": 512,
        },
    },
    # For the logistic regression head: weights includes up so the rare class isn't ignored
    # at the 0.5 threshold (as for CLASSICAL)
    "class_weight": "balanced",
    # Optuna trials when --trials isn't given
    "default_trials": 20,
    # How tuning scores each trial when --split isn't given: "holdout" or "cv<n>"
    "default_split": "holdout",
    "defaults": {
        "body_learning_rate": 2e-5,
        "num_iterations": 20,  # contrastive pairs generated per training example
        "batch_size": 16,
        "epochs": 1,
    },
    "search_space": {
        "body_learning_rate": (1e-6, 1e-4),
        "num_iterations": [10, 20, 40],
        "batch_size": [8, 16, 32],
        "epochs": (1, 3),
    },
}


# A logistic regression or linear SVM on bag-of-words (tfidf, count) or frozen sentence
# embeddings. --model picks both as <classifier>-<features>, e.g. logreg-tfidf, svm-mpnet.
# C is tuned for every model; binary, ngram_max and min_df too for tfidf / count
CLASSICAL = {
    "vectorizers": ["tfidf", "count"],
    "embedders": {
        "mpnet": {
            "checkpoint": "sentence-transformers/all-mpnet-base-v2",
            "max_length": 384,
        },
        # SPECTER: SciBERT trained on scientific papers (title + abstract)
        "allenai-specter": {
            "checkpoint": "sentence-transformers/allenai-specter",
            "max_length": 512,
        },
        # BGE: a strong general-purpose embedder (no query instruction: that is for retrieval)
        "bge-base": {
            "checkpoint": "BAAI/bge-base-en-v1.5",
            "max_length": 512,
        },
        # Averages word vectors over the whole text: no max_length
        "glove": {
            "checkpoint": "sentence-transformers/average_word_embeddings_glove.6B.300d"
        },
    },
    "classifiers": {
        "logreg": {"defaults": {"C": 1.0}, "search_space": {"C": (1e-3, 1e2)}},
        "svm": {"defaults": {"C": 1.0}, "search_space": {"C": (1e-3, 1e1)}},
    },
    "vectorizer": {
        "defaults": {
            "binary": False,
            "ngram_max": 2,
            "min_df": 5,
        },
        "search_space": {
            "binary": [True, False],
            "ngram_max": (1, 3),
            "min_df": (1, 10),
        },
    },
    "class_weight": "balanced",
    # Optuna trials when --trials isn't given
    "default_trials": 30,
    # How tuning scores each trial when --split isn't given: each trial on 5 folds, cheap
    # since classical models train in seconds
    "default_split": "cv5",
}
