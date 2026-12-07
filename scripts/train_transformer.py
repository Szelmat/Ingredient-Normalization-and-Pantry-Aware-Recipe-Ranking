"""Fine-tunes a pretrained transformer on TASTEset (with the label corrections) for ingredient entity extraction.
Run from the project root: python -m scripts.train_transformer [--per_device_train_batch_size 8] [--use_cpu True]
[--per_label True]
Every TrainingArguments option works on the command line, e.g. --gradient_accumulation_steps 2 if GPU memory
runs short, or --num_train_epochs 1 --max_steps 20 --output_dir <dir> for a smoke test.

1. Model selection, by 5-fold cross-validation on TASTEset's 1,000 recipes, split by recipe into folds of 200.
   Every combination of a base model (transformer_extractor.BASE_MODELS: DistilBERT, MiniLM) and a training-data
   configuration is compared. The configurations are TASTEset as it is, and TASTEset plus an abbreviated copy of
   every line with a unit written in full ("2 cups" -> "2 c.", see transformer_extractor.abbreviate_units).
   For each combination, each fold is the dev set once, while a fresh model trains on the other four for
   --num_train_epochs epochs. After every epoch it is scored on the dev fold as it is and on its abbreviated
   copy, since the corpus abbreviates units that TASTEset writes out. The base model, configuration and number
   of epochs with the best selection score are chosen: the mean of the two dev F1 scores over all types,
   averaged over the folds. Both base models use the same training arguments.
2. The final model: a fresh model of the chosen base model, trained on all 1,000 recipes (with their abbreviated
   copies, if chosen) for the chosen number of epochs, saved to the output directory (models/ by default) with a
   training log.
The TASTEset files are never changed, and the originals of the augmented lines stay in the training data.
The extraction sample is not used here; it stays the test set, scored once.

Each model is the pretrained encoder with a new, randomly initialised token-classification head, one output per
BIO label of the 15 TASTEset types. Memory: about 1.5-2.5 GB of GPU memory with the defaults (mixed precision on
CUDA). With less, lower the batch size. Takes about 70 minutes on an RTX 3050.

With --per_label True, neither step runs. Instead, the cross-validation is repeated for each base model's best
configuration in the existing log (CV_LOG), with the same folds and training arguments, and the dev entities are
counted per TASTEset type (transformer_extractor.type_counts). The per-type F1, per fold and pooled over the folds,
is written to PER_LABEL_LOG. About 35 minutes on an RTX 3050."""

import dataclasses
import json
import shutil
from pathlib import Path

import polars as pl
import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src import tasteset
from src import transformer_extractor as extractor
from src.transformer_extractor import Example

MAX_LENGTH = 128  # tokens per line; TASTEset's longest line has 75
# Training-data configurations compared by cross-validation: whether abbreviated copies are added.
CONFIGS = {"original": False, "abbreviated units": True}
TRAIN_COPY_SEED, DEV_COPY_SEED = 1, 2  # the abbreviations drawn for training copies and for dev copies
# Every model is scored on the dev fold as it is and on its abbreviated copy; the Trainer prefixes each metric
# (`f1`, `f1_core`) with the dev set's name.
DEV_SETS = ["original", "abbreviated"]
SCORES = [f"{dev_set}_{metric}" for dev_set in DEV_SETS for metric in ("f1", "f1_core")]
COUNTS = [f"{dev_set}_{t}_{n}" for dev_set in DEV_SETS for t in extractor.TYPES for n in ("tp", "true", "pred")]
CV_LOG = Path("reports") / "transformer_training_log.json"  # the log of the model-selection run
PER_LABEL_LOG = Path("reports") / "transformer_cv_per_label.json"


@dataclasses.dataclass
class RunArguments:
    per_label: bool = dataclasses.field(
        default=False, metadata={"help": "Per-type dev F1 of each base model's best configuration in CV_LOG, "
                                         "instead of model selection and the final model."},
    )

DEFAULTS = {
    "output_dir": str(extractor.MODEL_DIR),
    "num_train_epochs": 10,  # the most epochs cross-validation can choose
    "per_device_train_batch_size": 16,
    "per_device_eval_batch_size": 64,
    "learning_rate": 5e-5,
    "weight_decay": 0.01,  # Trainer exempts biases and LayerNorm weights
    "warmup_steps": 0.1,  # a float below 1 is a fraction of the total steps
    "save_strategy": "no",
    "logging_strategy": "epoch",
    "fp16": torch.cuda.is_available(),
    "seed": extractor.SEED,
    "report_to": "none",
}


def training_lines(tasteset_df: pl.DataFrame, recipes: list[int], abbreviate: bool) -> list[Example]:
    """The lines of the given recipes, followed by their abbreviated copies if abbreviate. The originals are always
    kept, so TASTEset's own notation is still learned."""
    lines = extractor.tasteset_lines(tasteset_df, recipes)
    return lines + extractor.abbreviated_copies(lines, TRAIN_COPY_SEED) if abbreviate else lines


def load_tokenizer(base_model: str):
    hub_id, revision = extractor.BASE_MODELS[base_model]
    # MiniLM's tokenizer declares no length limit; both models have 512 position embeddings.
    return AutoTokenizer.from_pretrained(hub_id, revision=revision, model_max_length=512)


def train(
    args: TrainingArguments, base_model: str, tokenizer, train_lines: list[Example],
    dev: dict[str, list[Example]] | None = None,
) -> tuple[Trainer, int]:
    """Trains a fresh model of base_model on train_lines; with dev ({name: lines}), it is scored on each after every
    epoch. Returns the trainer and the number of training spans lost (see transformer_extractor.encode_labels)."""
    hub_id, revision = extractor.BASE_MODELS[base_model]
    set_seed(args.seed)  # the new head is initialised the same way in every run
    model = AutoModelForTokenClassification.from_pretrained(
        hub_id, revision=revision, num_labels=len(extractor.LABELS),
        id2label=dict(enumerate(extractor.LABELS)), label2id=extractor.LABEL2ID,
    )
    train_features, lost = extractor.encode(tokenizer, train_lines, MAX_LENGTH)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_features,
        eval_dataset={name: extractor.encode(tokenizer, lines, MAX_LENGTH)[0] for name, lines in dev.items()}
        if dev else None,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        processing_class=tokenizer,
        compute_metrics=extractor.compute_metrics,
    )
    trainer.train()
    return trainer, lost


def epoch_table(log_history: list[dict], counts: bool = False) -> pl.DataFrame:
    """One row per epoch from a cross-validation run's log: training loss and the dev F1 on both dev sets, and with
    counts the per-type entity counts (COUNTS). The Trainer logs the training loss and each dev set's scores as
    separate entries."""
    columns = SCORES + (COUNTS if counts else [])
    return (
        pl.DataFrame(log_history, infer_schema_length=None)
        .group_by(pl.col("epoch").round().cast(pl.Int64), maintain_order=True)
        .agg(pl.col("loss").drop_nulls().first().alias("train_loss"),
             *[pl.col(f"eval_{column}").drop_nulls().first().alias(column) for column in columns])
    )


def summarize(cv: pl.DataFrame) -> pl.DataFrame:
    """Per base model, configuration and epoch, the mean over the folds of each dev F1, and the selection score
    (the mean of the all-type F1 on the two dev sets) with its standard deviation over the folds."""
    return (
        cv.with_columns(selection=pl.mean_horizontal(f"{dev_set}_f1" for dev_set in DEV_SETS))
        .group_by("model", "configuration", "epoch", maintain_order=True)
        .agg(*[pl.col(score).mean() for score in SCORES], pl.col("selection").mean(),
             pl.col("selection").std().alias("selection_sd"))
    )


def cross_validate(
    args: TrainingArguments, df: pl.DataFrame, folds: list[list[int]], setups: list[tuple[str, str]],
    cv_dir: Path, counts: bool = False,
) -> pl.DataFrame:
    """Trains a fresh model for every (base model, training-data configuration) in setups and every dev fold, scored
    on the dev fold after every epoch, in cv_dir (deleted afterwards). One row per (model, configuration, fold,
    epoch), see epoch_table."""
    tables = []
    for base_model, config in setups:
        tokenizer = load_tokenizer(base_model)
        for k, dev_recipes in enumerate(folds, 1):
            train_recipes = sorted(r for fold in folds if fold is not dev_recipes for r in fold)
            train_lines = training_lines(df, train_recipes, CONFIGS[config])
            dev_lines = extractor.tasteset_lines(df, dev_recipes)
            dev = dict(zip(DEV_SETS, [dev_lines, extractor.abbreviated_copies(dev_lines, DEV_COPY_SEED)]))
            print(f"{base_model}, {config}, fold {k}/{len(folds)}: train {len(train_lines)} lines, "
                  f"dev {len(dev['original'])} lines + {len(dev['abbreviated'])} abbreviated")
            fold_args = dataclasses.replace(
                args, output_dir=str(cv_dir / f"{base_model}_{config}_fold{k}"), eval_strategy="epoch",
            )
            trainer, _ = train(fold_args, base_model, tokenizer, train_lines, dev)
            tables.append(epoch_table(trainer.state.log_history, counts).select(
                pl.lit(base_model).alias("model"), pl.lit(config).alias("configuration"), pl.lit(k).alias("fold"),
                pl.all(),
            ))
    shutil.rmtree(cv_dir)
    return pl.concat(tables)


def per_label_table(cv: pl.DataFrame) -> pl.DataFrame:
    """One row per (model, configuration, fold, epoch, dev set, type) from a cross-validation run with counts, with
    the type's F1 (null if the fold has no entity of the type, gold or predicted)."""
    rows = []
    for row in cv.iter_rows(named=True):
        for dev_set in DEV_SETS:
            for t in extractor.TYPES:
                tp, true, pred = (row[f"{dev_set}_{t}_{n}"] for n in ("tp", "true", "pred"))
                rows.append({
                    "model": row["model"], "configuration": row["configuration"], "fold": row["fold"],
                    "epoch": row["epoch"], "dev_set": dev_set, "label": t, "tp": tp, "true": true, "pred": pred,
                    "f1": 2 * tp / (true + pred) if true + pred else None,
                })
    return pl.DataFrame(rows)


def summarize_per_label(table: pl.DataFrame) -> pl.DataFrame:
    """Per model, configuration, epoch, dev set and type: the mean and standard deviation of the per-fold F1 (over
    the folds that have the type), the F1 of the counts pooled over the folds, and the gold entity count."""
    return (
        table.group_by("model", "configuration", "epoch", "dev_set", "label", maintain_order=True)
        .agg(pl.col("f1").mean().alias("f1_mean"), pl.col("f1").std().alias("f1_sd"),
             pl.when((pl.col("true").sum() + pl.col("pred").sum()) > 0)
             .then(2 * pl.col("tp").sum() / (pl.col("true").sum() + pl.col("pred").sum())).alias("f1_pooled"),
             pl.col("true").sum().alias("gold"))
    )


def per_label(args: TrainingArguments, df: pl.DataFrame, folds: list[list[int]]) -> None:
    """--per_label: the cross-validation of each base model's best configuration in CV_LOG again, with per-type
    counts, written to PER_LABEL_LOG."""
    selection = json.loads(CV_LOG.read_text())
    if selection["folds"] != folds:
        raise ValueError(f"the folds differ from those in {CV_LOG}")
    best = (pl.DataFrame(selection["cv_mean"]).sort("selection", descending=True, maintain_order=True)
            .group_by("model", maintain_order=True).first())
    setups = list(zip(best["model"], best["configuration"]))
    print("Per-label cross-validation of", ", ".join(f"{m} ({c}, best at {e} epochs)"
                                                     for m, c, e in best.select("model", "configuration", "epoch").rows()))
    cv_dir = Path(args.output_dir).parent / "cv_per_label"
    if cv_dir.exists():
        raise FileExistsError(f"{cv_dir} exists; delete it to run again")
    cv = cross_validate(args, df, folds, setups, cv_dir, counts=True)

    # The all-type F1 again from the counts, as a check, and the change from the selection run (GPU nondeterminism).
    check = cv.select("model", "configuration", "fold", "epoch", "original_f1").join(
        pl.DataFrame(selection["cv"]).select("model", "configuration", "fold", "epoch",
                                             pl.col("original_f1").alias("selection_run_f1")),
        on=["model", "configuration", "fold", "epoch"],
    )
    print("Largest |difference| in dev F1 from the selection run:",
          f"{(check['original_f1'] - check['selection_run_f1']).abs().max():.4f}")

    table = per_label_table(cv)
    log = {
        "selection_log": str(CV_LOG), "folds": folds,
        "best": best.select("model", "configuration", "epoch", "selection", "selection_sd").to_dicts(),
        "training_args": json.loads(args.to_json_string()),
        "cv": cv.select(pl.exclude(COUNTS)).to_dicts(),
        "per_label": table.to_dicts(),
        "per_label_mean": summarize_per_label(table).to_dicts(),
    }
    PER_LABEL_LOG.write_text(json.dumps(log, indent=2, default=lambda x: None) + "\n")
    chosen = summarize_per_label(table).join(best.select("model", "epoch"), on=["model", "epoch"])
    pl.Config.set_tbl_rows(100)
    print(chosen.filter(pl.col("dev_set") == "original").pivot("model", index="label", values="f1_mean"))
    print(f"Written to {PER_LABEL_LOG}")


def main() -> None:
    # The library annotates dataclass_types with a NewType over Any, which no class matches for a type checker.
    parser = HfArgumentParser((TrainingArguments, RunArguments))  # pyright: ignore[reportArgumentType]
    parser.set_defaults(**DEFAULTS)
    args, run_args = parser.parse_args_into_dataclasses()
    df = tasteset.load_corrected()
    folds = extractor.kfold_recipes(df.height, extractor.N_FOLDS, extractor.SEED)
    if run_args.per_label:
        per_label(args, df, folds)
        return
    model_dir = Path(args.output_dir)
    if model_dir.exists():
        raise FileExistsError(f"{model_dir} exists; delete it or pass another --output_dir to train again")

    # 1. Cross-validation: choose the base model, the training-data configuration and the number of epochs.
    setups = [(base_model, config) for base_model in extractor.BASE_MODELS for config in CONFIGS]
    cv = cross_validate(args, df, folds, setups, model_dir / "cv")
    cv_mean = summarize(cv)
    # The first base model, configuration and epoch count with the highest selection score.
    best = cv_mean.sort("selection", descending=True, maintain_order=True).row(0, named=True)
    base_model, config = best["model"], best["configuration"]
    print(f"Cross-validation: {base_model}, {config}, {best['epoch']} epochs, selection score {best['selection']:.3f}")

    # 2. The final model on all recipes.
    all_lines = training_lines(df, list(range(df.height)), CONFIGS[config])
    final_args = dataclasses.replace(args, num_train_epochs=best["epoch"], eval_strategy="no")
    trainer, lost = train(final_args, base_model, load_tokenizer(base_model), all_lines)
    trainer.save_model()
    log = {
        "candidates": extractor.BASE_MODELS, "chosen_model": base_model,
        "base_model": extractor.BASE_MODELS[base_model][0], "base_model_revision": extractor.BASE_MODELS[base_model][1],
        "seed": extractor.SEED, "max_length": MAX_LENGTH, "lost_training_entities": lost,
        "folds": folds, "cv": cv.to_dicts(), "cv_mean": cv_mean.to_dicts(),
        "chosen_config": config, "chosen_epochs": best["epoch"], "training_lines": len(all_lines),
        "training_args": json.loads(final_args.to_json_string()),
        "log_history": trainer.state.log_history,
    }
    (model_dir / "training_log.json").write_text(json.dumps(log, indent=2) + "\n")
    print(f"Final model ({base_model}, {config}, {best['epoch']} epochs, {len(all_lines)} lines, "
          f"{lost} entities not representable) saved to {model_dir}")


if __name__ == "__main__":
    main()
