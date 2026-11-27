"""Entraîne un adaptateur LoRA pour Luth sur un fichier local de haïkus."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_DIR / "haikus_ia_claude_001.jsonl"
CACHE_DIR = PROJECT_DIR / ".cache" / "huggingface" / "hub"
MODEL_ID = "kurakurai/Luth-0.6B-Instruct"
MODEL_REVISION = "8157cd2982f482e37bc8fbd70ee5510aa8ee4967"
INSTRUCTION = "Écris un haïku."
MAX_LENGTH = 512


def load_haikus(path):
    haikus = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                haiku = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name}, ligne {line_number} — JSON invalide.") from error
            if not isinstance(haiku, str) or not haiku.strip():
                raise ValueError(f"{path.name}, ligne {line_number} — haïku vide ou valeur non textuelle.")
            haikus.append(haiku.strip())
    if not haikus:
        raise ValueError(f"Le fichier {path.name} ne contient aucun haïku.")
    return haikus


def format_prompt(tokenizer, instruction):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def prepare_examples(tokenizer, haikus):
    prompt_ids = tokenizer(format_prompt(tokenizer, INSTRUCTION), add_special_tokens=False)["input_ids"]
    completions = tokenizer(
        haikus,
        add_special_tokens=False,
        truncation=True,
        max_length=MAX_LENGTH - len(prompt_ids) - 1,
    )["input_ids"]
    examples = []
    for completion in completions:
        answer_ids = completion + [tokenizer.eos_token_id]
        input_ids = prompt_ids + answer_ids
        examples.append({
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": [-100] * len(prompt_ids) + answer_ids,
        })
    return examples


def generate_haiku(model, tokenizer, instruction):
    model.eval()
    prompt = format_prompt(tokenizer, instruction)
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=True,
            temperature=0.7,
            use_cache=True,
        )
    answer = generated[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(answer, skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Un seul fichier JSONL.")
    parser.add_argument(
        "--continue-from",
        type=Path,
        help="Dossier de l’adaptateur LoRA à entraîner sur ce fichier.",
    )
    parser.add_argument("--output-dir", type=Path, help="Dossier où sauvegarder cet entraînement.")
    parser.add_argument("--steps", type=int, default=100, help="Nombre de mises à jour LoRA (100 par défaut).")
    parser.add_argument("--cpu", action="store_true", help="Force l’entraînement sur le CPU.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps doit être supérieur ou égal à 1.")

    try:
        haikus = load_haikus(args.dataset)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    adapter_dir = args.continue_from
    if adapter_dir is not None:
        adapter_dir = adapter_dir.resolve()
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            if not (adapter_dir / filename).is_file():
                parser.error(f"Adaptateur incomplet. Fichier manquant dans {adapter_dir} — {filename}.")
        try:
            adapter_config = PeftConfig.from_pretrained(str(adapter_dir))
        except (OSError, ValueError) as error:
            parser.error(f"Impossible de lire la configuration de l’adaptateur. {error}")
        if not isinstance(adapter_config, LoraConfig) or adapter_config.base_model_name_or_path != MODEL_ID:
            parser.error(f"Choisis un adaptateur LoRA entraîné avec {MODEL_ID}.")

    output_dir = args.output_dir
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_dir = PROJECT_DIR / "resultats" / f"{args.dataset.stem}-{timestamp}"
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        parser.error(f"Choisis un dossier de sortie vide. {output_dir} existe déjà.")

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        use_cpu=args.cpu,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        max_steps=args.steps,
        optim="adamw_torch",
        dataloader_pin_memory=False,
        logging_first_step=True,
        logging_steps=10,
        save_steps=50,
        report_to="none",
    )
    set_seed(training_args.seed)
    print(f"{len(haikus)} haïkus chargés depuis {args.dataset.resolve()}.", flush=True)
    print(f"Appareil PyTorch sélectionné — {training_args.device}.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, cache_dir=CACHE_DIR)
    train_dataset = prepare_examples(tokenizer, haikus)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=CACHE_DIR,
        dtype=torch.float32,
        use_safetensors=True,
    )
    model.config.use_cache = False
    if adapter_dir is None:
        model = get_peft_model(
            model,
            LoraConfig(
                r=16,
                lora_alpha=32,
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
    else:
        model = PeftModel.from_pretrained(model, str(adapter_dir), config=adapter_config, is_trainable=True)
        print(f"Entraînement poursuivi à partir de l’adaptateur {adapter_dir}.", flush=True)
    model.print_trainable_parameters()
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer),
    )
    trainer.train()
    trainer.save_model()
    print(f"Adaptateur LoRA et tokenizer sauvegardés dans {output_dir.resolve()}.", flush=True)

    poem = generate_haiku(model, tokenizer, "Écris un haïku sur la pluie d’été.")
    print("\nExemple de haïku généré\n" + poem)


if __name__ == "__main__":
    main()
