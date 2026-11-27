"""Génère un haïku avec l’adaptateur LoRA local."""

import argparse
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from copie_de_entrainement_lora_hayku import (
    CACHE_DIR,
    INSTRUCTION,
    MODEL_ID,
    MODEL_REVISION,
    PROJECT_DIR,
    generate_haiku,
)


DEFAULT_ADAPTER = PROJECT_DIR / "adaptateurs" / "claude-004"


def format_verses(poem):
    if "\n" in poem:
        return poem
    words = poem.split()
    starts = [index for index, word in enumerate(words) if word[0].isupper()]
    if len(starts) != 3 or starts[0] != 0:
        return poem
    first, second, third = starts
    return "\n".join((
        " ".join(words[first:second]),
        " ".join(words[second:third]),
        " ".join(words[third:]),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instruction", nargs="?", default=INSTRUCTION, help="Consigne entre guillemets.")
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER, help="Dossier de l’adaptateur LoRA.")
    args = parser.parse_args()
    adapter_dir = args.adapter.resolve()
    for filename in ("adapter_config.json", "adapter_model.safetensors"):
        if not (adapter_dir / filename).is_file():
            parser.error(f"Adaptateur incomplet. Fichier manquant dans {adapter_dir} — {filename}.")

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, local_files_only=True)
    base_dir = snapshot_download(
        MODEL_ID, revision=MODEL_REVISION, cache_dir=CACHE_DIR, local_files_only=True
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        base_dir,
        dtype=torch.float32,
        use_safetensors=True,
        local_files_only=True,
    )
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = PeftModel.from_pretrained(base_model, str(adapter_dir)).to(device)
    print(format_verses(generate_haiku(model, tokenizer, args.instruction)))


if __name__ == "__main__":
    main()
