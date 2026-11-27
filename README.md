# Haïkus en local

Ce projet contient un entraîneur LoRA, huit fichiers de haïkus et un générateur. Il inclut l’[adaptateur Claude 004](adaptateurs/claude-004), celui qui a le mieux respecté le 5‑7‑5 dans notre test comparatif.

## Installation

Clone le dépôt depuis GitHub et ouvre un terminal dans le dossier obtenu. Crée et active un environnement avec Python 3.10.

Sur macOS ou Linux

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

Sur Windows avec PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Installe les dépendances et télécharge la révision de Luth-0.6B-Instruct utilisée pour l’entraînement. Le téléchargement du modèle de base occupe environ 1,2 Go dans le cache local du projet.

```bash
python -m pip install -r requirements.txt
hf download kurakurai/Luth-0.6B-Instruct --revision 8157cd2982f482e37bc8fbd70ee5510aa8ee4967 --cache-dir .cache/huggingface/hub --include "*.json" "*.safetensors" "*.jinja" "merges.txt"
```

## Générer un haïku

Le générateur charge Claude 004 par défaut.

```bash
python generer_haiku.py
```

Tu peux donner une consigne entre guillemets.

```bash
python generer_haiku.py "Écris un haïku sur un matin de neige."
```

Le script fonctionne hors ligne. Il affiche le haïku sur trois lignes quand les majuscules permettent de repérer les débuts de vers. Le respect du thème et des syllabes peut varier d’une génération à l’autre.

## Entraîner un adaptateur

L’entraîneur utilise un seul fichier JSONL à la fois. Pour créer un adaptateur à partir du modèle de base, choisis le fichier avec `--dataset`.

```bash
python copie_de_entrainement_lora_hayku.py --dataset haikus_ia_claude_001.jsonl
```

Pour poursuivre à partir de Claude 004, enregistre les nouveaux haïkus dans `mes_haikus.jsonl` et donne le dossier de Claude 004 à `--continue-from`. Chaque ligne du JSONL contient une chaîne JSON. Pour les sauts de ligne entre les vers, utilise `\n` à l’intérieur de la chaîne.

```bash
python copie_de_entrainement_lora_hayku.py --dataset mes_haikus.jsonl --continue-from adaptateurs/claude-004
```

Le script fait 100 mises à jour LoRA par défaut. Ajoute `--steps 16` pour un passage sur un fichier de 250 haïkus. À la fin, il affiche le nouveau dossier daté dans `resultats/`. Tu peux le donner à `--continue-from` lors d’un entraînement ultérieur ou à `--adapter` lorsque tu lances `generer_haiku.py`.

Pour entraîner hors ligne avec le modèle de base en cache, définis `HF_HUB_OFFLINE=1` avant de lancer le script. Sous macOS ou Linux, utilise `export HF_HUB_OFFLINE=1`. Sous PowerShell, utilise `$env:HF_HUB_OFFLINE = "1"`.
