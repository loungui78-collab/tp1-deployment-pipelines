# TP1 – Pipelines de déploiement d'un modèle d'IA (ResNet-18) sur CPU et GPU

Comparaison expérimentale de quatre chaînes de déploiement (*deployment pipelines*) d'un même modèle PyTorch, exécutées sur Google Colab, afin de mesurer l'impact des différentes couches logicielles (format du modèle, runtime, compilateur) sur les performances d'inférence.

**Auteur(s) :** Loungui Liyedia Rael Glarner *(ajouter les autres membres du groupe le cas échéant)*
**Formation :** IABD 2026 – Intelligence Artificielle & Big Data
**Date :** décembre 2026

---

## 1. Objectif

À partir d'un modèle ResNet-18 pré-entraîné, mettre en place et comparer quatre pipelines selon l'enchaînement :

> Haut niveau → Format du modèle → Middle level → Bas niveau → Matériel

Pour chaque pipeline, on mesure :

- le **débit** (images/s), le **temps d'inférence** et la **latence** ;
- la **précision Top-1** et la **concordance des prédictions** avec PyTorch ;
- la **consommation énergétique** (GPU) ;
- la **variabilité** entre exécutions (moyenne, écart-type, minimum, maximum sur 5 répétitions).

## 2. Les quatre pipelines

| Pipeline | Format du modèle | Middle level | Bas niveau | Matériel |
|---|---|---|---|---|
| **CPU n°1** | ONNX (opset 17) | OpenVINO Runtime | kernels CPU optimisés (oneDNN) | CPU Colab |
| **CPU n°2** | TorchScript / graphe PyTorch 2 | JIT TorchScript, `torch.compile` (Inductor) | kernels CPU générés par PyTorch | CPU Colab |
| **GPU n°1** | ONNX (opset 17) | TensorRT (FP32 et FP16) | CUDA, cuDNN | GPU Colab |
| **GPU n°2** | TorchScript / graphe PyTorch 2 | `torch.compile` (Inductor, kernels Triton) | CUDA, cuDNN | GPU Colab |

Pour les pipelines n°2, deux variantes sont mesurées (TorchScript et `torch.compile`). Pour TensorRT, deux moteurs sont construits (FP32 et FP16). Chaque plateforme est aussi mesurée avec **PyTorch eager** comme référence, soit **9 configurations** au total.

## 3. Modèle, données et protocole

- **Modèle :** ResNet-18 pré-entraîné ImageNet (poids `IMAGENET1K_V1`, torchvision), mode évaluation.
- **Données :** 50 images du jeu de test CIFAR-10, tirées avec une graine fixe (`SEED = 42`). Les indices sont enregistrés dans `data/subset_indices.json` et sont identiques dans tous les notebooks.
- **Prétraitement :** redimensionnement 32×32 → 224×224, conversion en tenseur, normalisation ImageNet.
- **Précision Top-1 :** ResNet-18 prédit 1000 classes ImageNet alors que CIFAR-10 en compte 10. Sans réentraînement, chaque classe CIFAR-10 est associée à un groupe de classes ImageNet et on retient le logit maximal par groupe. La valeur absolue de la précision n'est donc pas l'objectif : ce qui compte est qu'elle reste identique d'un pipeline à l'autre.
- **Conditions de mesure (identiques partout) :** batch de 10 images, 3 passes d'échauffement non mesurées, **5 exécutions indépendantes** par configuration, chronométrage avec `time.perf_counter` et synchronisation CUDA sur GPU. Sur GPU, les données sont placées en mémoire GPU avant la mesure (le transfert CPU→GPU n'est pas inclus).
- **Énergie :** compteur d'énergie cumulée du GPU (NVML), mesuré en répétant l'inférence pendant 5 secondes par exécution. Aucun compteur fiable n'est accessible sur le CPU de Colab : l'énergie CPU n'est pas mesurée.

## 4. Organisation du dépôt

```
.
├── README.md
├── rapport/
│   └── Rapport_TP1.pdf          # rapport technique complet
├── notebooks/
│   ├── 01_cpu_onnx_openvino.ipynb        # CPU n°1 : PyTorch → ONNX → OpenVINO
│   ├── 02_cpu_torchscript_compile.ipynb  # CPU n°2 : TorchScript / torch.compile
│   ├── 03_gpu_onnx_tensorrt.ipynb        # GPU n°1 : PyTorch → ONNX → TensorRT (FP32, FP16)
│   ├── 04_gpu_torch_compile.ipynb        # GPU n°2 : TorchScript / torch.compile
│   └── 05_synthese_graphiques.ipynb      # graphiques comparatifs des 4 pipelines
├── results/                     # mesures et graphiques
│   ├── runs_*.csv               # toutes les exécutions de chaque notebook
│   ├── summary_*.csv            # moyenne, écart-type, min, max
│   ├── preds_*.npy              # prédictions de chaque pipeline
│   ├── hardware_*.json          # matériel et versions logicielles
│   └── *.png                    # graphiques générés
└── data/
    └── subset_indices.json      # indices des 50 images CIFAR-10 utilisées
```

## 5. Instructions d'exécution

Les notebooks s'exécutent sur **Google Colab** (compte Google gratuit suffisant).

| Notebook | Runtime Colab à choisir | Ouvrir dans Colab |
|---|---|---|
| 01 – CPU, OpenVINO | CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/loungui78-collab/tp1-deployment-pipelines/blob/main/notebooks/01_cpu_onnx_openvino.ipynb) |
| 02 – CPU, TorchScript / torch.compile | CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/loungui78-collab/tp1-deployment-pipelines/blob/main/notebooks/02_cpu_torchscript_compile.ipynb) |
| 03 – GPU, TensorRT | GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/loungui78-collab/tp1-deployment-pipelines/blob/main/notebooks/03_gpu_onnx_tensorrt.ipynb) |
| 04 – GPU, TorchScript / torch.compile | GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/loungui78-collab/tp1-deployment-pipelines/blob/main/notebooks/04_gpu_torch_compile.ipynb) |
| 05 – Synthèse et graphiques | CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/loungui78-collab/tp1-deployment-pipelines/blob/main/notebooks/05_synthese_graphiques.ipynb) |

Marche à suivre :

1. Ouvrir le notebook dans Colab, puis choisir le runtime indiqué (*Exécution → Modifier le type d'exécution*).
2. Lancer *Exécution → Tout exécuter*. Les dépendances (ONNX, OpenVINO, TensorRT, etc.) s'installent dans la première cellule.
3. À la fin, un fichier `.zip` contenant les résultats (CSV, prédictions, graphiques, informations matérielles) est téléchargé : il se place dans `results/`.
4. Le notebook 05 lit les résultats des notebooks 01 à 04 depuis le dossier `results/` du dépôt et produit les graphiques comparatifs.

> Les chiffres de performance dépendent des machines que Google attribue à la session Colab : une réexécution donnera des valeurs proches mais pas identiques. Les prédictions, elles, sont reproductibles.

## 6. Résultats principaux

Moyenne ± écart-type sur 5 exécutions (50 images, batch de 10) :

| Configuration | Débit (img/s) | Latence (ms/img) | Énergie (J/img) | Top-1 (%) |
|---|---|---|---|---|
| CPU – PyTorch eager (référence) | 12,7 ± 1,6 | 80,1 ± 10,7 | n/d | 66,0 |
| CPU1 – ONNX + OpenVINO | 14,2 ± 1,5 | 71,0 ± 7,9 | n/d | 66,0 |
| CPU2 – TorchScript | 16,2 ± 2,5 | 62,9 ± 10,9 | n/d | 66,0 |
| CPU2 – torch.compile | 15,3 ± 2,5 | 67,0 ± 11,6 | n/d | 66,0 |
| GPU – PyTorch eager (référence) | 926,6 ± 131,2 | 1,10 ± 0,19 | 0,0706 ± 0,0007 | 66,0 |
| GPU1 – ONNX + TensorRT FP32 | 1243,4 ± 19,5 | 0,80 ± 0,01 | 0,0553 ± 0,0006 | 66,0 |
| GPU1 – ONNX + TensorRT FP16 | 3951,5 ± 792,3 | 0,27 ± 0,07 | 0,0153 ± 0,0001 | 66,0 |
| GPU2 – TorchScript | 957,5 ± 11,2 | 1,04 ± 0,01 | 0,0723 ± 0,0009 | 66,0 |
| GPU2 – torch.compile | 877,5 ± 7,3 | 1,14 ± 0,01 | 0,0775 ± 0,0011 | 66,0 |

### Conclusions

- **La qualité des prédictions est préservée.** Les neuf configurations donnent le même Top-1 (66 %) et **100 % de concordance** des prédictions avec PyTorch, y compris en FP16 sur cet échantillon.
- **Le matériel domine.** Le GPU est environ 73 fois plus rapide que le CPU pour PyTorch eager (927 contre 12,7 img/s).
- **Sur GPU, TensorRT FP16 est le plus performant** : environ 4,3 fois plus rapide que PyTorch eager et 4,6 fois moins d'énergie par image. TensorRT FP32 apporte +34 % de débit avec la meilleure reproductibilité. TorchScript et `torch.compile` n'apportent pas de gain net sur ce petit modèle avec des batchs de 10.
- **Sur CPU, les trois pipelines optimisés dépassent légèrement PyTorch eager** (+12 % à +28 %), mais la variabilité du CPU partagé de Colab (10 à 16 %) ne permet pas d'établir leur classement.
- **Énergie :** la puissance moyenne du GPU est quasi constante (environ 67 W). Les écarts d'énergie par image viennent donc de la vitesse d'exécution.
- **Coût de préparation :** OpenVINO se compile en 0,18 s, contre 34 s pour `torch.compile` sur CPU et environ 28 s pour le moteur TensorRT FP16. Ce coût n'est amorti que si le volume d'images traité est important.
- **Le choix d'un pipeline est un compromis** entre performance, coût de préparation, reproductibilité et simplicité, à évaluer sur la cible matérielle réelle.

### Limites

Petit échantillon (50 images, 5 exécutions) ; plateforme Colab partagée ; mesures GPU très courtes (11 à 72 ms pour 50 images), donc sensibles aux fluctuations ; un seul batch (10) avec données préchargées sur GPU ; énergie mesurée uniquement sur le GPU ; Top-1 obtenu par correspondance de classes ImageNet → CIFAR-10, sans valeur de référence en absolu. Le détail est dans le [rapport](rapport/Rapport_TP1.pdf).

## 7. Technologies

Python, PyTorch, torchvision, ONNX, OpenVINO, TensorRT, NVML (`nvidia-ml-py`), NumPy, pandas, Matplotlib, Google Colab.
