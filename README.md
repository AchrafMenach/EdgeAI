# TPs Edge AI - Optimisation de Modèles de Deep Learning

## 📋 Vue d'Ensemble

Ce repository contient **3 travaux pratiques** complets sur l'optimisation de modèles de deep learning pour le déploiement sur appareils à ressources limitées (Edge AI). Les techniques explorées permettent de réduire drastiquement la taille des modèles et d'accélérer l'inférence tout en préservant la précision.

## 🎯 Objectifs Généraux

- Comprendre les différentes techniques d'optimisation de modèles
- Apprendre à réduire la taille et la complexité des réseaux de neurones
- Maîtriser le déploiement de modèles sur edge devices
- Analyser les compromis entre taille, vitesse et précision

## 📚 Structure du Repository

```
EdgeAI-TPs/
│
├── TP1_Pruning/
│   ├── Tp_Pruning.ipynb
│   ├── README.md
│   └── models/
│       ├── model_original.h5
│       ├── model_pruned.h5
│       └── model_pruned.tflite
│
├── TP2_Quantization/
│   ├── TP2.ipynb
│   ├── README.md
│   └── models/
│       ├── baseline_model.h5
│       ├── model_ptq.tflite
│       └── model_qat.tflite
│
├── TP3_Huffman/
│   ├── Tp3.ipynb
│   ├── README.md
│   └── models/
│       ├── base_float32.h5
│       ├── model_int8.tflite
│       └── model_int8_huffman.bin
│
└── README.md (ce fichier)
```

---

## 🔧 TP1 : Pruning (Élagage de Réseaux)

### 📖 Description
Le **pruning** consiste à supprimer les connexions (poids) les moins importantes d'un réseau de neurones pour réduire sa complexité tout en maintenant ses performances.

### 🎯 Objectifs
- Entraîner un modèle de base sur Fashion-MNIST
- Appliquer un pruning manuel (50% sparsity)
- Convertir en TensorFlow Lite
- Comparer taille, précision et vitesse

### 📊 Dataset
**Fashion-MNIST** : 70,000 images 28x28 (vêtements)

### 🏗️ Architecture
```
Flatten (784)
Dense (128, ReLU)
Dense (10, Softmax)
```

### 📈 Résultats

| Modèle | Taille | Accuracy | Latence | Compression |
|--------|--------|----------|---------|-------------|
| **Original (H5)** | 1215 KB | 86.98% | 0.39 ms | - |
| **Pruné (H5)** | 1215 KB | 87.07% | 0.33 ms | 0% |
| **Pruné (TFLite)** | 104 KB | 86.50% | 0.04 ms | **91.4%** |

### 💡 Enseignements
- ✅ Le format TFLite compresse efficacement la sparsité
- ✅ Accélération de ~90% de l'inférence
- ✅ Perte de précision minimale (<1%)
- ⚠️ Le format H5 ne compresse pas les poids à zéro

### 🚀 Utilisation
```bash
jupyter notebook TP1_Pruning/Tp_Pruning.ipynb
```

---

## 🔢 TP2 : Quantization (INT8)

### 📖 Description
La **quantization** réduit la précision des poids et activations (Float32 → INT8) pour diminuer la taille du modèle et accélérer l'inférence. Deux approches sont comparées : **PTQ** (Post-Training Quantization) et **QAT** (Quantization-Aware Training).

### 🎯 Objectifs
- Entraîner un CNN sur CIFAR-10
- Appliquer PTQ (quantization après entraînement)
- Appliquer QAT (quantization pendant entraînement)
- Comparer les performances

### 📊 Dataset
**CIFAR-10** : 60,000 images 32x32 couleur (10 classes)

### 🏗️ Architecture
```
Conv2D (32) → MaxPool → Conv2D (64) → MaxPool → 
Conv2D (64) → Flatten → Dense (64) → Dropout → Dense (10)
```

### 📈 Résultats

| Modèle | Taille | Accuracy | Latence | Compression |
|--------|--------|----------|---------|-------------|
| **Baseline (Float32)** | 3792 KB | 73.64% | 5.76 ms | - |
| **PTQ (INT8)** | 323 KB | 73.56% | 0.73 ms | **91.5%** |
| **QAT (INT8)** | 323 KB | 73.99% | 0.70 ms | **91.5%** |

### 💡 Enseignements
- ✅ Compression ~91% avec les deux approches
- ✅ QAT légèrement meilleur en précision (+0.4%)
- ✅ Accélération ~87% de l'inférence
- 🎓 QAT nécessite réentraînement mais compense mieux les erreurs

### 🚀 Utilisation
```bash
jupyter notebook TP2_Quantization/TP2.ipynb
```

---

## 🗜️ TP3 : Huffman Coding

### 📖 Description
Le **codage de Huffman** est un algorithme de compression sans perte qui exploite la distribution des valeurs pour réduire la taille. Ce TP explore son efficacité combinée avec la quantization INT8.

### 🎯 Objectifs
- Entraîner un CNN sur Fashion-MNIST
- Tester Huffman sur poids Float32
- Appliquer quantization INT8
- Combiner INT8 + Huffman

### 📊 Dataset
**Fashion-MNIST** : 70,000 images 28x28 (vêtements)

### 🏗️ Architecture
```
Conv2D (32) → MaxPool → Conv2D (64) → MaxPool → 
Flatten → Dense (128) → Dense (10)
```

### 📈 Résultats

| Modèle | Taille | Accuracy | Compression | Observation |
|--------|--------|----------|-------------|-------------|
| **Float32** | 2.61 MB | 90.27% | - | Baseline |
| **Float32 + Huffman** | 13.60 MB | - | **-420%** ❌ | Échec ! |
| **INT8 (TFLite)** | 0.22 MB | 90.40% | **91.6%** ✅ | Excellent |
| **INT8 + Huffman** | 0.20 MB | 90.40% | **92.3%** ✅ | Meilleur |

### 💡 Enseignements
- ❌ **Huffman sur Float32 augmente la taille** (+420%) !
  - Distribution uniforme des valeurs
  - Codebook énorme (millions d'entrées)
- ✅ **INT8 + Huffman fonctionne** bien (+0.8% gain)
  - Espace réduit (256 symboles)
  - Distribution non uniforme
  - Codebook compact
- 🎓 **L'ordre des optimisations est crucial**

### 🚀 Utilisation
```bash
jupyter notebook TP3_Huffman/Tp3.ipynb
```

---

## 📊 Comparaison Globale des Techniques

### Tableau Récapitulatif

| Technique | Dataset | Compression | Perte Précision | Accélération | Complexité |
|-----------|---------|-------------|-----------------|--------------|------------|
| **Pruning** | Fashion-MNIST | 91.4% | <1% | 89.7% | ⭐⭐ Moyenne |
| **Quantization PTQ** | CIFAR-10 | 91.5% | <0.1% | 87.3% | ⭐ Facile |
| **Quantization QAT** | CIFAR-10 | 91.5% | +0.4% (gain!) | 87.9% | ⭐⭐⭐ Difficile |
| **Huffman seul** | Fashion-MNIST | -420% ❌ | - | - | ⭐⭐ Moyenne |
| **INT8 + Huffman** | Fashion-MNIST | 92.3% | 0% | ~90% | ⭐⭐⭐ Difficile |

### Graphique de Compression

```
Taille Relative (%)
100% ████████████████████████████████████████ Float32 Baseline
  9% ████                                      Pruning + TFLite
  8% ███                                       PTQ / QAT
  8% ███                                       INT8 + Huffman
```

---

## 🎓 Concepts Clés

### 1. Pruning (Élagage)
```
Principe : Supprimer les poids les moins importants
Méthode : Percentile-based (50% des poids à zéro)
Avantage : Réduction du nombre d'opérations
Format : TFLite nécessaire pour compression réelle
```

### 2. Quantization (Quantification)
```
Principe : Réduction de précision (32 bits → 8 bits)
Types : 
  - PTQ : Après entraînement (rapide)
  - QAT : Pendant entraînement (meilleure précision)
Avantage : Compression 4x minimum + accélération hardware
```

### 3. Huffman Coding
```
Principe : Codes de longueur variable selon fréquence
Condition : Distribution non uniforme des valeurs
Synergie : Efficace sur INT8, inefficace sur Float32
Format : Nécessite décompression avant utilisation
```

---

## 🔄 Pipeline d'Optimisation Optimal

### Approche Recommandée

```mermaid
graph LR
    A[Modèle Float32] --> B[Pruning 50%]
    B --> C[Fine-tuning]
    C --> D[Quantization QAT]
    D --> E[Conversion TFLite INT8]
    E --> F[Huffman Coding]
    F --> G[Modèle Final Optimisé]
```

### Résultat Attendu

| Étape | Taille | Gain Cumulatif |
|-------|--------|----------------|
| Float32 Original | 3.0 MB | - |
| + Pruning | 3.0 MB | 0% (H5) |
| + TFLite | 0.3 MB | **90%** |
| + INT8 | 0.25 MB | **91.7%** |
| + Huffman | 0.23 MB | **92.3%** |

---

## 🛠️ Prérequis et Installation

### Environnement Python
```bash
python >= 3.8
```

### Dépendances
```bash
pip install tensorflow>=2.13
pip install numpy
pip install matplotlib
pip install tensorflow-model-optimization
```

### Installation Complète
```bash
git clone https://github.com/your-repo/EdgeAI-TPs.git
cd EdgeAI-TPs
pip install -r requirements.txt
```

---

## 🚀 Démarrage Rapide

### TP1 - Pruning
```bash
cd TP1_Pruning
jupyter notebook Tp_Pruning.ipynb
# Exécuter toutes les cellules
```

### TP2 - Quantization
```bash
cd TP2_Quantization
jupyter notebook TP2.ipynb
# Exécuter toutes les cellules
```

### TP3 - Huffman
```bash
cd TP3_Huffman
jupyter notebook Tp3.ipynb
# Exécuter toutes les cellules
```

---

## 🎯 Cas d'Usage par Technique

### Pruning
- ✅ Modèles avec beaucoup de paramètres redondants
- ✅ Applications nécessitant latence minimale
- ✅ Edge devices avec capacité de calcul limitée

### Quantization (PTQ)
- ✅ Déploiement rapide sans réentraînement
- ✅ Prototypage et tests d'optimisation
- ✅ Modèles déjà bien entraînés

### Quantization (QAT)
- ✅ Besoin de précision maximale en INT8
- ✅ Temps de développement disponible
- ✅ Applications critiques (santé, finance)

### Huffman Coding
- ✅ Stockage long terme de modèles
- ✅ Distribution OTA (Over-The-Air)
- ✅ Applications avec multiples modèles
- ❌ Non recommandé pour latence critique

---

## 📈 Métriques de Performance

### Compression
```
Technique          Taille Originale  →  Taille Finale  =  Compression
Pruning + TFLite   1215 KB          →  104 KB         =  91.4%
PTQ INT8           3792 KB          →  323 KB         =  91.5%
QAT INT8           3792 KB          →  323 KB         =  91.5%
INT8 + Huffman     2610 KB          →  200 KB         =  92.3%
```

### Accélération
```
Technique          Latence Baseline  →  Latence Opt.  =  Speedup
Pruning + TFLite   0.39 ms          →  0.04 ms       =  9.75x
PTQ INT8           5.76 ms          →  0.73 ms       =  7.89x
QAT INT8           5.76 ms          →  0.70 ms       =  8.23x
```

### Précision
```
Technique          Accuracy Baseline  →  Accuracy Opt.  =  Δ
Pruning            86.98%            →  86.50%         =  -0.48%
PTQ                73.64%            →  73.56%         =  -0.08%
QAT                73.64%            →  73.99%         =  +0.35%
INT8 + Huffman     90.27%            →  90.40%         =  +0.13%
```

---

## 🔬 Expérimentations Avancées

### Combiner les Techniques
```python
# Pipeline complet
model = train_model()                    # Entraînement
model = apply_pruning(model, 0.5)        # 50% sparsity
model = fine_tune(model)                 # Recovery
model = apply_qat(model)                 # Quantization-aware
tflite = convert_to_tflite_int8(model)   # Conversion INT8
compressed = huffman_encode(tflite)      # Compression finale
```

### Hyperparamètres à Explorer
- **Pruning** : Sparsity (30%, 50%, 70%, 90%)
- **Quantization** : Calibration dataset size
- **Huffman** : Symbol space reduction strategies

---

## 📚 Ressources et Références

### Documentation Officielle
- [TensorFlow Model Optimization](https://www.tensorflow.org/model_optimization)
- [TensorFlow Lite Guide](https://www.tensorflow.org/lite/guide)
- [Pruning API](https://www.tensorflow.org/model_optimization/guide/pruning)
- [Quantization Guide](https://www.tensorflow.org/lite/performance/post_training_quantization)

### Papers de Référence
- "Learning both Weights and Connections for Efficient Neural Networks" (Han et al., 2015)
- "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference" (Jacob et al., 2018)
- "Data Compression Using Huffman Coding" (Huffman, 1952)

### Datasets
- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)

---

## ⚠️ Limitations et Considérations

### Pruning
- Format H5 ne compresse pas la sparsité
- Besoin de TFLite pour gains réels
- Peut nécessiter fine-tuning

### Quantization
- Légère perte de précision possible (PTQ)
- QAT nécessite temps de réentraînement
- Hardware doit supporter INT8

### Huffman
- **Inefficace sur Float32** (distribution uniforme)
- Overhead de décompression
- Nécessite stocker le codebook

---

## 🏆 Résultats Finaux

### Meilleure Compression : **INT8 + Huffman (92.3%)**
```
2.61 MB → 0.20 MB
Précision maintenue : 90.4%
```

### Meilleure Accélération : **Pruning + TFLite (9.75x)**
```
0.39 ms → 0.04 ms
Précision maintenue : 86.5%
```

### Meilleur Compromis : **QAT INT8**
```
Compression : 91.5%
Accélération : 8.23x
Précision : +0.35% (gain!)
```

---

## 🎯 Conclusion

Ces trois TPs démontrent l'importance de :

1. ✅ **Choisir la bonne technique** selon le cas d'usage
2. ✅ **Combiner les approches** pour résultats optimaux
3. ✅ **Respecter l'ordre** des optimisations (INT8 avant Huffman)
4. ✅ **Mesurer l'impact** sur taille, vitesse et précision
5. ✅ **Valider sur hardware cible** (edge device)

**Message clé** : L'optimisation de modèles pour Edge AI nécessite une approche systématique combinant plusieurs techniques complémentaires.

---

## 👥 Auteurs

Projet de TPs pour l'apprentissage des techniques d'optimisation de modèles de deep learning pour Edge AI.

## 📄 Licence

Ce projet est à usage éducatif.

---

## 🤝 Contribution

Les améliorations et suggestions sont les bienvenues ! N'hésitez pas à :
- 🐛 Signaler des bugs
- 💡 Proposer de nouvelles expérimentations
- 📖 Améliorer la documentation
- 🚀 Ajouter de nouveaux TPs

---

**Happy Edge AI Optimization! 🚀**