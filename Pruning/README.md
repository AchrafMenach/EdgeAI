# TP Pruning - Optimisation de Modèles de Deep Learning

## 📋 Description

Ce projet démontre l'application du **pruning** (élagage) sur un réseau de neurones pour réduire sa taille et améliorer ses performances d'inférence tout en maintenant une précision élevée. Le pruning consiste à supprimer les connexions (poids) les moins importantes du réseau.

## 🎯 Objectifs

- Entraîner un modèle de classification sur Fashion-MNIST
- Appliquer une technique de pruning manuel (50% sparsity)
- Convertir le modèle optimisé en TensorFlow Lite
- Comparer les performances (taille, précision, vitesse) entre les différentes versions

## 🛠️ Technologies Utilisées

- **TensorFlow / Keras** - Framework de deep learning
- **NumPy** - Calculs numériques
- **Fashion-MNIST** - Dataset de classification d'images de vêtements
- **TensorFlow Lite** - Optimisation pour déploiement sur appareils mobiles/embarqués

## 📊 Dataset

**Fashion-MNIST** contient 70,000 images en niveaux de gris (28x28 pixels) réparties en 10 classes :
- T-shirt/top, Pantalon, Pull, Robe, Manteau, Sandale, Chemise, Basket, Sac, Bottine

## 🏗️ Architecture du Modèle

```
Flatten (28x28 → 784)
    ↓
Dense (128 neurones, ReLU)
    ↓
Dense (10 neurones, Softmax)
```

**Paramètres totaux** : 101,770 (~397 KB)

## 🔄 Workflow du TP

### Étape 1 : Chargement des Données
- Téléchargement de Fashion-MNIST
- Normalisation des pixels (0-1)

### Étape 2 : Création du Modèle Original
- Réseau simple à 2 couches denses
- Compilation avec Adam optimizer

### Étape 3 : Entraînement Initial
- 10 époques
- Batch size : 128
- Validation split : 10%
- Sauvegarde en `model_original.h5`

### Étape 4 : Application du Pruning Manuel
- **Méthode** : Percentile-based pruning
- **Sparsity** : 50% (la moitié des poids mis à zéro)
- **Critère** : Suppression des poids avec les plus petites valeurs absolues
- Fine-tuning sur 5 époques pour récupérer la précision

### Étape 5 : Sauvegarde du Modèle Pruné
- Format Keras : `model_pruned.h5`

### Étape 6 : Conversion TensorFlow Lite
- Optimisation avec `tf.lite.Optimize.DEFAULT`
- Sauvegarde en `model_pruned.tflite`

### Étape 7 : Évaluation et Comparaison
- Mesure de la taille des fichiers
- Test de précision (accuracy)
- Benchmark du temps d'inférence

## 📈 Résultats Attendus

### Taille des Modèles
| Modèle | Taille | Réduction |
|--------|--------|-----------|
| Original (H5) | ~1215 KB | - |
| Pruné (H5) | ~1215 KB | 0% |
| Pruné (TFLite) | ~104 KB | **91.4%** |

### Précision (Accuracy)
| Modèle | Accuracy | Différence |
|--------|----------|------------|
| Original | ~0.87 | - |
| Pruné (H5) | ~0.87 | ±0.001 |
| Pruné (TFLite) | ~0.86 | -0.005 |

### Vitesse d'Inférence
| Modèle | Temps/image | Amélioration |
|--------|-------------|--------------|
| Original | ~0.39 ms | - |
| Pruné (H5) | ~0.33 ms | +16% |
| Pruné (TFLite) | ~0.04 ms | **+90%** |

## 🚀 Installation et Exécution

### Prérequis
```bash
pip install tensorflow numpy jupyter
```

### Exécution
```bash
jupyter notebook Tp_Pruning.ipynb
```

Ou exécuter toutes les cellules séquentiellement dans Jupyter.

## 📁 Fichiers Générés

Après exécution du notebook, vous obtiendrez :

1. **model_original.h5** - Modèle original entraîné
2. **model_pruned.h5** - Modèle après pruning et fine-tuning
3. **model_pruned.tflite** - Modèle optimisé pour déploiement mobile

## 💡 Points Clés

### Avantages du Pruning
- ✅ Réduction drastique de la taille du modèle (91% avec TFLite)
- ✅ Accélération de l'inférence (jusqu'à 90%)
- ✅ Perte minimale de précision (<1%)
- ✅ Idéal pour déploiement sur appareils à ressources limitées

### Limitations
- ⚠️ Le format H5 ne bénéficie pas de la compression (poids à zéro non compressés)
- ⚠️ La conversion TFLite est nécessaire pour voir les gains de taille
- ⚠️ Nécessite un fine-tuning après pruning pour maintenir la précision

## 🔍 Technique de Pruning Utilisée

**Pruning par Magnitude (Percentile-based)**
```python
threshold = np.percentile(np.abs(weights), 50)
pruned_weights = np.where(np.abs(weights) < threshold, 0, weights)
```

Cette méthode :
1. Calcule le 50ème percentile des valeurs absolues des poids
2. Met à zéro tous les poids en dessous de ce seuil
3. Préserve les 50% de poids les plus importants

## 📚 Concepts Théoriques

- **Sparsity** : Proportion de poids nuls dans le réseau
- **Magnitude-based pruning** : Élagage basé sur l'amplitude des poids
- **Fine-tuning** : Réentraînement léger après pruning
- **Quantization** : Technique complémentaire utilisée par TFLite

## 🎓 Cas d'Usage

Ce type d'optimisation est crucial pour :
- 📱 Applications mobiles (iOS, Android)
- 🤖 Systèmes embarqués (IoT, edge devices)
- ⚡ Applications nécessitant une faible latence
- 💾 Environnements avec contraintes de mémoire

## 📖 Références

- [TensorFlow Model Optimization](https://www.tensorflow.org/model_optimization)
- [TensorFlow Lite Guide](https://www.tensorflow.org/lite/guide)
- [Fashion-MNIST Dataset](https://github.com/zalandoresearch/fashion-mnist)

## 👥 Auteur

Projet de TP pour l'apprentissage des techniques d'optimisation de modèles de deep learning.

## 📄 Licence

Ce projet est à usage éducatif.