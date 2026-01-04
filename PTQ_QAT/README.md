# TP Quantization - Optimisation de Modèles CNN pour Edge AI

## 📋 Description

Ce projet explore deux techniques de **quantization** pour optimiser un réseau de neurones convolutif (CNN) destiné au déploiement sur des appareils à ressources limitées. La quantization consiste à réduire la précision des poids et activations du modèle (de Float32 à Int8) pour diminuer la taille du modèle et accélérer l'inférence tout en maintenant une précision acceptable.

## 🎯 Objectifs

- Entraîner un modèle CNN de référence sur CIFAR-10
- Appliquer la **Post-Training Quantization (PTQ)**
- Appliquer la **Quantization-Aware Training (QAT)**
- Comparer les performances (précision, taille, latence) des trois approches

## 🛠️ Technologies Utilisées

- **TensorFlow / Keras** - Framework de deep learning
- **TensorFlow Lite** - Conversion et optimisation pour edge devices
- **TensorFlow Model Optimization Toolkit** - Outils de quantization
- **NumPy** - Calculs numériques
- **Matplotlib** - Visualisation des résultats

## 📊 Dataset

**CIFAR-10** contient 60,000 images couleur 32x32 pixels réparties en 10 classes :
- Avion, Automobile, Oiseau, Chat, Cerf, Chien, Grenouille, Cheval, Bateau, Camion

**Split** :
- Training : 45,000 images
- Validation : 5,000 images
- Test : 10,000 images

## 🏗️ Architecture du Modèle

```
Conv2D (32 filtres, 3x3) + ReLU
    ↓
MaxPooling2D (2x2)
    ↓
Conv2D (64 filtres, 3x3) + ReLU
    ↓
MaxPooling2D (2x2)
    ↓
Conv2D (64 filtres, 3x3) + ReLU
    ↓
Flatten
    ↓
Dense (64 neurones, ReLU)
    ↓
Dropout (0.5)
    ↓
Dense (10 neurones, Softmax)
```

**Paramètres totaux** : ~101,770 paramètres

## 🔄 Workflow du TP

### Étape 1 : Modèle de Base (Float32)
- Chargement et préparation de CIFAR-10
- Construction du CNN avec couches convolutives
- Entraînement sur 20 époques (batch size: 128)
- Évaluation et sauvegarde (`baseline_model.h5`)

### Étape 2 : Post-Training Quantization (PTQ)
- **Principe** : Quantization après l'entraînement
- Conversion du modèle avec `tf.lite.Optimize.DEFAULT`
- Utilisation d'un dataset de calibration (100 échantillons)
- Tentative de quantization full INT8 (input/output)
- Fallback vers dynamic range quantization si nécessaire
- Sauvegarde du modèle TFLite (`model_ptq.tflite`)

### Étape 3 : Quantization-Aware Training (QAT)
- **Principe** : Simulation de la quantization pendant l'entraînement
- Application de `tfmot.quantization.keras.quantize_model()`
- Fine-tuning sur 10 époques avec quantization awareness
- Conversion en TFLite avec optimisations
- Sauvegarde du modèle TFLite (`model_qat.tflite`)

### Étape 4 : Évaluation et Comparaison
- Mesure de la précision (accuracy) sur le test set
- Calcul de la taille des modèles (KB)
- Benchmark de la latence d'inférence (ms/image)
- Génération de tableaux comparatifs et graphiques

## 📈 Résultats Attendus

### Comparaison des Métriques

| Modèle | Accuracy | Taille | Latence | Compression |
|--------|----------|--------|---------|-------------|
| **Baseline (Float32)** | ~73.6% | ~3792 KB | ~5.76 ms | 1.0x |
| **PTQ (Int8)** | ~73.6% | ~323 KB | ~0.73 ms | **11.7x** |
| **QAT (Int8)** | ~74.0% | ~323 KB | ~0.70 ms | **11.7x** |

### Observations Clés

✅ **PTQ** :
- Compression : ~91.5%
- Accélération : ~87.3%
- Perte de précision : <0.1%
- Implémentation simple et rapide

✅ **QAT** :
- Compression : ~91.5%
- Accélération : ~87.9%
- **Meilleure précision** que PTQ (+0.4%)
- Nécessite un réentraînement partiel

## 🚀 Installation et Exécution

### Prérequis
```bash
pip install tensorflow numpy matplotlib tensorflow-model-optimization
```

### Exécution
```bash
jupyter notebook TP2.ipynb
```

Ou exécuter toutes les cellules séquentiellement dans Jupyter.

## 📁 Fichiers Générés

Après exécution du notebook :

1. **baseline_model.h5** (~3.70 MB) - Modèle Float32 original
2. **model_ptq.tflite** (~323 KB) - Modèle avec PTQ
3. **model_qat.tflite** (~323 KB) - Modèle avec QAT
4. **results.json** - Métriques détaillées en format JSON
5. **training_curves.png** - Courbes d'apprentissage
6. **comparison_results.png** - Graphiques comparatifs

## 💡 Concepts Théoriques

### Post-Training Quantization (PTQ)
- Quantization appliquée **après** l'entraînement
- Conversion Float32 → Int8 des poids et activations
- Utilise un dataset de calibration pour déterminer les plages de valeurs
- **Avantage** : Simple et rapide à implémenter
- **Inconvénient** : Peut perdre légèrement en précision

### Quantization-Aware Training (QAT)
- Quantization **simulée** pendant l'entraînement
- Le modèle "apprend" à être quantizé
- Fake quantization nodes insérés dans le graphe
- **Avantage** : Meilleure précision que PTQ
- **Inconvénient** : Nécessite réentraînement (plus coûteux)

### Dynamic Range Quantization
- Quantization des poids uniquement (pas des activations)
- Utilisée comme fallback si la quantization full INT8 échoue
- Bon compromis taille/précision

## 🎯 Cas d'Usage

Ces techniques d'optimisation sont essentielles pour :

- 📱 **Applications mobiles** (Android, iOS)
- 🤖 **Systèmes embarqués** (IoT, Raspberry Pi, Edge TPU)
- ⚡ **Applications temps réel** (détection, classification)
- 💾 **Environnements à mémoire limitée**
- 🔋 **Appareils à faible consommation**

## 🔍 Détails Techniques

### Conversion TFLite avec PTQ
```python
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
tflite_model = converter.convert()
```

### Application de QAT
```python
import tensorflow_model_optimization as tfmot
qat_model = tfmot.quantization.keras.quantize_model(model)
# Fine-tuning avec quantization awareness
qat_model.fit(x_train, y_train, epochs=10)
```

## 📊 Analyse des Résultats

### Pourquoi QAT est légèrement meilleur que PTQ ?
- Le modèle s'adapte aux effets de la quantization pendant l'entraînement
- Les poids sont optimisés pour être efficaces en Int8
- Compense mieux les erreurs d'arrondissement

### Compromis à considérer
- **PTQ** : Rapide, bon pour prototypage
- **QAT** : Meilleur si on peut se permettre le réentraînement

## 🎓 Ressources et Références

- [TensorFlow Model Optimization](https://www.tensorflow.org/model_optimization)
- [TensorFlow Lite Quantization](https://www.tensorflow.org/lite/performance/post_training_quantization)
- [Quantization-Aware Training](https://www.tensorflow.org/model_optimization/guide/quantization/training)
- [CIFAR-10 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)

## 🔧 Troubleshooting

**Problème** : Erreur "representative_dataset must be specified"
- **Solution** : Le notebook gère ce cas avec un fallback vers dynamic range quantization

**Problème** : Module tfmot non trouvé
- **Solution** : `pip install tensorflow-model-optimization`

**Problème** : Latence très lente
- **Solution** : Vérifier que TFLite est bien utilisé, pas le modèle Keras

## 🏆 Conclusion

Ce TP démontre l'efficacité de la quantization pour :
- ✅ Réduire drastiquement la taille des modèles (~91%)
- ✅ Accélérer significativement l'inférence (~87%)
- ✅ Maintenir une précision acceptable (<1% de perte)
- ✅ Permettre le déploiement sur edge devices

La quantization est une technique **indispensable** pour déployer des modèles de deep learning sur des appareils à ressources limitées.

## 👥 Auteur

Projet de TP pour l'apprentissage des techniques de quantization et d'optimisation de modèles pour Edge AI.

## 📄 Licence

Ce projet est à usage éducatif.