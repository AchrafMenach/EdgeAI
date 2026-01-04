# TP3 - Compression de Modèles avec Huffman Coding

## 📋 Description

Ce projet explore l'utilisation du **codage de Huffman** pour compresser des modèles de deep learning, en complément de la quantization INT8. Le codage de Huffman est un algorithme de compression sans perte qui exploite la distribution des valeurs pour réduire la taille du modèle en utilisant des codes de longueur variable.

## 🎯 Objectifs

- Entraîner un CNN de base sur Fashion-MNIST
- Appliquer la **quantization INT8** avec TensorFlow Lite
- Implémenter le **codage de Huffman** sur les poids du modèle
- Combiner quantization INT8 + Huffman pour une compression maximale
- Comparer les performances (taille, précision) des différentes approches

## 🛠️ Technologies Utilisées

- **TensorFlow / Keras** - Framework de deep learning
- **TensorFlow Lite** - Quantization INT8
- **NumPy** - Calculs numériques
- **Python Collections** - Counter pour analyse de fréquences
- **Heapq** - Implémentation de l'arbre de Huffman
- **Pickle** - Sérialisation des données compressées

## 📊 Dataset

**Fashion-MNIST** : 70,000 images en niveaux de gris (28x28 pixels)
- Training : 54,000 images
- Validation : 6,000 images
- Test : 10,000 images
- 10 classes : vêtements et accessoires

## 🏗️ Architecture du Modèle

```
Conv2D (32 filtres, 3x3, ReLU)
    ↓
MaxPooling2D (2x2)
    ↓
Conv2D (64 filtres, 3x3, ReLU)
    ↓
MaxPooling2D (2x2)
    ↓
Flatten
    ↓
Dense (128 neurones, ReLU)
    ↓
Dense (10 neurones, Softmax)
```

**Paramètres** : ~600K paramètres

## 🔄 Workflow du TP

### Étape 1 : Modèle de Base (Float32)
```python
# Architecture CNN simple
model = keras.Sequential([
    layers.Conv2D(32, 3, activation="relu", input_shape=(28, 28, 1)),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax"),
])
```
- Entraînement : 10 époques, batch size 128
- Sauvegarde : `base_float32.h5` (~2.61 MB)
- Accuracy : ~90.3%

### Étape 2 : Codage de Huffman sur Poids Float32

#### Principe du Codage de Huffman
Le codage de Huffman est un algorithme de compression qui assigne des codes courts aux valeurs fréquentes et des codes longs aux valeurs rares.

#### Implémentation
```python
class HuffmanNode:
    def __init__(self, value=None, freq=0, left=None, right=None):
        self.value = value
        self.freq = freq
        self.left = left
        self.right = right
```

**Étapes** :
1. Extraction des poids du modèle
2. Arrondi à 6 décimales pour réduire l'espace des symboles
3. Construction de l'arbre de Huffman basé sur les fréquences
4. Génération du codebook (symbole → code binaire)
5. Encodage des poids en bitstring
6. Conversion en bytes avec padding

**Résultat** : `weights_huffman.pkl` (~13.60 MB)

⚠️ **Problème observé** : La compression Huffman seule sur les poids Float32 **augmente** la taille du fichier de 520% !

**Raison** : Les valeurs Float32 ont une distribution très uniforme, ce qui rend le codage de Huffman inefficace. De plus, le dictionnaire (codebook) doit être stocké, ce qui ajoute une surcharge importante.

### Étape 3 : Quantization INT8 avec TFLite

```python
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
```

- Calibration sur 100 échantillons
- Quantization full INT8 (poids + activations)
- Sauvegarde : `model_int8.tflite` (~0.22 MB)
- Accuracy : ~90.4% (légère amélioration !)

### Étape 4 : INT8 + Huffman (Approche Combinée)

Applique le codage de Huffman sur le modèle INT8 :

```python
# Lire le modèle INT8 en bytes
tflite_bytes = open("model_int8.tflite", "rb").read()

# Construire Huffman sur les octets (0-255)
root = build_huffman_tree(list(tflite_bytes))
codebook = build_codes(root)

# Encoder et sauvegarder
encoded = "".join(codebook[b] for b in tflite_bytes)
```

- Sauvegarde : `model_int8_huffman.bin` (~0.20 MB)
- Réduction supplémentaire : ~9% par rapport à INT8 seul

## 📈 Résultats et Comparaisons

### Tableau Récapitulatif

| Modèle | Taille (MB) | Accuracy | Compression vs Float32 | Observations |
|--------|-------------|----------|------------------------|--------------|
| **Float32 (baseline)** | 2.61 | 90.3% | - | Référence |
| **Float32 + Huffman** | 13.60 | - | **-420%** ❌ | Augmentation de taille ! |
| **INT8 (TFLite)** | 0.22 | 90.4% | **91.4%** ✅ | Meilleure compression |
| **INT8 + Huffman** | 0.20 | 90.4% | **92.2%** ✅ | Compression maximale |

### Analyse des Résultats

#### ✅ Succès
1. **Quantization INT8** : Réduction drastique de 91.4% avec maintien de la précision
2. **INT8 + Huffman** : Gain supplémentaire de ~0.8% (0.02 MB économisés)
3. **Précision préservée** : L'accuracy reste stable autour de 90.3-90.4%

#### ❌ Échec
1. **Huffman sur Float32** : Augmentation de 520% de la taille !
   - **Raison** : Distribution uniforme des valeurs Float32
   - **Surcharge** : Stockage du codebook très volumineux
   - **Conclusion** : Huffman inefficace sur données haute précision

### Pourquoi INT8 + Huffman fonctionne mieux ?

```
Float32 :
- Espace des valeurs : ~2^32 symboles possibles
- Distribution : Très uniforme (mauvais pour Huffman)
- Codebook : Énorme (stockage prohibitif)

INT8 :
- Espace des valeurs : 256 symboles (0-255)
- Distribution : Non uniforme (certains bytes plus fréquents)
- Codebook : Petit (256 entrées maximum)
```

## 💡 Enseignements Clés

### 1. L'ordre des optimisations compte
```
❌ Float32 → Huffman = Pire
✅ Float32 → INT8 → Huffman = Meilleur
```

### 2. Huffman nécessite des conditions favorables
- Petit espace de symboles (≤ 256 pour INT8)
- Distribution non uniforme des valeurs
- Redondance dans les données

### 3. Quantization INT8 est fondamentale
- Réduit l'espace des symboles de 2^32 → 256
- Crée des redondances exploitables par Huffman
- Permet un codebook compact

## 🔧 Code Détaillé

### Construction de l'Arbre de Huffman
```python
def build_huffman_tree(values):
    freq = Counter(values)
    heap = [HuffmanNode(v, f) for v, f in freq.items()]
    heapq.heapify(heap)
    
    while len(heap) > 1:
        n1 = heapq.heappop(heap)
        n2 = heapq.heappop(heap)
        merged = HuffmanNode(None, n1.freq + n2.freq, n1, n2)
        heapq.heappush(heap, merged)
    
    return heap[0]
```

### Génération du Codebook
```python
def build_codes(node, prefix="", codebook=None):
    if codebook is None:
        codebook = {}
    if node.value is not None:
        codebook[node.value] = prefix
        return codebook
    build_codes(node.left, prefix + "0", codebook)
    build_codes(node.right, prefix + "1", codebook)
    return codebook
```

### Conversion Bits → Bytes
```python
def bits_to_bytes(bits):
    padding = (8 - len(bits) % 8) % 8
    bits_padded = bits + "0" * padding
    b = int(bits_padded, 2).to_bytes(len(bits_padded) // 8, byteorder="big")
    return b, padding
```

## 🚀 Installation et Exécution

### Prérequis
```bash
pip install tensorflow numpy
```

### Exécution
```bash
jupyter notebook Tp3.ipynb
```

## 📁 Structure des Fichiers

```
models/
├── base_float32.h5           # 2.61 MB - Modèle original
├── weights_huffman.pkl        # 13.60 MB - Huffman sur Float32 ❌
├── model_int8.tflite          # 0.22 MB - Quantization INT8 ✅
└── model_int8_huffman.bin     # 0.20 MB - INT8 + Huffman ✅
```

## 🎓 Concepts Théoriques

### Codage de Huffman
- **Type** : Compression sans perte
- **Principe** : Codes de longueur variable
- **Avantage** : Optimal pour distribution non uniforme
- **Inconvénient** : Nécessite stocker le codebook

### Quantization INT8
- **Type** : Compression avec perte (contrôlée)
- **Principe** : Réduction de précision 32 bits → 8 bits
- **Avantage** : Réduction 4x de la taille minimum
- **Inconvénient** : Légère perte de précision possible

### Synergie Quantization + Huffman
1. INT8 réduit l'espace des symboles
2. Crée des redondances exploitables
3. Huffman compresse les redondances
4. Gain cumulatif > somme des gains individuels

## 📊 Métriques de Performance

### Compression
- **Float32 → INT8** : 11.86x (91.4%)
- **INT8 → INT8+Huffman** : 1.10x (9.1%)
- **Float32 → INT8+Huffman** : 13.05x (92.3%)

### Précision
- **Float32** : 90.27%
- **INT8** : 90.40% (+0.13%)
- **INT8+Huffman** : 90.40% (identique)

### Taille des Fichiers
```
Float32:           2.61 MB ████████████████████████████
INT8:              0.22 MB ███
INT8+Huffman:      0.20 MB ██
```

## ⚠️ Limitations et Pièges

### 1. Huffman n'est pas toujours bénéfique
```python
# ❌ Mauvais cas : Float32 avec distribution uniforme
huffman(float32_weights)  # Taille augmente !

# ✅ Bon cas : INT8 avec redondances
huffman(int8_weights)     # Taille diminue
```

### 2. Surcharge du Codebook
- Le dictionnaire Huffman doit être stocké
- Pour Float32 : Dictionnaire énorme (millions d'entrées)
- Pour INT8 : Dictionnaire petit (256 entrées max)

### 3. Décompression nécessaire
- Le modèle doit être décompressé avant utilisation
- Overhead de temps à l'initialisation
- Pas adapté si latence critique

## 🎯 Cas d'Usage

### Recommandé pour :
- 💾 **Stockage long terme** de modèles
- 📡 **Transfert réseau** (download d'apps)
- 🔄 **Distribution OTA** (Over-The-Air)
- 📱 **Apps avec multiples modèles**

### Non recommandé pour :
- ⚡ **Latence critique** (overhead décompression)
- 🔥 **Modèles chargés fréquemment**
- 🎮 **Applications temps réel strict**

## 🔬 Expérimentations Possibles

### Améliorer la Compression
1. **Quantization plus agressive** : INT4, INT2
2. **Pruning avant Huffman** : Éliminer poids nuls
3. **Autres algorithmes** : Arithmetic coding, LZ77
4. **Dictionnaire partagé** : Huffman sur batch de modèles

### Analyser les Patterns
```python
# Analyser distribution des valeurs INT8
from collections import Counter
byte_freq = Counter(tflite_bytes)
# Identifier les valeurs les plus fréquentes
```

## 📚 Références

- [Huffman Coding - Wikipedia](https://en.wikipedia.org/wiki/Huffman_coding)
- [TensorFlow Lite Quantization](https://www.tensorflow.org/lite/performance/post_training_quantization)
- [Data Compression Techniques](https://en.wikipedia.org/wiki/Data_compression)
- Fashion-MNIST Dataset

## 🏆 Conclusion

Ce TP démontre que :

✅ **La quantization INT8 est essentielle** pour la compression
✅ **Huffman apporte un gain marginal** sur INT8 (~9%)
❌ **Huffman seul sur Float32 est contre-productif** (+420%)

**Leçon principale** : Combiner plusieurs techniques d'optimisation dans le bon ordre est crucial pour obtenir les meilleurs résultats.

**Pipeline optimal** :
```
Float32 → INT8 → Huffman → Déploiement
  2.61 MB   0.22 MB   0.20 MB
```

## 👥 Auteur

Projet de TP pour l'apprentissage des techniques de compression de modèles de deep learning pour Edge AI.

## 📄 Licence

Ce projet est à usage éducatif.