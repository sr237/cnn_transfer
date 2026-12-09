# Neural Style Transfer using CNNs

Neural Style Transfer (NST) is a computer vision technique that combines the **content of one image** with the **artistic style of another image** to generate a new image.

This project implements Neural Style Transfer using a pre-trained **VGG-19 Convolutional Neural Network** and PyTorch. It uses the feature representations learned by CNN layers to preserve the content of an original image while transferring the textures, patterns, and artistic characteristics of a style image.

## 🎨 How It Works

The model takes three images:

- **Content Image:** The original image whose structure and objects we want to preserve.
- **Style Image:** The painting or artistic image whose visual style we want to transfer.
- **Generated Image:** The output image that is iteratively optimized to combine both.

The generated image is updated over multiple iterations to minimize the difference between its content and style representations and those of the reference images.

## 🧠 Model Architecture

We use a pre-trained VGG-19 network, removing its fully connected layers and retaining only the convolutional feature extractor.

Instead of training the CNN, we use its pre-trained weights to extract meaningful visual features.

### Feature Extraction Layers

| Purpose | VGG-19 Layer | Feature Representation |
|---|---|---|
| Content | `conv4_2` | High-level structures and objects |
| Style | `conv1_1` | Low-level textures and patterns |
| Style | `conv2_1` | Texture combinations |
| Style | `conv3_1` | Intermediate visual patterns |
| Style | `conv4_1` | Complex textures |
| Style | `conv5_1` | High-level style patterns |

The network weights remain frozen throughout the process. Only the generated image is optimized.

## ⚙️ Loss Functions

The objective is to minimize a weighted combination of content loss and style loss.

\[
L_{total} = \alpha L_{content} + \beta L_{style}
\]

Where:
- \(\alpha\) controls the importance of content preservation.
- \(\beta\) controls the importance of style transfer.

### 1. Content Loss

Content loss measures the difference between the feature representations of the content image and generated image at `conv4_2`.

It uses Mean Squared Error (MSE):

\[
L_{content} = \frac{1}{2}\sum_{i,j}(F_{ij}-P_{ij})^2
\]

Here, \(F\) represents generated image features and \(P\) represents content image features.

### 2. Style Loss

Style loss measures the difference between the artistic styles of the generated and reference style images.

It uses a **Gram Matrix** to capture correlations between different feature maps.

For a feature matrix \(F\), the Gram Matrix is calculated as:

\[
G = FF^T
\]

The Gram matrix captures how strongly different filters activate together, representing texture and style information independent of the exact spatial arrangement of objects.

Style loss is calculated by comparing the Gram matrices:

\[
E_l = \frac{1}{4C_l^2(H_lW_l)^2}
\sum_{i,j}(G_{ij}^{generated}-G_{ij}^{style})^2
\]

The total style loss is the weighted sum of losses across multiple convolutional layers.

## 🔄 Implementation Workflow

1. Load the content and style images.
2. Resize both images to `224 × 224` and convert them into PyTorch tensors.
3. Load pre-trained VGG-19 and extract the required convolutional layers.
4. Extract content features from `conv4_2`.
5. Extract style features from `conv1_1`, `conv2_1`, `conv3_1`, `conv4_1`, and `conv5_1`.
6. Initialize the generated image as a clone of the content image.
7. Perform a forward pass using the generated image.
8. Calculate content loss and style loss.
9. Combine both losses and perform backpropagation.
10. Use Adam optimizer to update the generated image.
11. Save intermediate outputs to observe the style transfer process.

**Important:** Backpropagation updates only the generated image. The pre-trained VGG-19 weights are not modified.

## 🛠️ Tech Stack

- Python
- PyTorch
- Torchvision
- VGG-19
- Pillow (PIL)

## 📁 Project Structure

```text
Neural-Style-Transfer/
│
├── images/
│   ├── content.jpg
│   └── style.jpg
│
├── outputs/
│   ├── 0.png
│   ├── 200.png
│   ├── 400.png
│   └── ...
│
├── main.py
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd Neural-Style-Transfer
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install torch torchvision pillow
```

### 4. Prepare Input Images

Place your images inside the `images/` directory:

- `content.jpg` – Image whose content should be preserved.
- `style.jpg` – Image whose artistic style should be transferred.

### 5. Run the Project

```bash
python main.py
```

The generated images will be saved in the `outputs/` directory at regular intervals.

## 🔧 Hyperparameters

The implementation uses the following initial settings:

| Parameter | Value |
|---|---:|
| Input Image Size | 224 × 224 |
| Total Iterations | 6000 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Content Weight (α) | 1 |
| Style Weight (β) | 0.01 |
| Output Saving Interval | 200 iterations |
| CNN Architecture | VGG-19 |

These parameters can be adjusted to experiment with different levels of content preservation and style transfer.

## 💡 Key Learnings

- Understanding how CNNs learn hierarchical visual representations.
- Using pre-trained VGG-19 as a feature extractor.
- Understanding the difference between content and style representations.
- Implementing Gram Matrices to capture feature correlations.
- Designing custom loss functions for image generation.
- Using gradient-based optimization to directly update image pixels instead of model parameters.

## 📚 References

1. Gatys, L. A., Ecker, A. S., & Bethge, M. (2016). **Image Style Transfer Using Convolutional Neural Networks.** CVPR 2016.
2. Li, Y., et al. (2017). **Demystifying Neural Style Transfer.**

---

*This project explores how convolutional neural networks can be used beyond traditional image classification tasks to perform creative image generation through feature extraction and optimization.*
