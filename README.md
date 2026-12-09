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
E_l =
