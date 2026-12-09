# Neural Style Transfer

This project implements neural style transfer using PyTorch and a pre-trained VGG-19 network. It generates an image that preserves the principal content of a photograph while incorporating visual characteristics from a separate style reference. VGG-19 is used solely for feature extraction; its parameters remain fixed during optimization.

## What it does

The generated image is initialized as a copy of the content image. Features from `conv4_2` are used to measure content similarity. Style is represented by Gram matrices calculated from `conv1_1`, `conv2_1`, `conv3_1`, `conv4_1`, and `conv5_1`. At each optimization step, the content and style losses are combined, and the Adam optimizer updates the generated image to reduce the total loss.

## Loss functions

The total objective is a weighted sum of content and style losses:

\[
L_{total} = \alpha L_{content} + \beta L_{style}
\]

Here, `alpha` and `beta` determine the relative contribution of the content and style terms. The content loss is the mean squared difference between the VGG-19 feature maps of the generated and content images at `conv4_2`:

\[
L_{content} = \operatorname{MSE}(F, P)
\]

where `F` and `P` denote the generated-image and content-image feature maps, respectively.

For a feature map with `C` channels and spatial dimensions `H × W`, the implementation flattens each channel and computes its Gram matrix as `G = FFᵀ`. The style loss is the sum of the mean squared differences between the generated-image and style-image Gram matrices across the selected style layers:

\[
L_{style} = \sum_{l} \operatorname{MSE}(G^{generated}_l, G^{style}_l)
\]

This implementation does not apply additional channel or spatial-size normalization to the Gram matrices or style-loss terms.

Both input images are resized to 224 × 224. The script saves an intermediate image every 200 steps and writes the final result to `outputs/final.png`.

## Run it

Install Python 3 and the dependencies listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

Place the following files in the `images/` directory:

- `content.jpg` — the source image whose content should be preserved.
- `style.jpg` — the reference image whose visual style should be transferred.

Then run:

```bash
python main.py
```

The script uses a CUDA-enabled GPU when one is available; otherwise, computation is performed on the CPU. Torchvision may download the pre-trained VGG-19 weights during the first run. The default optimization consists of 6,000 steps; execution time depends on the available hardware.

## Outputs

Intermediate results are saved in `outputs/` as `0.png`, `200.png`, `400.png`, and so forth. The final image is saved as `outputs/final.png`. The output directory is created automatically if it does not already exist.

## Settings

The default parameters are defined in `main.py`:

| Setting | Value |
| --- | ---: |
| Image size | 224 × 224 |
| Optimization steps | 6,000 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Content weight (`alpha`) | 1 |
| Style weight (`beta`) | 0.01 |
| Preview interval | 200 steps |

These parameters may be adjusted to explore different results. Increasing `beta` increases the contribution of the style loss relative to the content loss.

## Project files

```text
images/
  content.jpg
  style.jpg
outputs/             # generated previews and final.png
main.py
requirements.txt
```

## References

- Gatys, Ecker, and Bethge, [Image Style Transfer Using Convolutional Neural Networks](https://arxiv.org/abs/1508.06576), 2015.
- Li et al., [Demystifying Neural Style Transfer](https://arxiv.org/abs/1701.01036), 2017.
