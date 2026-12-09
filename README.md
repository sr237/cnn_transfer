# Neural Style Transfer

This project uses a pretrained VGG19 CNN to render a content photo in the style of an artwork, following [Creating Art Using CNNs](https://mukesh.0xc84.fyi/blog/creating-art-using-cnns.html).

## Key ideas

- VGG19 extracts content from a deeper layer and style from several layers.
- Content loss preserves the scene; style loss compares feature Gram matrices to match textures.
- The network stays fixed while optimization updates the generated image.

## Images

Add two images to `images/`:

- `content.jpg` — the photo whose scene should remain (the article example uses a cat photo).
- `style.jpg` — the artwork whose look should transfer (the article example uses Van Gogh's *The Starry Night*).

These sample images are not included; use your own images or obtain copies from a source you have permission to use.

## Run (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

VGG19 weights download on the first run. CUDA is used when available; otherwise it runs on CPU. Results are saved in `outputs/`, with the final image at `outputs/final.png` (6,000 steps by default).
