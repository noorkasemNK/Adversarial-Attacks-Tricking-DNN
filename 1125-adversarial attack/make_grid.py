import io, re, base64, requests
from PIL import Image

def load_image(src):
    if src.startswith('data:image/'):
        header, b64 = src.split(',', 1)
        return Image.open(io.BytesIO(base64.b64decode(b64)))
    if src.startswith('http'):
        # If it’s a Google imgres link, extract the actual image URL
        m = re.search(r'imgurl=([^&]+)', src)
        url = requests.utils.unquote(m.group(1)) if m else src
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content))
    raise ValueError('Unsupported source')

def make_grid(images, cols=3, thumb=(256, 256), out='grid.png'):
    ims = []
    for src in images:
        try:
            im = load_image(src).convert('RGB')
            im.thumbnail(thumb)
            ims.append(im)
        except Exception as e:
            print(f'Failed: {src[:60]}... ({e})')
    if not ims:
        print('No images loaded.')
        return
    rows = (len(ims) + cols - 1) // cols
    w = cols * thumb[0]
    h = rows * thumb[1]
    grid = Image.new('RGB', (w, h), (255, 255, 255))
    for i, im in enumerate(ims):
        x = (i % cols) * thumb[0]
        y = (i // cols) * thumb[1]
        grid.paste(im, (x, y))
    grid.save(out)
    print(f'Saved {out}')

images = [
    # Paste your sources here:
    # Example: Discord CDN image
    #"https://cdn.discordapp.com/attachments/1391529458778902740/1430695449546985655/image.png?ex=6903f0f8&is=69029f78&hm=cdabe2bdd97312b870a6ebec3df8c04f14cbde68d046fa3edcca817964daa1f4&",
    # Example: Google imgres link (the script extracts the true image URL)
    "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcSJkUDSH0eRjyrg-d8uzz8zsn91vY_We2KKuA&s",
    # Your data:image/jpeg;base64,... strings go here:
    "image.png"
    "image.png",
    "image.png",
    "image.png"
]

make_grid(images, cols=3, thumb=(256, 256), out='grid.png')                                                                                                                                             