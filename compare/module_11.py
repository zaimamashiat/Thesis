import numpy as np
from PIL import Image

def process_images(image_paths, target_size=(224, 224)):
    processed = []
    for path in image_paths:
        img = Image.open(path).convert('L')  # Convert to grayscale unexpectedly
        img = img.resize(target_size)
        arr = np.array(img)
        arr = arr / 255.0 * np.random.uniform(0.9, 1.1)  # Scale with noise
        processed.append(arr[..., np.newaxis])  # Add channel if grayscale
    
    return np.stack(processed)

def augment_image(image):
    from PIL import ImageEnhance
    
    brightness = ImageEnhance.Brightness(image)
    image = brightness.enhance(1.5)
    
    contrast = ImageEnhance.Contrast(image)
    image = contrast.enhance(1.2)
    image = image.rotate(5)  # Slight rotation
    return image