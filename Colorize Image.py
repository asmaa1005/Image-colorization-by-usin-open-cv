import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

# Load grayscale image
input_path = "input_mage.jpeg"
gray = cv.imread(input_path, cv.IMREAD_GRAYSCALE)

if gray is None:
    print("Image not found.")
    exit()

# Convert to 3-channel (the model requires it)
gray_3ch = cv.cvtColor(gray, cv.COLOR_GRAY2RGB)

# Load pretrained colorization model
prototxt = r"ImageColorization/models/colorization_deploy_v2.prototxt"
model = r"ImageColorization/models/colorization_release_v2.caffemodel"
pts = r"ImageColorization/models/pts_in_hull.npy"

net = cv.dnn.readNetFromCaffe(prototxt, model)
pts_in_hull = np.load(pts)

# Add cluster centers as 1×1 convolution kernel
pts_in_hull = pts_in_hull.transpose().reshape(2, 313, 1, 1)
net.getLayer(net.getLayerId("class8_ab")).blobs = [pts_in_hull.astype(np.float32)]
net.getLayer(net.getLayerId("conv8_313_rh")).blobs = [np.full([1, 313], 2.606, np.float32)]

# Prepare image for model
img_rgb = gray_3ch.astype("float32") / 255.0
img_lab = cv.cvtColor(img_rgb, cv.COLOR_RGB2Lab)
L = img_lab[:, :, 0]  # Lightness channel

# Resize to network input (224 × 224)
input_L = cv.resize(L, (224, 224))
input_L -= 50  # Model expects lightness centered at 50

# Colorize using the model
net.setInput(cv.dnn.blobFromImage(input_L))
ab = net.forward()[0, :, :, :].transpose((1, 2, 0))  # ab channels output

# Resize ab channels back to original size
ab_upscaled = cv.resize(ab, (gray.shape[1], gray.shape[0]))

# Combine L + ab → convert back to RGB
lab_out = np.concatenate((L[:, :, np.newaxis], ab_upscaled), axis=2)
colorized = cv.cvtColor(lab_out.astype("float32"), cv.COLOR_Lab2RGB)

colorized = np.clip(colorized, 0, 1)

# Show result
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.title("Input (Grayscale)")
plt.axis("off")
plt.imshow(gray, cmap='gray')

plt.subplot(1, 2, 2)
plt.title("Realistic Color Output (Deep Learning)")
plt.axis("off")
plt.imshow(colorized)

plt.show()

# Save output
output_path = "C:/Users/jk/OneDrive/Desktop/Assignment codes/.vscode/output_realistic.png"
cv.imwrite(output_path, (colorized * 255).astype("uint8"))

print("Realistic colorized image saved as:", output_path)
