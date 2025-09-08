import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
import os

def harrisCorner():
    # Get the current working directory
    root = os.getcwd()
    
    # Build the path to the input image
    imgPath = os.path.join(root, 'batman.png')
    
    # --- READ ---
    # Read the image using OpenCV (BGR format)
    img = cv.imread(imgPath)
    
    # Convert the image from BGR to RGB for matplotlib display
    imgRGB = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    
    # Convert the image to grayscale
    # Harris Corner Detection only needs intensity values (1 channel),
    # not colors, so we simplify the image to grayscale.
    imgGray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    
    # Convert grayscale image to float32 (required by cornerHarris)
    imgGray = np.float32(imgGray)
    
    # Create a figure for displaying results
    plt.figure(figsize=(12, 4))
    
    # --- Display the grayscale image ---
    plt.subplot(1, 3, 1)
    plt.title("Grayscale Image")
    plt.imshow(imgGray, cmap='gray')
    plt.axis('off')
    
    # --- Apply Harris Corner Detection ---
    # blockSize: Size of the neighborhood (in pixels) used around each pixel.
    # - Smaller values (e.g., 2, 3): More sensitive, detects smaller details but more noise.
    # - Larger values (e.g., 5, 7): Focuses on bigger patterns, smoother results.
    blockSize = 5

    # sobelSize (ksize): Aperture size for the Sobel operator used to calculate image gradients.
    # - Smaller (3): Sharper edge detection, more detail but also more noise.
    # - Larger (5, 7): Smoother edges, less noise but may miss small details.
    sobelSize = 3

    # k: Harris detector free parameter, usually between 0.04 and 0.06.
    # - Lower (0.04): More sensitive, detects more corners (including weak ones).
    # - Higher (0.06): More selective, fewer but stronger corners.
    k = 0.04

    # Perform the Harris corner detection
    harris = cv.cornerHarris(imgGray, blockSize, sobelSize, k)
    
    # --- Show Harris response map ---
    plt.subplot(1, 3, 2)
    plt.title("Harris Response")
    plt.imshow(harris, cmap='jet')  # 'jet' color map highlights intensity of response
    plt.axis('off')
    
    # --- Mark corners on the RGB image ---
    # Threshold for marking detected corners:
    #   harris.max() finds the highest corner response value.
    #   Multiplying by 0.05 sets the sensitivity level:
    #   - Lower threshold (0.01): Marks more corners (including noise).
    #   - Medium threshold (0.05): Balanced detection (default).
    #   - Higher threshold (0.1): Only very strong, distinct corners.
    threshold = 0.05
    imgRGB[harris > threshold * harris.max()] = [255, 0, 0]  # Mark corners in red
    
    # --- Display the image with detected corners ---
    plt.subplot(1, 3, 3)
    plt.title("Detected Corners")
    plt.imshow(imgRGB)
    plt.axis('off')
    
    # --- WRITE ---
    # Save the RGB image with marked corners as a new file.
    # NOTE: cv.imwrite expects a BGR format image, so we convert it back to BGR first.
    output_path = os.path.join(root, 'batman_corner.png')
    cv.imwrite(output_path, cv.cvtColor(imgRGB, cv.COLOR_RGB2BGR))
    print(f"Image saved as: {output_path}")
    
    # --- Display the results in a single figure ---
    plt.tight_layout()
    plt.show()

# Call the function only if this script is run directly
if __name__ == "__main__":
    harrisCorner()