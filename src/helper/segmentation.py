import cv2
import numpy as np
import matplotlib.pyplot as plt

def segment_characters(binary_img):
    # Invert so text is white and background is black (0)
    if np.mean(binary_img) > 127:
        binary_img = cv2.bitwise_not(binary_img)

    contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    char_images = []
    # Sort from left to right, top to bottom
    contours = sorted(contours, key=lambda ctr: cv2.boundingRect(ctr)[1]) 

    for ctr in contours:
        x, y, w, h = cv2.boundingRect(ctr)
        
        # Filter noise by size
        if w > 5 and h > 10:
            roi = binary_img[y:y+h, x:x+w]
            
            # Resize to match CNN input
            roi_resized = cv2.resize(roi, (28, 28), interpolation=cv2.INTER_AREA)
            char_images.append(roi_resized)
            
    return char_images

def display_segments(char_images, cols=10):
    n_chars = len(char_images)
    rows = (n_chars // cols) + (1 if n_chars % cols != 0 else 0)
    
    plt.figure(figsize=(15, rows * 1.5))
    for i, char_img in enumerate(char_images):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(char_img, cmap='gray')
        plt.title(f"ID: {i}")
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()