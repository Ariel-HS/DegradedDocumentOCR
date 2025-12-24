import cv2
import numpy as np
from scipy.signal import convolve2d
import matplotlib.pyplot as plt

def manual_otsu(image):
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
    # Calculate Histogram
    hist = cv2.calcHist([image], [0], None, [256], [0, 256]).ravel()
    
    total = image.shape[0] * image.shape[1]
    max_variance = 0
    best_threshold = 0
    
    # Iterate through chosen thresholds: iterate all 0-(L-1)
    for k in range(256): 
        # Probability) <= k
        w0 = np.sum(hist[:k]) / total
        # Probability >= k
        w1 = np.sum(hist[k:]) / total
        
        if w0 == 0 or w1 == 0:
            continue
            
        # Mean intensity <= k
        mu0 = np.sum(np.arange(k) * hist[:k]) / np.sum(hist[:k])
        
        # Mean intensity >= k
        mu1 = np.sum(np.arange(k, 256) * hist[k:]) / np.sum(hist[k:])
        
        variance_between = w0 * w1 * ((mu0 - mu1) ** 2)
        
        if variance_between > max_variance:
            max_variance = variance_between
            best_threshold = k
            
    # Apply threshold
    binary_img = (image > best_threshold).astype(np.uint8) * 255
    return binary_img, best_threshold # also return threshold for debug

def manual_sauvola(image, window_size=15, k=0.5, R=128):   
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    img_float = image.astype(np.float32)

    # Create Kernel
    kernel = np.ones((window_size, window_size), dtype=np.float32) / (window_size**2)

    # Calculate local mean (mean) 
    mean = convolve2d(img_float, kernel, mode='same', boundary='symm')

    # Calculate local standard deviation (std)
    img_sq = img_float**2
    mean_sq = convolve2d(img_sq, kernel, mode='same', boundary='symm')
    
    variance = mean_sq - mean**2
    std = np.sqrt(np.maximum(variance, 0)) # check edge case

    # Apply Sauvola Formula
    threshold = mean * (1 + k * (std / R - 1))

    # Apply threshold
    binary = (img_float > threshold).astype(np.uint8) * 255
    return binary

def combine_su(gray_img, image1, image2, window_size = 5):
    foreground = image1 & image2
    background = ~(image1 | image2)
    uncertain = image1 ^ image2
    
    output = foreground.copy()
    
    pad = window_size // 2
    padded_img = np.pad(gray_img, pad, mode='constant')
    padded_fg = np.pad(foreground, pad, mode='constant')
    padded_bg = np.pad(background, pad, mode='constant')
    
    rows, cols = gray_img.shape
    for i in range(rows):
        for j in range(cols):
            if uncertain[i, j] == 1:
                # Extract local windows
                win_fg = padded_fg[i:i+window_size, j:j+window_size]
                win_bg = padded_bg[i:i+window_size, j:j+window_size]
                win_gray = padded_img[i:i+window_size, j:j+window_size]
                
                # Get mean of foreground & background
                fg_pixels = win_gray[win_fg == 1]
                bg_pixels = win_gray[win_bg == 1]
                
                mu_fg = np.mean(fg_pixels) if fg_pixels.size > 0 else 0
                mu_bg = np.mean(bg_pixels) if bg_pixels.size > 0 else 255
                
                # Distance-based classification
                pixel_val = gray_img[i, j]
                if abs(pixel_val - mu_fg) < abs(pixel_val - mu_bg):
                    output[i, j] = 1
                else:
                    output[i, j] = 0
                    
    return output
    
def binarize_image(image):
    gray_img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Process
    otsu_img, _ = manual_otsu(gray_img)
    sauvola_img = manual_sauvola(gray_img)
    final_image = combine_su(gray_img, otsu_img, sauvola_img)
    
    return final_image