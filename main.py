import cv2
import numpy as np
import matplotlib.pyplot as plt

def display_image(image):
    plt.figure(figsize=(8,8))
    if len(image.shape)==2:
        plt.imshow(image,cmap="gray")
    else:
        plt.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
    plt.show()

image=cv2.imread("Eren.webp")
gray_image= cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

 # Display menu
print("1. Sobel Edge Detection")
print("2. Canny Edge Detection")
print("3. Laplacian Edge Detection")
print("4. Gaussian Smoothing")
print("5. Median Filtering")
print("6. Exit")

while True:
    choice= input("Enter your choice(1-6)")
    if choice == "1":
        Sobel_x= cv2.Sobel(gray_image,cv2.CV_64F,1,0,ksize=3)
        Sobel_y= cv2.Sobel(gray_image,cv2.CV_64F,0,1,ksize=3)
        combined_Sobel= cv2.bitwise_or(
            Sobel_x.astype(np.uint8),
            Sobel_y.astype(np.uint8)
        )
        display_image(combined_Sobel)

    elif choice == "2":
            # Read thresholds
            lower_thresh = int(input("Lower threshold: "))
            upper_thresh = int(input("Upper threshold: "))
            # Apply Canny
            edges = cv2.Canny(gray_image, lower_thresh, upper_thresh)
            display_image( edges)
            
    elif choice == "3":
            # Apply Laplacian
            laplacian = cv2.Laplacian(gray_image, cv2.CV_64F)
            # Convert to display format
            laplacian = np.abs(laplacian).astype(np.uint8)
            display_image( laplacian)
    
    elif choice == "4":
            # Read kernel size
            kernel_size = int(input("Kernel size: "))
            # Apply Gaussian blur
            blurred = cv2.GaussianBlur(
                image,
                (kernel_size, kernel_size),
                0
            )
            display_image( blurred)
    elif choice == "5":
            # Read kernel size
            kernel_size = int(input("Kernel size: "))
            # Apply median filter
            median_filtered = cv2.medianBlur(image, kernel_size)
            display_image( median_filtered)

    elif choice == "6":
            # Exit program
            print("Exiting...")
            break
    else:
            # Invalid input
            print("Invalid choice.")