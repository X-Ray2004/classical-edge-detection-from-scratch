# Classical Edge Detection From Scratch

This repository contains an academic implementation of classical edge detection algorithms using fixed 3×3 filters, developed as part of an Image Processing university course.

All algorithms are implemented **from scratch** without relying on built-in edge detection functions, following strict project constraints provided by the course instructor.

---

## 📌 Project Objectives

- Implement classical edge detection techniques manually
- Use only **3×3 convolution filters**
- Apply Gaussian smoothing before Laplacian filtering
- Compare first-order and second-order edge detection methods
- Enhance detected edges using morphological operations
- Detect straight lines using the Hough Transform

---

## ⚙️ Project Constraints

- All filters are limited to **3×3 kernel size**
- Gaussian filter size is fixed to **3×3**
- Gaussian smoothing is applied **before Laplacian**
- No built-in edge detection functions (e.g., OpenCV Sobel, Canny, Laplacian)
- All convolutions are implemented manually
- Libraries are used only for array operations and visualization

---

## 🧠 Implemented Algorithms

### 🔹 Preprocessing
- RGB to Grayscale conversion
- Gaussian smoothing (3×3)

### 🔹 Edge Detection Filters
- Sobel Filter
- Prewitt Filter
- Laplacian Filter
- Roberts Cross Filter

### 🔹 Post-processing
- Manual Thresholding
- Morphological Operations:
  - Dilation
  - Erosion
  - Closing

### 🔹 Feature Detection
- Hough Transform for line detection

---
## 📊 Dataset

- The project uses a custom image dataset consisting of diverse images (objects, buildings, natural scenes).
- The same dataset is used across all algorithms to ensure fair comparison.
- Ground truth edges are optional and used only for qualitative evaluation.

---

## 🔍 Processing Pipeline

Input Image
↓
Grayscale Conversion
↓
Gaussian Filter (3×3)
↓
Edge Detection Filter
↓
Thresholding
↓
Morphological Processing
↓
Hough Transform
↓
Final Output

yaml
Copy code

---

## 🧪 Results & Observations

- Sobel provides the best balance between edge clarity and noise resistance
- Prewitt is simpler but less robust
- Laplacian detects strong edges but is highly sensitive to noise
- Morphological operations improve edge continuity
- Hough Transform performance depends heavily on edge quality

---

## 🛠️ Technologies Used

- Python
- NumPy
- Matplotlib
- PIL

---

## 📚 Academic Note

This project is intended for educational purposes and follows academic integrity guidelines.  
All algorithms are implemented manually to demonstrate understanding of image processing fundamentals.

---

## 👩‍💻 Author

**Reem Khalid**  
Faculty of Computer Science – IT Department  
Image Processing Course Project
