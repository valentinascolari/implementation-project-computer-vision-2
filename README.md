# Parabola Detection and Fitting using Image Processing  
### Computer Vision — Assignment Project

This project implements a complete pipeline to identify, isolate, rotate, and fit a parabola drawn on a piece of paper.  
The solution follows the **five mandatory steps** defined in the assignment instructions and uses Python with OpenCV, NumPy, Matplotlib, and RANSAC-based curve fitting.

---

## 📌 **Objective**

Given an image containing two Cartesian axes and a hand-drawn parabola, the program must:

1. Load and binarize the image  
2. Detect the axes using the Hough Transform  
3. Remove the axes from the binary image  
4. Extract remaining points and rotate them to align with the true horizontal axis  
5. Fit a parabola using least squares + RANSAC  

---

## 🧩 **Pipeline Overview**

### **1️⃣ Image Loading and Binarization**
- Convert to grayscale  
- Apply inverse thresholding to highlight the drawing  
- Morphological opening removes small noise  
- Output: A binary image containing axes + parabola  

---

### **2️⃣ Axis Detection via Hough Transform**
- Define ROIs to isolate horizontal and vertical structures  
- Apply Probabilistic Hough Transform  
- Select the longest line in each ROI as:
  - **X-axis**  
  - **Y-axis**  
- Draw detected axes for visualization  

---

### **3️⃣ Axis Removal**
- Create masks around the detected axis lines  
- Remove (zero out) those regions from the binary image  
- Some points of the parabola may be removed, which is acceptable  

---

### **4️⃣ Point Extraction and Rotation**
- Extract every remaining white pixel `(x, y)`  
- Compute the intersection of the detected axes (true origin)  
- Measure the inclination of the horizontal axis  
- Rotate all points so the axes become perfectly aligned  
- Output: Rotated dataset representing the parabola  

---

### **5️⃣ Parabola Fitting with RANSAC**
- Randomly select 3 points per iteration  
- Fit temporary parabola  
- Count inliers using distance threshold  
- Store model with maximum number of inliers  
- Refit using all inliers to refine coefficients  

The final fitted model has the form:
# Parabola Detection and Fitting using Image Processing  
### Computer Vision — Assignment Project

This project implements a complete pipeline to identify, isolate, rotate, and fit a parabola drawn on a piece of paper.  
The solution follows the **five mandatory steps** defined in the assignment instructions and uses Python with OpenCV, NumPy, Matplotlib, and RANSAC-based curve fitting.

---

## 📌 **Objective**

Given an image containing two Cartesian axes and a hand-drawn parabola, the program must:

1. Load and binarize the image  
2. Detect the axes using the Hough Transform  
3. Remove the axes from the binary image  
4. Extract remaining points and rotate them to align with the true horizontal axis  
5. Fit a parabola using least squares + RANSAC  

---

## 🧩 **Pipeline Overview**

### **1️⃣ Image Loading and Binarization**
- Convert to grayscale  
- Apply inverse thresholding to highlight the drawing  
- Morphological opening removes small noise  
- Output: A binary image containing axes + parabola  

---

### **2️⃣ Axis Detection via Hough Transform**
- Define ROIs to isolate horizontal and vertical structures  
- Apply Probabilistic Hough Transform  
- Select the longest line in each ROI as:
  - **X-axis**  
  - **Y-axis**  
- Draw detected axes for visualization  

---

### **3️⃣ Axis Removal**
- Create masks around the detected axis lines  
- Remove (zero out) those regions from the binary image  
- Some points of the parabola may be removed, which is acceptable  

---

### **4️⃣ Point Extraction and Rotation**
- Extract every remaining white pixel `(x, y)`  
- Compute the intersection of the detected axes (true origin)  
- Measure the inclination of the horizontal axis  
- Rotate all points so the axes become perfectly aligned  
- Output: Rotated dataset representing the parabola  

---

### **5️⃣ Parabola Fitting with RANSAC**
- Randomly select 3 points per iteration  
- Fit temporary parabola  
- Count inliers using distance threshold  
- Store model with maximum number of inliers  
- Refit using all inliers to refine coefficients  

The final fitted model has the form:
````
y = ax² + bx + c
````


---

## 📊 **Final Beautified Plot**
The program plots:

- Cartesian axes  
- Smoothed parabola curve  
- Model equation displayed in the legend  
- Graphical style consistent with academic expectations  

---

## 🛠️ **Technologies Used**

| Library | Purpose |
|--------|---------|
| **OpenCV** | Image loading, thresholding, morphology, Hough Transform |
| **NumPy** | Mathematical operations and matrix handling |
| **Matplotlib** | Visualization of each processing step |
| **scikit-image** | Additional image processing (Hough helpers) |

---

## 📁 **Project Structure**

```
project/
│── second_assignment.py # Full Python implementation
│── 2a.jpg # Input image used in the example
│── README.md # This documentation file
````


---

## ▶️ **How to Run**

### **1. Install Dependencies**
```bash
pip install opencv-python numpy matplotlib scikit-image
````

### 2. Run the Script
````
python second_assignment.py
````

The program will display all major figures:

- Binary image
- Detected axes
- Image without axes
- Rotated point cloud
- RANSAC-fitting result
- Final beautified plot

## 📘 Detailed Analysis

All five questions were analyzed in detail, including visual results, comparisons, and discussions.  
You can access the full analysis in the Google Colab notebook below:

🔗 **Full analysis available here:**  
https://colab.research.google.com/drive/1uy7FRdskbAitcnMDdAGSR9lBeJJam322?usp=sharing

