# Face-Recognition: High-Performance Biometric Engine

**Face-Recognition** is a facial recognition and reconstruction pipeline built from the ground up using **Principal Component Analysis (PCA)**. By treating images as high-dimensional vectors, this system extracts the "essence" of a face, compressing 10,000 pixels into a compact 50-dimensional coordinate vector.

Unlike standard "black-box" implementations, this project focuses on the **Systems Engineering** and **Linear Algebra** foundations required to build a real-time biometric search engine.

---

### 🚀 Key Features

* **Custom PCA Engine**: Implemented via the "SVD Trick" to solve for eigenvectors of large covariance matrices efficiently.
* **Affine Alignment Pipeline**: Real-time spatial normalization using eye-coordinates to ensure geometric consistency.
* **99.5% Dimensionality Reduction**: Compresses raw pixel data into a compact "Weight Vector" for sub-millisecond distance matching.
* **Real-Time Inference**: Live webcam recognition with distance-based thresholding for "Unknown" person detection.

---

### 🧠 Technical Deep-Dive

#### The Vector Space and Basis
Each $92 \times 116$ grayscale image is treated as a vector $\vec{\Gamma} \in \mathbb{R}^{10000}$. The goal is to find a **New Basis** (the Eigenfaces) that spans a lower-dimensional **Face Subspace** where the most important facial features (variance) are preserved.

#### Covariance Optimization (The SVD Trick)
Calculating the eigenvectors of a standard covariance matrix $C = AA^T$ for $10,000$ dimensions is computationally expensive. This engine implements a more efficient approach:
1.  Compute the eigenvectors $\vec{v}_i$ of the much smaller matrix $A^T A$ (where $A$ is the centered data matrix).
2.  Map these back to the original space using the transformation $\vec{u}_i = A\vec{v}_i$ to find the principal components.

#### Spatial Normalization (Affine Warp)
To ensure the "Pixel Basis" is consistent, the system performs a linear transformation $f(x) = Ax + b$. By calculating the rotation angle $\theta$ and scale $s$ between the eyes, the system "warps" every input face into a canonical form where the eyes are always at the same pixel coordinates.

---

### 🛠️ Project Structure

| File | Description |
| :--- | :--- |
| `load_faces.py` | **The Training Engine.** Responsible for computing the Mean Face, the Orthonormal Basis, and generating the final model bundle. |
| `recognize.py` | **The Recognition Brain.** Houses the core mathematical logic for coordinate extraction and nearest-neighbor matching, along with an automated accuracy testing suite. |
| `live_recognition.py` | **The Real-Time Interface.** Manages camera stream acquisition and spatial alignment, delegating the core recognition tasks to the engine in `recognize.py`. |
| `add_face_data.py` | **The Enrollment Tool.** Captures and aligns new user faces via webcam, ensuring high-quality, normalized data entry for the training database. |
---

### 📂 How to Use

#### 1. Environment Setup
Clone the repository and install the necessary dependencies:
pip install opencv-python numpy matplotlib

#### 2. Prepare the Dataset
You can use your own data or the standard **AT&T Database of Faces**:
1. Download the AT&T Database from Kaggle
2. Extract the folders (`s1`, `s2`, ..., `s40`) into a directory named `/data` in the project root.
3. (Optional) Move some images to a `/test` folder to evaluate accuracy using `recognize.py`.

#### 3. Enroll Your Face
To add yourself to the recognition engine:
python `add_face_data.py`
* The script will open your webcam. Align your face so the green rectangles appear over your eyes.
* Press **'s'** to capture a frame. Capture 10 images with different expressions or slight head tilts to build a robust coordinate cluster.

#### 4. Build the "Face Space" (Training)
Generate the mathematical model and extract the Eigenfaces:
python `add_face_data.py`

This process generates a `model.pkl` file containing the **Orthonormal Basis**, the **Mean Face**, and the **Coordinate Vectors** for all enrolled users.

#### 5. Real-Time Recognition
Run the live inference engine: 
python `live_recognition.py`

The system will identify you in real-time. 
* **Green Box**: Confident match (Distance < Threshold).
* **Red Box**: "Unknown" (The face does not project closely to any known cluster in the subspace).

---

### 📊 Performance & Requirements
* **Dimensionality**: 10,000 (Original) -> 50 (Projected).
* **Explained Variance**: Typically captures **~85%** of facial variance.
* **Requirements**: Python 3.x, `numpy`, `opencv-python`, `matplotlib`, `pickle`.


![Reconstruction](docs/reconstruction.gif)

*The GIF above demonstrates how the cumulative addition of principal components (eigenvectors) restores the visual reconstruction of the face.*