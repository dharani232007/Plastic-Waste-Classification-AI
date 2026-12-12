# ♻️ Deep Neural Network-Based Plastic Waste Classification

A computer vision web application that uses a custom-trained **YOLOv8** model to detect plastic waste items and map them to recyclable polymer resin codes (**PET**, **HDPE**, **PP**, etc.) through an interactive **Gradio** interface.

## 🚀 Key Features

- **Object Detection on Waste Images:** Identifies plastic waste items (such as bottles, caps, cups, and straws) and outputs annotated detections with confidence scores (using a **20%** minimum confidence threshold to help catch transparent plastics).
- **Polymer Resin Mapping:** Maps detected object classes to corresponding plastic resin types/codes for recycling classification.
- **Gradio Web Interface:** Built with **Gradio Blocks** and custom CSS for uploading images, inspecting detections, and viewing a recycling summary report.
- **Edge-Case Handling:** Handles empty inputs and low-confidence detections cleanly without crashing.

## 🛠️ Technology Stack

- **Model:** YOLOv8 (Ultralytics), trained for **100 epochs** (`best.pt`)
- **Dataset:** TACO (*Trash Annotations in Context*)
- **UI Framework:** Gradio
- **Vision & Data Libraries:** OpenCV (`opencv-python`), NumPy (`numpy`)
- **Language:** Python 3

## 🧠 How It Works

1. **Upload Input:** Provide a waste image through the Gradio interface (or run inference via script).
2. **YOLOv8 Inference:** The model detects waste objects, bounding boxes, and confidence scores.
3. **Resin Mapping:** Detected classes are mapped to plastic resin categories/codes.
4. **Result Output:** Returns annotated detection visuals and a recycling summary report.

## 📂 Repository Structure

- `app.py` — Gradio application entry point (`http://127.0.0.1:7860`)
- `predict.py` — Inference / prediction script
- `best.pt` — Trained YOLOv8 model weights
- `data.yaml` — Dataset configuration file
- `test_image.jpg` — Sample test image
- `README.roboflow.txt` & `README.dataset.txt` — Dataset notes

## 💻 Local Installation & Setup

### 1. Clone the repository

```bash
git clone [https://github.com/dharani232007/Plastic-Waste-Classification-AI.git](https://github.com/dharani232007/Plastic-Waste-Classification-AI.git)
cd Plastic-Waste-Classification-AI
