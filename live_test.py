import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os

# --- 1. UI CONFIGURATION ---
st.set_page_config(page_title="Gurmukhi OCR Pro", layout="centered", page_icon="📝")

st.title("📝 Gurmukhi Document Digitizer (Pro)")
st.markdown("""
**Testing Rule:** Center a **single** Gurmukhi character in the camera frame. 
Do not show it a full sentence or paragraph, as the AI is trained to read one letter at a time!
""")

# --- 2. UPGRADED MODEL DEFINITION ---
class GurmukhiNetPro(nn.Module):
    def __init__(self, num_classes):
        super(GurmukhiNetPro, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), 
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5), 
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

# --- 3. CACHE & LOAD PRO MODEL ---
@st.cache_resource
def load_model():
    NUM_CLASSES = 41
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GurmukhiNetPro(NUM_CLASSES).to(device)
    # Load the NEW v2 weights!
    model.load_state_dict(torch.load("gurmukhi_classifier_v2.pth", map_location=device, weights_only=True))
    model.eval()
    return model, device

model, device = load_model()

# Transforms (No random rotation here, only for training)
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# --- 4. DYNAMIC FOLDER MAPPING ---
# Because you renamed the folders, PyTorch maps indices to the actual Gurmukhi folder names!
try:
    folder_names = sorted([f.name for f in os.scandir('./b') if f.is_dir()])
except FileNotFoundError:
    st.error("Error: Could not find the './b' folder to read class names.")
    folder_names = []

# --- 5. WEB INTERFACE ---
tab1, tab2 = st.tabs(["Upload Image", "Use Camera"])

image_to_process = None

with tab1:
    uploaded_file = st.file_uploader("Upload a handwritten character...", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image_to_process = Image.open(uploaded_file)
        st.image(image_to_process, caption="Uploaded Image", width=200)

with tab2:
    camera_file = st.camera_input("Take a picture of a single character")
    if camera_file is not None:
        image_to_process = Image.open(camera_file)

# --- 6. INFERENCE LOGIC & UI DISPLAY ---
if image_to_process is not None and len(folder_names) > 0:
    st.markdown("---")
    
    with st.spinner('Running Pro Neural Network...'):
        # Prepare the image
        input_tensor = transform(image_to_process).unsqueeze(0).to(device)
        
        # Run prediction
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            pred_idx = predicted.item()
            conf_score = confidence.item() * 100
            
        # The predicted index maps directly to the Gurmukhi folder name
        detected_char = folder_names[pred_idx]

    # --- SIMPLIFIED OUTPUT DISPLAY ---
    if conf_score > 60:
        # Display the character massive and centered
        st.markdown(f"<h1 style='text-align: center; font-size: 140px; margin: 0px; color: #4CAF50;'>{detected_char}</h1>", unsafe_allow_html=True)
        st.markdown(f"<p style='text-align: center; color: gray; font-size: 20px;'>Confidence: {conf_score:.1f}%</p>", unsafe_allow_html=True)
    else:
        st.warning("⚠️ Character not clear. Please center a single character in the frame, or ensure good lighting.")