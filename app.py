import streamlit as st
import torch
import torch.nn as nn
import pickle
from PIL import Image
from torchvision import transforms

# ---------------------------
# Page Configuration
# ---------------------------
st.set_page_config(
    page_title="Tomato Disease Detection",
    page_icon="🍅",
    layout="centered"
)

st.title("🍅 Tomato Disease Detection")
st.write("Upload a tomato leaf image to detect the disease.")

# ---------------------------
# Device
# ---------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------
# Class Names
# ---------------------------
class_names = [
    'Tomato_Bacterial_spot',
    'Tomato_Early_blight',
    'Tomato_Late_blight',
    'Tomato_Leaf_Mold',
    'Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite',
    'Tomato__Target_Spot',
    'Tomato__Tomato_YellowLeaf__Curl_Virus',
    'Tomato__Tomato_mosaic_virus',
    'Tomato_healthy'
]

# ---------------------------
# Image Transform
# ---------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ---------------------------
# CNN Model
# ---------------------------
class CarClassifierCNN(nn.Module):

    def __init__(self, num_classes):
        super().__init__()

        self.network = nn.Sequential(

            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),

            nn.Linear(64 * 28 * 28, 512),
            nn.ReLU(),

            nn.Linear(512, num_classes)

        )

    def forward(self, x):
        return self.network(x)

# ---------------------------
# Load Model
# ---------------------------
@st.cache_resource
def load_model():

    with open("tomato_model.pkl", "rb") as file:
        model = pickle.load(file)

    model.to(device)
    model.eval()

    return model

model = load_model()

# ---------------------------
# Disease Information
# ---------------------------
disease_info = {

    "Tomato_Bacterial_spot": {
        "Treatment": """
• Remove infected leaves immediately.
• Spray Copper Oxychloride or Copper Hydroxide fungicide.
• Repeat spraying every 7–10 days if needed.
""",
        "Prevention": """
• Use certified disease-free seeds.
• Avoid overhead irrigation.
• Maintain proper spacing between plants.
• Clean gardening tools regularly.
"""
    },

    "Tomato_Early_blight": {
        "Treatment": """
• Spray Mancozeb or Chlorothalonil fungicide.
• Remove infected leaves.
• Apply fungicide every 7–10 days.
""",
        "Prevention": """
• Practice crop rotation.
• Avoid water staying on leaves.
• Keep weeds under control.
• Improve air circulation.
"""
    },

    "Tomato_Late_blight": {
        "Treatment": """
• Remove infected plants immediately.
• Spray Metalaxyl or Copper fungicide.
• Avoid watering during evening hours.
""",
        "Prevention": """
• Maintain proper plant spacing.
• Reduce excess moisture.
• Monitor plants regularly.
"""
    },

    "Tomato_Leaf_Mold": {
        "Treatment": """
• Remove infected leaves.
• Apply recommended fungicide.
• Reduce humidity around plants.
""",
        "Prevention": """
• Increase ventilation.
• Avoid overcrowding.
• Water plants at soil level.
"""
    },

    "Tomato_Septoria_leaf_spot": {
        "Treatment": """
• Spray Chlorothalonil fungicide.
• Remove infected leaves.
• Destroy infected plant debris.
""",
        "Prevention": """
• Rotate crops yearly.
• Avoid wetting leaves.
• Maintain field sanitation.
"""
    },

    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "Treatment": """
• Spray Neem Oil or Miticide.
• Wash leaves with water.
• Remove heavily damaged leaves.
""",
        "Prevention": """
• Monitor plants regularly.
• Maintain adequate humidity.
• Remove weeds around plants.
"""
    },

    "Tomato__Target_Spot": {
        "Treatment": """
• Apply suitable fungicide.
• Remove infected leaves.
• Improve air circulation.
""",
        "Prevention": """
• Avoid overcrowding.
• Keep field clean.
• Rotate crops.
"""
    },

    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "Treatment": """
• No complete cure available.
• Remove infected plants immediately.
• Control whiteflies using insecticides.
""",
        "Prevention": """
• Use resistant tomato varieties.
• Install yellow sticky traps.
• Control whitefly population.
"""
    },

    "Tomato__Tomato_mosaic_virus": {
        "Treatment": """
• Remove infected plants.
• Disinfect gardening tools.
• Avoid handling healthy plants after infected ones.
""",
        "Prevention": """
• Use virus-free seeds.
• Wash hands before handling plants.
• Control insect vectors.
"""
    },

    "Tomato_healthy": {
        "Treatment": """
• No treatment required.
• Plant is healthy.
""",
        "Prevention": """
• Continue proper watering.
• Apply balanced fertilizer.
• Monitor plants regularly.
• Maintain good field hygiene.
"""
    }

}

# ---------------------------
# Upload Image
# ---------------------------
uploaded_file = st.file_uploader(
    "📤 Upload Tomato Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Display Uploaded Image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Tomato Leaf", use_container_width=True)

    if st.button("🔍 Predict Disease"):

        # Image Preprocessing
        input_tensor = transform(image)
        input_tensor = input_tensor.unsqueeze(0).to(device)

        # Prediction
        with torch.no_grad():

            outputs = model(input_tensor)

            probabilities = torch.softmax(outputs, dim=1)

            confidence, predicted = torch.max(probabilities, 1)

        disease = class_names[predicted.item()]
        confidence = confidence.item() * 100

        # ---------------------------
        # Prediction Result
        # ---------------------------
        st.success("Prediction Completed Successfully ✅")

        st.subheader("🍅 Prediction Result")
        st.write(f"**Disease:** {disease}")
        st.write(f"**Confidence:** {confidence:.2f}%")

        # ---------------------------
        # Treatment
        # ---------------------------
        st.subheader("🌿 Treatment")
        st.success(disease_info[disease]["Treatment"])

        # ---------------------------
        # Prevention
        # ---------------------------
        st.subheader("🛡 Prevention")
        st.info(disease_info[disease]["Prevention"])