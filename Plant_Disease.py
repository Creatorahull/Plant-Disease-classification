import gradio as gr
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# --- CNN Architecture ---
class PlantCNN(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(num_features, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.LazyLinear(128),
            nn.ReLU(),
            nn.Dropout(.3),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(.3),
            nn.Linear(64, 23)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

# --- Load Model ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PlantCNN(num_features=3)
model.load_state_dict(torch.load("/content/Plant_disease_jupyter_model_saved_2.pth", map_location=device))
model.to(device)
model.eval()

# --- Transform ---
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# --- Prediction Function ---
classes = ['Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
           'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_',
           'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy',
           'Pepper__bell___Bacterial_spot', 'Pepper__bell___healthy',
           'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
           'Tomato_Bacterial_spot', 'Tomato_Early_blight', 'Tomato_Late_blight',
           'Tomato_Leaf_Mold', 'Tomato_Septoria_leaf_spot',
           'Tomato_Spider_mites_Two_spotted_spider_mite', 'Tomato__Target_Spot',
           'Tomato__Tomato_YellowLeaf__Curl_Virus', 'Tomato__Tomato_mosaic_virus', 'Tomato_healthy']

def predict_image(img):
    img_tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted_class = torch.max(outputs, 1)
    return {classes[predicted_class.item()]: 1.0}

# --- Futuristic Dark CSS ---
css = """
body, .gradio-container {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364) !important;
    color: #f5f5f5 !important;
    font-family: 'Segoe UI', sans-serif;
    text-align: center;
}
h1, h2, h3 {
    color: #00e5ff !important;
    text-shadow: 0px 0px 8px #00e5ff;
}
.gr-button {
    background: #111 !important;
    color: #00e5ff !important;
    border: 2px solid #00e5ff !important;
    border-radius: 30px !important;
    font-size: 18px !important;
    transition: all 0.3s ease;
}
.gr-button:hover {
    background: #00e5ff !important;
    color: black !important;
    box-shadow: 0px 0px 12px #00e5ff;
}
#component-0, #component-1, #component-2 {
    border-radius: 20px !important;
    padding: 20px;
    background: rgba(255, 255, 255, 0.05) !important;
    box-shadow: 0px 0px 15px rgba(0,229,255,0.3);
}
"""

# --- Interface ---
iface = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="pil", label="🌌 Upload Plant Leaf Image"),
    outputs=gr.Label(num_top_classes=1, label="🔮 Prediction"),
    title="⚡ Plant Disease Detector",
    description="A futuristic deep learning model to classify plant leaf diseases with AI 🔬",
    css=css
)

iface.launch()
