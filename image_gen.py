import os
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Create client
client = InferenceClient(
    provider="auto",
    api_key=os.environ["HF_TOKEN"],
)

# Generate image
image = client.text_to_image(
    "Astronaut riding a horse",
    model="stabilityai/stable-diffusion-xl-base-1.0",
)

# Save image
image.save("astronaut_horse.png")

print("Image saved successfully")