import os
import requests
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

# --- Configuration ---
MODEL_NAME = "microsoft/swinv2-tiny-patch4-window8-256"
LOCAL_DIR = "./swinv2_256_local"
IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"

# 1. --- Download and Save the Model and Processor Locally ---
def save_model_locally():
    """
    Downloads the processor and model weights from Hugging Face and saves 
    them to the specified local directory.
    """
    print(f"--- 1. Downloading and Saving Model/Processor to: {LOCAL_DIR} ---")
    
    # Create the directory if it doesn't exist
    os.makedirs(LOCAL_DIR, exist_ok=True)
    
    try:
        # Download and save the processor (config, normalization files, etc.)
        processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
        processor.save_pretrained(LOCAL_DIR)
        print(f"Processor saved successfully to {LOCAL_DIR}")

        # Download and save the model (weights, model config)
        model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)
        model.save_pretrained(LOCAL_DIR)
        print(f"Model saved successfully to {LOCAL_DIR}")

    except Exception as e:
        print(f"An error occurred during saving: {e}")
        return False
    
    return True

# 2. --- Load the Model and Processor from the Local Path ---
def load_and_run_model_locally():
    """
    Loads the processor and model from the local directory and runs inference
    to confirm they are working without needing an internet connection.
    """
    print(f"\n--- 2. Loading Model/Processor from Local Path: {LOCAL_DIR} ---")
    
    if not os.path.isdir(LOCAL_DIR):
        print(f"Error: Local directory {LOCAL_DIR} not found. Please run the save step first.")
        return

    try:
        # Load the processor and model using the local directory path
        local_processor = AutoImageProcessor.from_pretrained(LOCAL_DIR)
        local_model = AutoModelForImageClassification.from_pretrained(LOCAL_DIR)
        print("Model and Processor loaded successfully from local files.")

        # Prepare the image for inference
        print(f"Downloading test image from {IMAGE_URL}...")
        image = Image.open(requests.get(IMAGE_URL, stream=True).raw)

        # Run inference
        inputs = local_processor(images=image, return_tensors="pt")
        outputs = local_model(**inputs)
        logits = outputs.logits
        predicted_class_idx = logits.argmax(-1).item()
        
        predicted_label = local_model.config.id2label[predicted_class_idx]

        print("\n--- Inference Results (Using Local Files) ---")
        print(f"Image shape after processing: {inputs['pixel_values'].shape}")
        print(f"Predicted class index: {predicted_class_idx}")
        print(f"Predicted class label: {predicted_label}")
        
    except Exception as e:
        print(f"An error occurred during local loading or inference: {e}")

if __name__ == "__main__":
    if save_model_locally():
        load_and_run_model_locally()