import os
import json
import torch
import numpy as np
import shutil

# --- From recommend.py ---
import torch.nn as nn
from torchvision import models

class FashionEmbeddingNet(nn.Module):
    def __init__(self, emb=128):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, emb)
    def forward(self, x):
        return self.backbone(x)
# -------------------------

def convert_models():
    """
    Converts the PyTorch model to TFLite and the data checkpoint to JSON.
    """
    # --- Check for required packages ---
    try:
        import onnx
        from onnx_tf.backend import prepare
        import tensorflow as tf
    except ImportError:
        print("\n⚠️  Required packages are not installed.")
        print("Please install them by running:")
        print("pip install numpy torch torchvision onnx onnx-tf tensorflow")
        exit()

    base_dir = "models"
    # Ensure the base directory exists
    if not os.path.isdir(base_dir):
        print(f"Error: The '{base_dir}' directory was not found in the current location.")
        print("Please run this script from the 'app/last_cloth/' directory.")
        exit()
        
    cnn_path = os.path.join(base_dir, "my_fashion_resnet_3.0.pth")
    ckpt_path = os.path.join(base_dir, "gnn_sage_bipartite_with_cnn.pt")
    cal_json_path = os.path.join(base_dir, "calibration.json")
    
    output_tflite_path = os.path.join(base_dir, "fashion_embedding_net.tflite")
    output_json_path = os.path.join(base_dir, "recommendation_database.json")
    
    print("Starting model and data conversion...")

    # 1. Convert PyTorch CNN to TFLite
    # ---------------------------------
    print(f"Loading PyTorch model from {cnn_path}...")
    device = torch.device("cpu")
    cnn_model = FashionEmbeddingNet(128).to(device)
    cnn_model.load_state_dict(torch.load(cnn_path, map_location=device))
    cnn_model.eval()

    # Dummy input for ONNX export
    dummy_input = torch.randn(1, 3, 224, 224, device=device)
    onnx_path = os.path.join(base_dir, "temp_model.onnx")

    print(f"Exporting to ONNX format at {onnx_path}...")
    torch.onnx.export(cnn_model,
                      dummy_input,
                      onnx_path,
                      export_params=True,
                      opset_version=12,
                      do_constant_folding=True,
                      input_names=['input'],
                      output_names=['output'])

    print("Loading ONNX model and converting to TensorFlow...")
    onnx_model = onnx.load(onnx_path)
    tf_rep = prepare(onnx_model)
    
    # Save as TensorFlow SavedModel
    tf_model_path = os.path.join(base_dir, "tf_saved_model")
    tf_rep.export_graph(tf_model_path)

    print("Converting TensorFlow model to TFLite...")
    converter = tf.lite.TFLiteConverter.from_saved_model(tf_model_path)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    with open(output_tflite_path, 'wb') as f:
        f.write(tflite_model)
    print(f"✅ TFLite model saved to {output_tflite_path}")

    # Clean up temporary files and folders
    os.remove(onnx_path)
    shutil.rmtree(tf_model_path)
    print("Cleaned up temporary files.")


    # 2. Convert .pt checkpoint and calibration to a single JSON
    # ---------------------------------------------------------
    print(f"Loading checkpoint data from {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    
    item_ids = [str(x) for x in np.asarray(ckpt["item_ids"])]
    z_cnn = np.asarray(ckpt["item_cnn_emb"], dtype=np.float32).tolist()
    
    if "item_gnn_emb" in ckpt:
        z_gnn = np.asarray(ckpt["item_gnn_emb"], dtype=np.float32).tolist()
    else:
        z_gnn = np.asarray(ckpt["item_emb"], dtype=np.float32).tolist()

    print(f"Loading calibration data from {cal_json_path}...")
    with open(cal_json_path, "r", encoding="utf-8") as f:
        cal_data = json.load(f)

    # Combine all data into one dictionary
    database = {
        "calibration": cal_data,
        "item_ids": item_ids,
        "item_cnn_emb": z_cnn,
        "item_gnn_emb": z_gnn
    }

    print(f"Saving combined database to {output_json_path}...")
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(database, f)
        
    print(f"✅ Recommendation database saved to {output_json_path}")
    print("\nConversion complete!")


if __name__ == "__main__":
    convert_models()
