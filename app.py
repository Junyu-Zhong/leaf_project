import io
from flask import send_file
from flask import Flask, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
from PIL import Image
import numpy as np
import os

app = Flask(__name__)
CORS(app)  # 允许前端跨域请求

# ----- 加载模型（请替换为你的真实路径）-----
# 叶片健康模型（对应 leaf_health.py 使用的模型）
HEALTH_MODEL_PATH = "models/leaf_health.pt"
# 种类识别模型（对应 category.py 使用的模型）
CATEGORY_MODEL_PATH = "models/best.pt"

try:
    health_model = YOLO(HEALTH_MODEL_PATH)
    print("健康模型加载成功")
except Exception as e:
    print(f"健康模型加载失败: {e}")
    health_model = None

try:
    category_model = YOLO(CATEGORY_MODEL_PATH)
    print("种类模型加载成功")
except Exception as e:
    print(f"种类模型加载失败: {e}")
    category_model = None

def predict_image(model, image_bytes):
    """接收图片字节，返回 (类别名, 置信度)"""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    results = model.predict(image, verbose=False)
    result = results[0]
    top_class_id = result.probs.top1
    confidence = result.probs.top1conf.item()
    class_name = result.names[top_class_id]
    return class_name, confidence

@app.route('/health_predict', methods=['POST'])
def health_predict():
    if health_model is None:
        return jsonify({"error": "健康模型未加载"}), 500
    if 'image' not in request.files:
        return jsonify({"error": "缺少图片文件"}), 400
    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "未选择文件"}), 400
    try:
        img_bytes = file.read()
        class_name, confidence = predict_image(health_model, img_bytes)
        return jsonify({"class": class_name, "confidence": confidence})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/')
def index():
    file_path = os.path.join(os.path.dirname(__file__), 'index.html')
    return send_file(file_path)

@app.route('/category_predict', methods=['POST'])
def category_predict():
    if category_model is None:
        return jsonify({"error": "种类模型未加载"}), 500
    if 'image' not in request.files:
        return jsonify({"error": "缺少图片文件"}), 400
    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "未选择文件"}), 400
    try:
        img_bytes = file.read()
        class_name, confidence = predict_image(category_model, img_bytes)
        return jsonify({"class": class_name, "confidence": confidence})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # 运行在 5000 端口，前端默认请求同源端口（如也从 5000 提供服务）
    app.run(host='0.0.0.0', port=5000, debug=True)